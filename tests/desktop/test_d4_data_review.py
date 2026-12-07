from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import pytest

from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.artifacts.record_ndjson import RecordNDJSONWriter, iter_record_ndjson
from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.datasets import (
    DatasetExportStage,
    DatasetSplitConfig,
    DatasetSplitStage,
    DeterministicQAStage,
    TrainingCandidateStage,
)
from dataforge_workbench.datasets.m11 import (
    InstructionDatasetStage,
    M11CandidateInput,
    M11DatasetExportStage,
    M11DatasetSplitStage,
    M11DeterministicQAStage,
    M11ExportInput,
    M11SplitInput,
)
from dataforge_workbench.desktop.data_pages import DatasetReviewService, DesktopDataError
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.record import Record
from dataforge_workbench.media.models import RecordArtifact
from dataforge_workbench.multiworker.service import MultiworkerService
from dataforge_workbench.reviews import ReviewSelectionInput, ReviewSelectionStage
from dataforge_workbench.reviews.coordinator import ReviewCoordinator
from dataforge_workbench.state import SQLiteSourceStateRepository, SQLiteStateRepository


def _workspace(tmp_path: Path) -> tuple[Path, LocalArtifactStore]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)
    init_workspace(workspace)
    return workspace, LocalArtifactStore(workspace / "artifacts", create=False)


def _publish_records(
    store: LocalArtifactStore,
    texts: list[str],
    *,
    artifact_id: str = "d4-source-records",
    asset_id: str = "d4-source-asset",
) -> RecordArtifact:
    temp = store.put_temp()
    writer = RecordNDJSONWriter(temp)
    for index, text in enumerate(texts):
        writer.write(Record(f"record-{index:04d}", asset_id, text, (), {}, {}, {}))
    temp.close()
    ref = store.publish_atomic(temp, artifact_id=artifact_id)
    artifact = Artifact(
        artifact_id=ref.artifact_id,
        content_hash=ref.content_hash,
        size_bytes=store.stat(ref).size_bytes,
        media_type="application/x-ndjson",
        schema_id="dataforge.record.ndjson",
        schema_version="1",
        source_asset_id=asset_id,
        metadata={"record_count": len(texts)},
    )
    return RecordArtifact(asset_id, artifact, ref, len(texts))


def _register_artifacts(
    workspace: Path,
    artifacts: list[Artifact],
    *,
    migrations_dir: Path | None = None,
) -> None:
    with SQLiteStateRepository(
        workspace / "state" / "dataforge.sqlite", migrations_dir=migrations_dir
    ) as state:
        for artifact in artifacts:
            state.register_artifact(artifact)


def _dataset_fixture(
    workspace: Path,
    store: LocalArtifactStore,
    texts: list[str],
    *,
    source_artifact_id: str = "d4-source-records",
    asset_id: str = "d4-source-asset",
    migrations_dir: Path | None = None,
):
    source = _publish_records(store, texts, artifact_id=source_artifact_id, asset_id=asset_id)
    candidate = next(TrainingCandidateStage(store).process([source], None))
    qa, accepted = list(DeterministicQAStage(store).process([candidate], None))
    split = next(
        DatasetSplitStage(
            store,
            DatasetSplitConfig(
                train_basis_points=10000,
                validation_basis_points=0,
                test_basis_points=0,
            ),
        ).process([accepted], None)
    )
    exported = list(DatasetExportStage(store).process([accepted, split], None))
    _register_artifacts(
        workspace,
        [
            source.artifact,
            candidate.artifact,
            qa.artifact,
            accepted.artifact,
            split.artifact,
            *(item.artifact for item in exported),
        ],
        migrations_dir=migrations_dir,
    )
    return candidate, qa, accepted, split, exported


def _register_source_name(
    workspace: Path,
    store: LocalArtifactStore,
    *,
    source_asset_id: str = "d4-source-asset",
    locator: str = "local://connection:d4/JFK%20speech.txt",
    title: str | None = None,
    generation: int = 1,
) -> None:
    temp = store.put_temp()
    temp.write(f"source-{generation}".encode())
    temp.close()
    ref = store.publish_atomic(temp, artifact_id=f"d4-original-source-{generation}")
    artifact = Artifact(
        artifact_id=ref.artifact_id,
        content_hash=ref.content_hash,
        size_bytes=store.stat(ref).size_bytes,
        media_type="application/octet-stream",
        source_asset_id=source_asset_id,
        metadata={},
        provenance={"connector_kind": "local", "source_locator": locator},
    )
    metadata = {"logical_suffix": ".txt"}
    if title:
        metadata["title"] = title
    with SQLiteSourceStateRepository(workspace / "state" / "dataforge.sqlite") as state:
        state.commit_materialization(
            artifact=artifact,
            materialization_id=f"d4-materialization-{generation}",
            connector_kind="local",
            connection_id="connection:d4",
            source_id="source:d4",
            source_locator=locator,
            source_version=None,
            content_hash=ref.content_hash,
            source_asset_id=source_asset_id,
            generation=generation,
            metadata=metadata,
            provenance={"connector_kind": "local"},
        )


def _review_fixture(workspace: Path, store: LocalArtifactStore):
    source = _publish_records(
        store,
        ["", "s" * 17000, "t" * 17000, "ordinary accepted text"],
        artifact_id="d4-review-source-records",
    )
    candidates = next(TrainingCandidateStage(store).process([source], None))
    qa, accepted = list(DeterministicQAStage(store).process([candidates], None))
    selection = next(
        ReviewSelectionStage(store).process([ReviewSelectionInput(candidates, qa)], None)
    )
    _register_artifacts(
        workspace,
        [source.artifact, candidates.artifact, qa.artifact, accepted.artifact, selection.artifact],
    )
    with SQLiteStateRepository(workspace / "state" / "dataforge.sqlite") as state:
        stored = ReviewCoordinator(state, store).register_selection(selection, candidates, qa)
    return candidates, qa, selection, stored


def _service(workspace: Path, run_workers: bool = False) -> DatasetReviewService:
    state_db = workspace / "state" / "dataforge.sqlite"
    artifact_root = workspace / "artifacts"

    def run(job_id: str) -> None:
        if not run_workers:
            return
        with MultiworkerService(workspace, state_db=state_db, artifact_root=artifact_root) as service:
            service.run_available(job_id, max_tasks=100)

    return DatasetReviewService(state_db, artifact_root, start_worker=run)


def test_dataset_discovery_verification_and_bounded_keyset_pages(tmp_path: Path) -> None:
    workspace, store = _workspace(tmp_path)
    _dataset_fixture(workspace, store, [f"record content {index}" for index in range(55)])
    service = _service(workspace)

    listed = service.dataset_list(limit="20", cursor="")
    assert len(listed["datasets"]) == 1
    assert listed["datasets"][0]["verification_state"] == "VALID"
    dataset = service.dataset_get(
        manifest_artifact_id=listed["datasets"][0]["manifest_artifact_id"]
    )
    assert dataset["counts"]["accepted"] == 55
    assert dataset["quality_ceiling"] == "SILVER"
    first = service.dataset_page(
        manifest_artifact_id=dataset["manifest_artifact_id"],
        split="train",
        limit="50",
        cursor="",
    )
    second = service.dataset_page(
        manifest_artifact_id=dataset["manifest_artifact_id"],
        split="train",
        limit="50",
        cursor=first["next_cursor"],
    )

    assert len(first["rows"]) == 50
    assert len(second["rows"]) == 5
    assert first["next_cursor"] == "50"
    assert second["end"] is True
    assert all(row["qa_status"] == "ACCEPT" for row in first["rows"])
    assert len(json.dumps(first).encode()) < 1024 * 1024
    with pytest.raises(DesktopDataError, match="DF618"):
        service.dataset_page(
            manifest_artifact_id=dataset["manifest_artifact_id"],
            split="train",
            limit="51",
            cursor="",
        )


def test_dataset_name_prefers_safe_title_then_source_filename_and_fallback(tmp_path: Path) -> None:
    workspace, store = _workspace(tmp_path)
    _dataset_fixture(workspace, store, ["one"])
    _register_source_name(workspace, store, title="JFK speech title")
    service = _service(workspace)
    listed = service.dataset_list(limit="20", cursor="")["datasets"]
    assert listed[0]["display_name"] == "JFK speech title"

    workspace2, store2 = _workspace(tmp_path / "filename")
    _dataset_fixture(workspace2, store2, ["one"])
    _register_source_name(workspace2, store2)
    filename_name = _service(workspace2).dataset_list(limit="20", cursor="")["datasets"][0]["display_name"]
    assert filename_name == "JFK speech"

    workspace3, store3 = _workspace(tmp_path / "fallback")
    _dataset_fixture(workspace3, store3, ["one"])
    fallback_row = _service(workspace3).dataset_list(limit="20", cursor="")["datasets"][0]
    fallback = fallback_row["display_name"]
    assert fallback == f"Dataset {fallback_row['dataset_id'][-8:]}"


def test_auto_dataset_names_are_sanitized_and_collisions_are_stable(tmp_path: Path) -> None:
    workspace, store = _workspace(tmp_path)
    _dataset_fixture(workspace, store, ["first"], source_artifact_id="d4-records-a")
    _dataset_fixture(workspace, store, ["second"], source_artifact_id="d4-records-b")
    _register_source_name(workspace, store, locator="local://connection:d4/lecture.pdf")
    service = _service(workspace)
    first = service.dataset_list(limit="20", cursor="")["datasets"]
    second = service.dataset_list(limit="20", cursor="")["datasets"]
    labels = [item["display_name"] for item in first]
    assert labels == [item["display_name"] for item in second]
    assert set(labels) == {"lecture", "lecture (2)"}
    assert all("/" not in label and "://" not in label for label in labels)

    secret_workspace, secret_store = _workspace(tmp_path / "secret")
    _dataset_fixture(secret_workspace, secret_store, ["private"])
    _register_source_name(
        secret_workspace,
        secret_store,
        locator="local://connection:d4/lecture.pdf?token=SECRET",
    )
    secret_rows = _service(secret_workspace).dataset_list(limit="20", cursor="")["datasets"]
    assert "SECRET" not in json.dumps(secret_rows)


def test_dataset_name_search_is_global_paginated_and_backfills_historical_names(tmp_path: Path) -> None:
    workspace, store = _workspace(tmp_path)

    def add_named_dataset(index: int, title: str) -> str:
        asset_id = f"d4-source-asset-{index:02d}"
        result = _dataset_fixture(
            workspace,
            store,
            [f"historical body {index}"],
            source_artifact_id=f"d4-source-records-{index:02d}",
            asset_id=asset_id,
        )
        _register_source_name(
            workspace,
            store,
            source_asset_id=asset_id,
            title=title,
            locator=f"local://connection:d4/{title.replace(' ', '-')}-{index}.txt",
            generation=index + 1,
        )
        return str(result[4][-1].artifact.metadata["dataset_id"])

    target_id = add_named_dataset(0, "JFK Speech")
    add_named_dataset(1, "notes")
    add_named_dataset(2, "notes")
    for index in range(3, 24):
        add_named_dataset(index, f"Archive {index:02d}")
    add_named_dataset(24, "notes")
    add_named_dataset(25, "notes")

    service = _service(workspace)
    historical = service.dataset_search_names(query="jfk speech", limit="20", cursor="")
    assert len(historical["datasets"]) == 1
    assert historical["datasets"][0]["dataset_id"] == target_id
    assert historical["datasets"][0]["display_name"] == "JFK Speech"

    first = service.dataset_list(limit="20", cursor="")
    second = service.dataset_list(limit="20", cursor=first["next_cursor"])
    all_rows = first["datasets"] + second["datasets"]
    assert len(first["datasets"]) == 20
    assert len(second["datasets"]) == 6
    assert target_id not in {row["dataset_id"] for row in first["datasets"]}
    assert {
        row["display_name"] for row in first["datasets"]
        if row["display_name"].startswith("notes")
    } == {"notes", "notes (2)"}
    assert {
        row["display_name"] for row in second["datasets"]
        if row["display_name"].startswith("notes")
    } == {"notes (3)", "notes (4)"}
    assert sorted(row["display_name"] for row in all_rows if row["display_name"].startswith("notes")) == [
        "notes", "notes (2)", "notes (3)", "notes (4)"
    ]

    first_names = service.dataset_search_names(query="notes", limit="2", cursor="")
    next_names = service.dataset_search_names(query="notes", limit="2", cursor=first_names["next_cursor"])
    assert [row["display_name"] for row in first_names["datasets"]] == ["notes", "notes (2)"]
    assert [row["display_name"] for row in next_names["datasets"]] == ["notes (3)", "notes (4)"]
    assert next_names["end"] is True

    with SQLiteStateRepository(workspace / "state" / "dataforge.sqlite") as state:
        assert state.get_dataset_display_name(target_id) == "JFK Speech"


def test_dataset_rename_persists_without_changing_identity_history_or_exports(tmp_path: Path) -> None:
    workspace, store = _workspace(tmp_path)
    _dataset_fixture(
        workspace,
        store,
        ["needle in the source", "second row"],
        source_artifact_id="d4:source-records",
    )
    _register_source_name(workspace, store)
    service = _service(workspace)
    before = service.dataset_list(limit="20", cursor="")["datasets"][0]
    detail_before = service.dataset_get(manifest_artifact_id=before["manifest_artifact_id"])
    page_before = service.dataset_page(
        manifest_artifact_id=before["manifest_artifact_id"], split="train", limit="50", cursor=""
    )
    artifact_ids_before = sorted(path.name for path in (workspace / "artifacts").rglob("*") if path.is_file())

    renamed = service.dataset_rename(
        manifest_artifact_id=before["manifest_artifact_id"], display_name="  Owner dataset  "
    )

    reopened = _service(workspace).dataset_get(manifest_artifact_id=before["manifest_artifact_id"])
    page_after = _service(workspace).dataset_page(
        manifest_artifact_id=before["manifest_artifact_id"], split="train", limit="50", cursor=""
    )
    assert renamed["display_name"] == reopened["display_name"] == "Owner dataset"
    assert reopened["dataset_id"] == detail_before["dataset_id"]
    assert reopened["manifest_artifact_id"] == detail_before["manifest_artifact_id"]
    assert reopened["manifest_content_hash"] == detail_before["manifest_content_hash"]
    assert reopened["provenance"] == detail_before["provenance"]
    assert [row["record_id"] for row in page_after["rows"]] == [
        row["record_id"] for row in page_before["rows"]
    ]
    assert sorted(path.name for path in (workspace / "artifacts").rglob("*") if path.is_file()) == artifact_ids_before
    assert _service(workspace).dataset_list(limit="20", cursor="")["datasets"][0]["display_name"] == "Owner dataset"

    from dataforge_workbench.desktop.operations import DesktopOperationsService

    operations = DesktopOperationsService(workspace)
    search = operations.search(
        artifact_id=before["manifest_artifact_id"],
        content_hash=before["manifest_content_hash"],
        query="needle",
        limit="20",
        cursor="",
    )
    assert [row["record_id"] for row in search["results"]] == ["record-0000"]
    export_root = tmp_path / "exports"
    export_root.mkdir()
    assert operations.run_export(
        artifact_id=before["manifest_artifact_id"],
        content_hash=before["manifest_content_hash"],
        destination_root=export_root,
    )["result"] == "TECHNICAL EXPORT SUCCESS"


@pytest.mark.parametrize("name", ["", "   ", "../private.txt", "https://user:pass@example.test/x", "token=SECRET"])
def test_dataset_rename_rejects_blank_or_path_and_secret_like_names(tmp_path: Path, name: str) -> None:
    workspace, store = _workspace(tmp_path)
    *_, exported = _dataset_fixture(workspace, store, ["one"])
    with pytest.raises(DesktopDataError, match="DF618"):
        _service(workspace).dataset_rename(
            manifest_artifact_id=exported[-1].artifact.artifact_id,
            display_name=name,
        )


def test_dataset_display_name_migration_is_additive_and_preserves_existing_artifacts(tmp_path: Path) -> None:
    old_migrations = tmp_path / "old-migrations"
    old_migrations.mkdir()
    source_migrations = Path(__file__).parents[2] / "src" / "dataforge_workbench" / "state" / "migrations"
    for migration in sorted(source_migrations.glob("000[1-5]_*.sql")):
        shutil.copyfile(migration, old_migrations / migration.name)
    workspace = tmp_path / "historical-workspace"
    workspace.mkdir()
    store = LocalArtifactStore(workspace / "artifacts")
    database = workspace / "state" / "dataforge.sqlite"
    candidate, _qa, _accepted, _split, exported = _dataset_fixture(
        workspace,
        store,
        ["legacy dataset record"],
        source_artifact_id="legacy-records",
        migrations_dir=old_migrations,
    )
    manifest_output = exported[-1]
    with store.open(manifest_output.ref) as stream:
        manifest_bytes_before = stream.read()
    source_record_ref = ArtifactRef(
        candidate.record_artifact.artifact_id, candidate.record_artifact.content_hash
    )
    with store.open(source_record_ref) as stream:
        source_record_ids_before = [record.id for record in iter_record_ndjson(stream)]
    manifest = manifest_output.manifest.to_dict()
    train_ref = manifest["exports"]["train"]
    train_artifact_ref = ArtifactRef(train_ref["artifact_id"], train_ref["content_hash"])
    with store.open(train_artifact_ref) as stream:
        training_record_ids_before = [json.loads(line)["id"] for line in stream]
    object_root = workspace / "artifacts" / "objects"

    def object_snapshot() -> dict[str, str]:
        return {
            path.relative_to(object_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in object_root.rglob("*")
            if path.is_file()
        }

    artifacts_before = object_snapshot()
    artifact = Artifact(
        artifact_id="preserved-artifact",
        content_hash="sha256:" + "a" * 64,
        size_bytes=1,
        media_type="application/octet-stream",
        schema_id="dataforge.test",
        schema_version="1",
    )
    with SQLiteStateRepository(database, migrations_dir=old_migrations) as old_state:
        old_state.register_artifact(artifact)
        assert old_state.migration_rows()[-1]["version"] == 5

    upgraded_service = _service(workspace)
    listed = upgraded_service.dataset_list(limit="20", cursor="")
    historical = next(
        row for row in listed["datasets"]
        if row["manifest_artifact_id"] == manifest_output.artifact.artifact_id
    )
    detail = upgraded_service.dataset_get(manifest_artifact_id=historical["manifest_artifact_id"])
    page = upgraded_service.dataset_page(
        manifest_artifact_id=historical["manifest_artifact_id"], split="train", limit="50", cursor=""
    )
    assert historical["verification_state"] == "VALID"
    assert historical["display_name"] == f"Dataset {manifest_output.manifest.dataset_id[-8:]}"
    assert [row["record_id"] for row in page["rows"]] == training_record_ids_before
    with store.open(source_record_ref) as stream:
        assert [record.id for record in iter_record_ndjson(stream)] == source_record_ids_before
    assert detail["provenance"]
    for reference in detail["provenance"]:
        assert store.exists(ArtifactRef(reference["artifact_id"], reference["content_hash"]))
    with store.open(manifest_output.ref) as stream:
        assert stream.read() == manifest_bytes_before
    assert object_snapshot() == artifacts_before
    assert _service(workspace).dataset_search_names(
        query=historical["display_name"], limit="20", cursor=""
    )["datasets"][0]["dataset_id"] == manifest_output.manifest.dataset_id

    with SQLiteStateRepository(database) as upgraded:
        assert [(row["version"], row["name"]) for row in upgraded.migration_rows() if row["version"] == 6][0] == (
            6,
            "0006_dataset_display_names",
        )
        assert upgraded.get_artifact("preserved-artifact") == artifact
        assert upgraded.table_names() - {
            "schema_migrations", "runs", "stage_executions", "artifacts",
            "stage_execution_outputs", "stage_cache_entries", "source_materializations",
            "external_jobs", "external_request_cache_entries", "review_items",
            "review_decisions", "review_events", "worker_jobs", "worker_tasks",
            "worker_task_attempts", "worker_task_events", "dataset_display_names", "m8_task_counts",
        } == set()
        migration_snapshot = [
            (row["version"], row["name"], row["checksum"])
            for row in upgraded.migration_rows()
        ]

    with SQLiteStateRepository(database) as reopened:
        assert [
            (row["version"], row["name"], row["checksum"])
            for row in reopened.migration_rows()
        ] == migration_snapshot
        assert reopened.get_artifact("preserved-artifact") == artifact
    assert object_snapshot() == artifacts_before


def test_m11_manifest_is_discovered_verified_and_paged(tmp_path: Path) -> None:
    workspace, store = _workspace(tmp_path)
    source = _publish_records(
        store,
        [json.dumps({"instruction": "Translate", "output": "Xin chào"})],
        artifact_id="d4-m11-source-records",
    )
    candidates, evidence = list(InstructionDatasetStage(store).process([source], None))
    candidate_input = M11CandidateInput(candidates, evidence)
    qa, training = list(M11DeterministicQAStage(store).process([candidate_input], None))
    split = next(
        M11DatasetSplitStage(
            store,
            DatasetSplitConfig(seed="d4-m11-seed"),
        ).process([M11SplitInput(training, qa, candidates, evidence)], None)
    )
    exported = list(
        M11DatasetExportStage(store).process(
            [M11ExportInput(training, split, qa, candidates, evidence, source.artifact)],
            None,
        )
    )
    _register_artifacts(
        workspace,
        [
            source.artifact,
            candidates.artifact,
            evidence.artifact,
            qa.artifact,
            training.artifact,
            split.artifact,
            *(item.artifact for item in exported),
        ],
    )

    service = _service(workspace)
    listed = service.dataset_list(limit="20", cursor="")
    manifest = next(
        item
        for item in listed["datasets"]
        if item["manifest_artifact_id"] == exported[-1].artifact.artifact_id
    )
    assert manifest["verification_state"] == "VALID"
    detail = service.dataset_get(manifest_artifact_id=manifest["manifest_artifact_id"])
    assert detail["manifest_schema"] == "dataforge.m11-dataset-manifest.json"
    page = service.dataset_page(
        manifest_artifact_id=manifest["manifest_artifact_id"],
        split="train",
        limit="50",
        cursor="",
    )
    assert len(page["rows"]) == 1
    assert page["rows"][0]["qa_status"] == "ACCEPT"
    assert page["rows"][0]["source_pair_evidence_id"]


def test_empty_dataset_and_review_reads_do_not_mutate_workspace(tmp_path: Path) -> None:
    workspace, _store = _workspace(tmp_path)
    state_path = workspace / "state" / "dataforge.sqlite"

    def snapshot() -> tuple[str, tuple[tuple[str, str], ...]]:
        state_hash = hashlib.sha256(state_path.read_bytes()).hexdigest()
        artifacts = tuple(
            sorted(
                (
                    path.relative_to(workspace / "artifacts").as_posix(),
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                )
                for path in (workspace / "artifacts").rglob("*")
                if path.is_file()
            )
        )
        return state_hash, artifacts

    before = snapshot()
    service = _service(workspace)
    assert service.dataset_list(limit="20", cursor="")["datasets"] == []
    assert service.review_list(state_filter="OPEN", limit="20", cursor="")["items"] == []
    assert snapshot() == before


def test_corrupted_dataset_manifest_is_never_presented_as_trusted(tmp_path: Path) -> None:
    workspace, store = _workspace(tmp_path)
    *_, exported = _dataset_fixture(workspace, store, ["a clean row"])
    manifest = exported[-1]
    manifest_path = store._path_for_id(manifest.ref.artifact_id)
    manifest_path.write_bytes(manifest_path.read_bytes().replace(b'"accepted":1', b'"accepted":2'))

    result = _service(workspace).dataset_list(limit="20", cursor="")

    assert result["datasets"][0]["verification_state"] == "FAILED"
    assert result["datasets"][0]["diagnostic_code"] in {"DF477", "DF475", "DF478", "DF479"}
    with pytest.raises(DesktopDataError):
        _service(workspace).dataset_get(manifest_artifact_id=manifest.ref.artifact_id)


def test_missing_manifest_fails_closed_and_dataset_discovery_cursor_is_stable(
    tmp_path: Path,
) -> None:
    workspace, _ = _workspace(tmp_path)
    with SQLiteStateRepository(workspace / "state" / "dataforge.sqlite") as state:
        for index in range(23):
            state.register_artifact(
                Artifact(
                    artifact_id=f"d4-missing-manifest-{index:02d}",
                    content_hash=f"sha256:{index + 1:064x}",
                    size_bytes=10,
                    media_type="application/json",
                    schema_id="dataforge.dataset-manifest.json",
                    schema_version="1",
                )
            )

    service = _service(workspace)
    first = service.dataset_list(limit="20", cursor="")
    second = service.dataset_list(limit="20", cursor=first["next_cursor"])
    first_repeat = service.dataset_list(limit="20", cursor="")
    ids = [item["manifest_artifact_id"] for item in first["datasets"] + second["datasets"]]
    assert len(first["datasets"]) == 20
    assert len(second["datasets"]) == 3
    assert len(ids) == len(set(ids)) == 23
    assert all(item["verification_state"] == "FAILED" for item in first["datasets"] + second["datasets"])
    assert all(item["diagnostic_code"] == "DF476" for item in first["datasets"] + second["datasets"])
    assert [item["manifest_artifact_id"] for item in first["datasets"]] == [
        item["manifest_artifact_id"] for item in first_repeat["datasets"]
    ]
    assert second["end"] is True
    assert first["next_cursor"]
    with pytest.raises(DesktopDataError, match="DF603"):
        service.dataset_list(limit="20", cursor="x" * 513)


def test_review_queue_detail_accept_reject_edit_and_reopen_reconstructs_canonical_state(
    tmp_path: Path,
) -> None:
    workspace, store = _workspace(tmp_path)
    _candidates, _qa, _selection, stored = _review_fixture(workspace, store)
    assert len(stored) == 3  # One REJECT and two SUSPICIOUS items from real M7 QA.
    service = _service(workspace, run_workers=True)
    queue = service.review_list(state_filter="OPEN", limit="20", cursor="")
    assert len(queue["items"]) == 3
    assert {item["qa_status"] for item in queue["items"]} == {"REJECT", "SUSPICIOUS"}
    detail = service.review_get(review_id=stored[0].review_id)
    assert detail["version"] == 1
    assert detail["qa"]["status"] in {"REJECT", "SUSPICIOUS"}
    assert detail["events"][0]["event_type"] == "ITEM_CREATED"
    assert detail["candidate"]["target_is_null"] is True
    first_queue_page = service.review_list(state_filter="OPEN", limit="2", cursor="")
    second_queue_page = service.review_list(
        state_filter="OPEN", limit="2", cursor=first_queue_page["next_cursor"]
    )
    assert len(first_queue_page["items"]) == 2
    assert len(second_queue_page["items"]) == 1
    assert not {
        item["review_id"] for item in first_queue_page["items"]
    }.intersection(item["review_id"] for item in second_queue_page["items"])

    by_status = {item.qa_status: item for item in stored}
    suspicious = [item for item in stored if item.qa_status == "SUSPICIOUS"]
    accepted = service.review_action(
        review_id=suspicious[0].review_id,
        expected_version="1",
        action="ACCEPT",
    )
    rejected = service.review_action(
        review_id=by_status["REJECT"].review_id,
        expected_version="1",
        action="REJECT",
        reason_code="NOT_USABLE",
    )
    repaired = service.review_action(
        review_id=suspicious[1].review_id,
        expected_version="1",
        action="EDIT",
        input_value="human corrected text",
    )

    assert accepted["decision"]["action"] == "ACCEPT"
    assert rejected["decision"]["action"] == "REJECT"
    assert repaired["decision"]["action"] == "EDIT"
    assert repaired["replacement_job_id"]
    deadline = time.monotonic() + 20
    reopened = _service(workspace)
    while time.monotonic() < deadline:
        final = reopened.review_get(review_id=suspicious[1].review_id)
        replacement = final["replacement"]
        if replacement and replacement["reqa"] is not None:
            break
        time.sleep(0.025)
    assert final["replacement"]["input_preview"] == "human corrected text"
    assert final["replacement"]["reqa"]["status"] == "ACCEPT"
    assert final["version"] >= 4
    assert [event["event_type"] for event in final["events"]][-3:] == [
        "DECISION_ACCEPTED",
        "REPLACEMENT_MATERIALIZED",
        "REQA_LINKED",
    ]
    with pytest.raises(DesktopDataError, match="DF436"):
        reopened.review_action(
            review_id=suspicious[1].review_id,
            expected_version="1",
            action="ACCEPT",
        )


def test_protocol_cursor_and_review_state_are_bounded() -> None:
    from dataforge_workbench.desktop.errors import ProtocolFault
    from dataforge_workbench.desktop.protocol import parse_request

    base = {
        "protocol": "dataforge.desktop.v1",
        "type": "request",
        "id": "00000000-0000-4000-8000-000000000001",
        "method": "dataset.page",
        "payload": {
            "workspace": os.path.abspath("/tmp/workspace"),
            "manifest_artifact_id": "manifest",
            "split": "train",
            "limit": "50",
            "cursor": "",
        },
    }
    assert parse_request(json.dumps(base).encode()).method == "dataset.page"
    base["payload"]["split"] = "invalid"
    with pytest.raises(ProtocolFault, match="DF618"):
        parse_request(json.dumps(base).encode())
    base["payload"]["split"] = "train"
    base["payload"]["limit"] = "51"
    with pytest.raises(ProtocolFault, match="DF618"):
        parse_request(json.dumps(base).encode())


@pytest.mark.parametrize("m11", [False, True])
def test_dataset_verification_cache_reused_across_requests_and_invalidated_by_artifacts(tmp_path, monkeypatch, m11):
    import dataforge_workbench.desktop.data_pages as pages

    workspace, store = _workspace(tmp_path)
    if m11:
        from dataforge_workbench.studio.pairs import import_sft_pairs_file
        source = tmp_path / "sft.jsonl"
        source.write_text(json.dumps({"input": "Question", "output": "Answer"}) + "\n")
        manifest_id = import_sft_pairs_file(workspace, source)["manifest_artifact_id"]
    else:
        exported = _dataset_fixture(workspace, store, ["A unique instruction with a useful answer."])[-1]
        manifest_id = exported[-1].artifact.artifact_id
    pages._VERIFIED_DATASETS.clear()
    verifier_name = "verify_m11_dataset_manifest" if m11 else "verify_dataset_manifest"
    original = getattr(pages, verifier_name)
    calls = []

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(pages, verifier_name, counted)
    service = _service(workspace)
    detail = service.dataset_get(manifest_artifact_id=manifest_id)
    _service(workspace).dataset_list(limit="20", cursor="")
    _service(workspace).dataset_page(manifest_artifact_id=manifest_id, split="train", limit="50", cursor="")
    assert len(calls) == 1
    ref = detail["exports"]["train"]
    path = store._path_for_id(ref["artifact_id"])
    original_bytes = path.read_bytes()
    path.write_bytes(original_bytes.replace(b"a", b"z", 1))
    with pytest.raises(DesktopDataError):
        service.dataset_get(manifest_artifact_id=manifest_id)
    assert len(calls) == 2
    path.write_bytes(original_bytes)
    service.dataset_get(manifest_artifact_id=manifest_id)
    assert len(calls) == 3
    path.unlink()
    with pytest.raises(DesktopDataError):
        service.dataset_get(manifest_artifact_id=manifest_id)


def test_dataset_pages_reuse_bounded_byte_offset_cache_across_service_instances(tmp_path, monkeypatch):
    import dataforge_workbench.desktop.data_pages as module
    ws, store = _workspace(tmp_path)
    *_, exported = _dataset_fixture(ws, store, [f"Dataset sentence number {i} has enough words for validation." for i in range(30)])
    manifest = exported[-1].artifact.artifact_id
    service = DatasetReviewService(ws / "state" / "dataforge.sqlite", ws / "artifacts")
    first = service.dataset_page(manifest_artifact_id=manifest, split="train", limit="10", cursor="")
    assert len(first["rows"]) == 10
    reads = []
    original = module._read_bounded_line
    def read(stream):
        reads.append(True)
        return original(stream)
    monkeypatch.setattr(module, "_read_bounded_line", read)
    monkeypatch.setattr(module, "_MAX_PAGE_OFFSETS", 2)
    fresh = DatasetReviewService(ws / "state" / "dataforge.sqlite", ws / "artifacts")
    second = fresh.dataset_page(manifest_artifact_id=manifest, split="train", limit="10", cursor=first["next_cursor"])
    assert len(reads) == 10
    assert {row["record_id"] for row in first["rows"]}.isdisjoint(row["record_id"] for row in second["rows"])
    fresh.dataset_page(manifest_artifact_id=manifest, split="train", limit="10", cursor=second["next_cursor"])
    assert len(module._PAGE_OFFSETS) <= 2


def test_manifest_hash_and_parse_share_one_read_without_skipping_integrity_check(tmp_path, monkeypatch):
    import dataforge_workbench.desktop.data_pages as pages

    workspace, store = _workspace(tmp_path)
    *_, exported = _dataset_fixture(workspace, store, ["A dataset sentence with enough words for validation."])
    manifest_id = exported[-1].artifact.artifact_id
    service = _service(workspace)
    service.dataset_get(manifest_artifact_id=manifest_id)
    opens = []
    encodes = []
    original = LocalArtifactStore.open
    original_canonical = pages.canonical_bytes

    def counted(self, ref):
        if ref.artifact_id == manifest_id:
            opens.append(ref.artifact_id)
        return original(self, ref)

    def encoded(value):
        encodes.append(True)
        return original_canonical(value)

    monkeypatch.setattr(LocalArtifactStore, "open", counted)
    monkeypatch.setattr(pages, "canonical_bytes", encoded)
    service.dataset_get(manifest_artifact_id=manifest_id)
    assert opens == [manifest_id]
    assert len(encodes) == 1
    path = store._path_for_id(manifest_id)
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b"dataset", b"datasEt", 1))
    with pytest.raises(DesktopDataError) as exc:
        service.dataset_get(manifest_artifact_id=manifest_id)
    assert exc.value.code == "DF477"
