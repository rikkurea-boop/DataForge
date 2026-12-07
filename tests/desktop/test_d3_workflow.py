from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.connectors.errors import ConnectorError, ConnectorErrorKind
from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.protocol import ProtocolFault, parse_request
from dataforge_workbench.domain.artifact import ArtifactRef
from dataforge_workbench.multiworker.service import MultiworkerService
from dataforge_workbench.plugins.host import PluginHost
from dataforge_workbench.plugins.registry import PluginRegistry
from dataforge_workbench.state import RunLockBusyError, SQLiteSourceStateRepository


def _request(
    method: str,
    payload: dict[str, object] | None = None,
    **fields: object,
):
    value = {
        "protocol": "dataforge.desktop.v1",
        "type": "request",
        "id": "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
        "method": method,
        "payload": payload if payload is not None else fields,
    }
    return parse_request(json.dumps(value).encode())


def _dispatch(adapter: DesktopAdapter, method: str, **payload: object):
    return adapter.dispatch(_request(method, payload))


def _wait_for_terminal(adapter: DesktopAdapter, workspace: Path, job_id: str):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        result = _dispatch(
            adapter, "job.status", workspace=str(workspace), job_id=job_id
        )
        if result["state"] in {"COMPLETE", "PARTIAL", "FAILED", "CANCELLED"}:
            return result
        time.sleep(0.025)
    pytest.fail("M8 job did not reach a canonical terminal state")


def test_workspace_check_is_read_only_and_explicit_init_creates_workspace(tmp_path):
    workspace = tmp_path / "empty-workspace"
    workspace.mkdir()
    adapter = DesktopAdapter(start_workers=False)

    assert _dispatch(adapter, "workspace.check", workspace=str(workspace))["state"] == "missing"
    assert list(workspace.iterdir()) == []

    initialized = _dispatch(adapter, "workspace.init", workspace=str(workspace))
    assert initialized["state"] == "valid"
    assert initialized["created"] is True
    assert _dispatch(adapter, "workspace.check", workspace=str(workspace))["state"] == "valid"


@pytest.mark.parametrize("component", ["state", "database"])
@pytest.mark.parametrize("inside_workspace", [False, True])
def test_workspace_check_rejects_symlinked_state_components(tmp_path, component, inside_workspace):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    adapter = DesktopAdapter(start_workers=False)
    _dispatch(adapter, "workspace.init", workspace=str(workspace))
    target_root = workspace if inside_workspace else tmp_path
    if component == "state":
        path = workspace / "state"
        target = target_root / "real-state"
    else:
        path = workspace / "state" / "dataforge.sqlite"
        target = target_root / "real.sqlite"
    path.rename(target)
    path.symlink_to(target, target_is_directory=(component == "state"))

    assert _dispatch(adapter, "workspace.check", workspace=str(workspace)) == {"state": "invalid"}
    with pytest.raises(ProtocolFault) as exc:
        _dispatch(adapter, "workspace.init", workspace=str(workspace))
    assert exc.value.code == "DF003"
    assert path.is_symlink()
    assert target.exists()


def test_workspace_check_rejects_nonempty_uninitialized_directory_without_repair(tmp_path):
    workspace = tmp_path / "not-a-workspace"
    workspace.mkdir()
    keep = workspace / "owner-file.txt"
    keep.write_text("preserve", encoding="utf-8")
    adapter = DesktopAdapter(start_workers=False)

    result = _dispatch(adapter, "workspace.check", workspace=str(workspace))

    assert result["state"] == "invalid"
    assert keep.read_text(encoding="utf-8") == "preserve"
    assert sorted(item.name for item in workspace.iterdir()) == ["owner-file.txt"]


def test_file_ingest_uses_source_service_and_reuses_canonical_history(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = tmp_path / "single.txt"
    source.write_text("A bounded desktop source.\n", encoding="utf-8")
    adapter = DesktopAdapter(start_workers=False)
    _dispatch(adapter, "workspace.init", workspace=str(workspace))

    first = _dispatch(
        adapter, "source.ingest_file", workspace=str(workspace), source=str(source)
    )
    second = _dispatch(
        adapter, "source.ingest_file", workspace=str(workspace), source=str(source)
    )

    assert first["source_asset_id"]
    assert first["materialization_id"] == second["materialization_id"]
    assert first["reused"] is False
    assert second["reused"] is True
    assert first["logical_suffix"] == ".txt"
    assert str(source) not in json.dumps(first)


def test_local_import_remains_available_when_url_plugins_are_disabled(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = tmp_path / "local.txt"
    source.write_text("Local connector remains independent.\n", encoding="utf-8")
    adapter = DesktopAdapter(start_workers=False)
    _dispatch(adapter, "workspace.init", workspace=str(workspace))
    registry = PluginRegistry(storage_root=tmp_path / "plugin-registry")
    adapter._plugin_registry = registry
    adapter._plugin_host = PluginHost(registry)
    for plugin_id in (
        "dataforge-plugin-direct-url",
        "dataforge-plugin-web-content",
    ):
        registry.set_enabled(plugin_id, False)

    with pytest.raises(ProtocolFault) as unavailable:
        _dispatch(
            adapter,
            "source.url.inspect",
            workspace=str(workspace),
            url="https://example.org/lesson.txt",
        )
    assert unavailable.value.code == "DF903"

    imported = _dispatch(
        adapter,
        "source.ingest_file",
        workspace=str(workspace),
        source=str(source),
    )
    assert imported["source_asset_id"]
    assert imported["logical_suffix"] == ".txt"


@pytest.mark.parametrize("selection_kind", ["missing", "directory", "symlink"])
def test_file_ingest_rejects_invalid_explicit_selection_without_artifacts(
    tmp_path, selection_kind
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _dispatch(DesktopAdapter(start_workers=False), "workspace.init", workspace=str(workspace))
    source = tmp_path / "source.txt"
    source.write_text("safe", encoding="utf-8")
    if selection_kind == "missing":
        selected = tmp_path / "missing.txt"
    elif selection_kind == "directory":
        selected = tmp_path / "folder.txt"
        selected.mkdir()
    else:
        selected = tmp_path / "linked.txt"
        selected.symlink_to(source)

    with pytest.raises(ProtocolFault):
        _dispatch(
            DesktopAdapter(start_workers=False),
            "source.ingest_file",
            workspace=str(workspace),
            source=str(selected),
        )

    assert list((workspace / "artifacts" / "objects").rglob("*")) == []


def test_profile_capabilities_are_suffix_specific_and_truthful(tmp_path, monkeypatch):
    from dataforge_workbench.desktop import capabilities

    monkeypatch.setattr(capabilities, "application_support_dir", lambda: tmp_path)
    adapter = DesktopAdapter(start_workers=False)
    assert _dispatch(adapter, "profile.list", suffix=".txt") == {
        "profiles": [{"id": "text", "available": True, "reason": None}]
    }
    assert _dispatch(adapter, "profile.list", suffix=".srt") == {
        "profiles": [{"id": "subtitle", "available": True, "reason": None}]
    }
    assert _dispatch(adapter, "profile.list", suffix=".unknown") == {"profiles": []}
    media = _dispatch(adapter, "profile.list", suffix=".mp4")["profiles"]
    assert media == [
        {"id": "media", "available": False, "reason": "runtime_required"}
    ]


def test_m8_job_runs_in_background_and_reconstructs_from_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source_dir = tmp_path / "private-source-folder"
    source_dir.mkdir()
    source = source_dir / "wpb_real_import_name_test.txt"
    source.write_text("A real local M8 desktop flow.\n", encoding="utf-8")
    adapter = DesktopAdapter()
    _dispatch(adapter, "workspace.init", workspace=str(workspace))
    ingested = _dispatch(
        adapter, "source.ingest_file", workspace=str(workspace), source=str(source)
    )
    with SQLiteSourceStateRepository(workspace / "state" / "dataforge.sqlite") as state:
        materialization = state.get_source_materialization(ingested["materialization_id"])
    assert materialization.metadata["original_filename"] == source.name
    assert str(source_dir) not in json.dumps(materialization.metadata)
    reused = _dispatch(
        adapter, "source.ingest_file", workspace=str(workspace), source=str(source)
    )
    assert reused["reused"] is True
    assert reused["materialization_id"] == ingested["materialization_id"]

    submitted = _dispatch(
        adapter,
        "job.submit",
        workspace=str(workspace),
        materialization_id=ingested["materialization_id"],
        profile="text",
    )
    assert submitted["job_id"].startswith("m8-job:sha256:")
    assert submitted["state"] in {"QUEUED", "RUNNING", "COMPLETE"}

    completed = _wait_for_terminal(adapter, workspace, submitted["job_id"])
    assert completed["state"] == "COMPLETE"
    assert completed["counts"]["SUCCEEDED"] == 1
    assert completed["tasks"][0]["state"] == "SUCCEEDED"
    assert completed["tasks"][0]["attempt_count"] == 1

    datasets = _dispatch(
        adapter, "dataset.list", workspace=str(workspace), limit="20", cursor=""
    )["datasets"]
    assert len(datasets) == 1
    assert datasets[0]["display_name"] == source.stem
    assert str(source_dir) not in json.dumps(datasets)
    detail = _dispatch(
        adapter,
        "dataset.get",
        workspace=str(workspace),
        manifest_artifact_id=datasets[0]["manifest_artifact_id"],
    )
    assert detail["dataset_id"] == datasets[0]["dataset_id"]
    assert detail["verification_state"] == "VALID"
    record_ref = next(
        item for item in detail["provenance"] if item["role"] == "inputs.record_artifact"
    )
    assert record_ref["artifact_id"] and record_ref["content_hash"].startswith("sha256:")
    with SQLiteSourceStateRepository(workspace / "state" / "dataforge.sqlite") as state:
        record_artifact = state.get_artifact_record(record_ref["artifact_id"]).artifact
    assert record_artifact.schema_id == "dataforge.record.ndjson"
    assert record_artifact.metadata["record_count"] > 0
    record_ref_value = ArtifactRef(record_ref["artifact_id"], record_ref["content_hash"])
    assert (
        LocalArtifactStore(workspace / "artifacts", create=False).hash(record_ref_value)
        == record_ref["content_hash"]
    )

    duplicate_dir = tmp_path / "another-private-source-folder"
    duplicate_dir.mkdir()
    duplicate_source = duplicate_dir / source.name
    duplicate_source.write_text("A second real local import.\n", encoding="utf-8")
    duplicate_ingest = _dispatch(
        adapter,
        "source.ingest_file",
        workspace=str(workspace),
        source=str(duplicate_source),
    )
    duplicate_job = _dispatch(
        adapter,
        "job.submit",
        workspace=str(workspace),
        materialization_id=duplicate_ingest["materialization_id"],
        profile="text",
    )
    duplicate_result = _wait_for_terminal(adapter, workspace, duplicate_job["job_id"])
    assert duplicate_result["state"] == "COMPLETE"
    collision_names = {
        item["display_name"]
        for item in _dispatch(
            adapter, "dataset.list", workspace=str(workspace), limit="20", cursor=""
        )["datasets"]
    }
    assert collision_names == {source.stem, f"{source.stem} (2)"}

    reopened_adapter = DesktopAdapter(start_workers=False)
    recent = _dispatch(reopened_adapter, "job.list_recent", workspace=str(workspace))
    assert {job["job_id"] for job in recent["jobs"]} >= {
        submitted["job_id"], duplicate_job["job_id"]
    }
    assert recent["jobs"][0]["state"] == "COMPLETE"


def test_m8_cancel_reports_backend_terminal_state_without_fabrication(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = tmp_path / "source.txt"
    source.write_text("cancel before the test worker starts", encoding="utf-8")
    adapter = DesktopAdapter(start_workers=False)
    _dispatch(adapter, "workspace.init", workspace=str(workspace))
    ingested = _dispatch(
        adapter, "source.ingest_file", workspace=str(workspace), source=str(source)
    )
    submitted = _dispatch(
        adapter,
        "job.submit",
        workspace=str(workspace),
        materialization_id=ingested["materialization_id"],
        profile="text",
    )

    cancelled = _dispatch(
        adapter,
        "job.cancel",
        workspace=str(workspace),
        job_id=submitted["job_id"],
    )

    assert cancelled["state"] == "CANCELLED"
    assert cancelled["counts"]["CANCELLED"] == 1


def test_m8_resume_recovers_interrupted_task_after_adapter_restart(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = tmp_path / "source.txt"
    source.write_text("recover the canonical running task", encoding="utf-8")
    first_adapter = DesktopAdapter(start_workers=False)
    _dispatch(first_adapter, "workspace.init", workspace=str(workspace))
    ingested = _dispatch(
        first_adapter, "source.ingest_file", workspace=str(workspace), source=str(source)
    )
    submitted = _dispatch(
        first_adapter,
        "job.submit",
        workspace=str(workspace),
        materialization_id=ingested["materialization_id"],
        profile="text",
    )

    with MultiworkerService(workspace, owner_instance_id="desktop-before-restart") as service:
        task = service.repository.list_tasks(submitted["job_id"])[0]
        service.repository.claim_task(
            submitted["job_id"],
            task["task_id"],
            owner_instance_id=service.owner_instance_id,
            process_id=service.process_id,
        )

    reopened_adapter = DesktopAdapter()
    before = _dispatch(
        reopened_adapter,
        "job.status",
        workspace=str(workspace),
        job_id=submitted["job_id"],
    )
    assert before["state"] == "RUNNING"
    assert before["can_resume"] is True

    resumed = _dispatch(
        reopened_adapter,
        "job.resume",
        workspace=str(workspace),
        job_id=submitted["job_id"],
    )
    completed = _wait_for_terminal(reopened_adapter, workspace, submitted["job_id"])

    assert resumed["job_id"] == submitted["job_id"]
    assert completed["state"] == "COMPLETE"
    assert completed["tasks"][0]["attempt_count"] == 2


def test_m8_retry_resumes_only_canonical_retryable_task_without_new_job(
    tmp_path, monkeypatch
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = tmp_path / "source.txt"
    source.write_text("retry one canonical transient failure", encoding="utf-8")
    adapter = DesktopAdapter(start_workers=False)
    _dispatch(adapter, "workspace.init", workspace=str(workspace))
    ingested = _dispatch(
        adapter, "source.ingest_file", workspace=str(workspace), source=str(source)
    )
    submitted = _dispatch(
        adapter,
        "job.submit",
        workspace=str(workspace),
        materialization_id=ingested["materialization_id"],
        profile="text",
    )
    failure = ConnectorError(
        ConnectorErrorKind.SOURCE_LOCK_BUSY,
        "safe",
        diagnostic_code="DF108",
    )
    failure.__cause__ = RunLockBusyError("safe lock contention")

    with MultiworkerService(workspace, owner_instance_id="desktop-retry-seed") as service:
        def raise_lock_busy(_claim):
            raise failure

        monkeypatch.setattr(service, "_execute_claim", raise_lock_busy)
        result = service.run_available(submitted["job_id"])
        assert result["completed_this_process"][0]["state"] == "RETRYABLE"

    retry_adapter = DesktopAdapter()
    before = _dispatch(
        retry_adapter,
        "job.status",
        workspace=str(workspace),
        job_id=submitted["job_id"],
    )
    assert before["metrics"]["task_retryable"] == 1
    retried = _dispatch(
        retry_adapter,
        "job.retry",
        workspace=str(workspace),
        job_id=submitted["job_id"],
    )
    completed = _wait_for_terminal(retry_adapter, workspace, submitted["job_id"])

    assert retried["job_id"] == submitted["job_id"]
    assert completed["state"] == "COMPLETE"
    assert completed["tasks"][0]["attempt_count"] == 2


def test_d3_protocol_methods_require_exact_bounded_payloads():
    with pytest.raises(ProtocolFault):
        _request("source.ingest_file", workspace="/tmp/w", source="/tmp/f", extra="x")
    with pytest.raises(ProtocolFault):
        _request("job.submit", workspace="/tmp/w", materialization_id="x", profile=1)
    with pytest.raises(ProtocolFault):
        _request("workspace.init", workspace="x" * 4097)


def test_invalid_sidecar_path_is_not_returned_to_the_ui(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = tmp_path / "secret-path.txt"
    source.write_text("secret", encoding="utf-8")
    _dispatch(DesktopAdapter(start_workers=False), "workspace.init", workspace=str(workspace))
    with pytest.raises(ProtocolFault) as caught:
        _dispatch(
            DesktopAdapter(start_workers=False),
            "source.ingest_file",
            workspace=str(workspace),
            source=str(tmp_path / "missing-secret-path.txt"),
        )
    assert str(tmp_path) not in str(caught.value)


def test_recent_and_detail_read_model_comes_from_m8_service(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = tmp_path / "source.txt"
    source.write_text("detail", encoding="utf-8")
    adapter = DesktopAdapter(start_workers=False)
    _dispatch(adapter, "workspace.init", workspace=str(workspace))
    ingested = _dispatch(
        adapter, "source.ingest_file", workspace=str(workspace), source=str(source)
    )
    submitted = _dispatch(
        adapter,
        "job.submit",
        workspace=str(workspace),
        materialization_id=ingested["materialization_id"],
        profile="text",
    )
    with MultiworkerService(workspace) as service:
        canonical = service.status(submitted["job_id"])
    displayed = _dispatch(
        adapter,
        "job.status",
        workspace=str(workspace),
        job_id=submitted["job_id"],
    )
    assert displayed["job_id"] == canonical["job_id"]
    assert displayed["expected_task_count"] == canonical["expected_task_count"]
    assert len(displayed["tasks"]) <= 100


def test_resume_inactive_cancelling_job_settles_without_starting_worker(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = tmp_path / "source.txt"
    source.write_text("cancel an interrupted worker", encoding="utf-8")
    adapter = DesktopAdapter(start_workers=False)
    _dispatch(adapter, "workspace.init", workspace=str(workspace))
    ingested = _dispatch(adapter, "source.ingest_file", workspace=str(workspace), source=str(source))
    submitted = _dispatch(adapter, "job.submit", workspace=str(workspace), materialization_id=ingested["materialization_id"], profile="text")
    job_id = submitted["job_id"]
    with MultiworkerService(workspace, owner_instance_id="exited-worker") as service:
        task = service.repository.list_tasks(job_id)[0]
        service.repository.claim_task(job_id, task["task_id"], owner_instance_id=service.owner_instance_id, process_id=service.process_id)
        assert service.cancel(job_id)["state"] == "CANCELLING"
    monkeypatch.setattr(adapter, "_start_worker", lambda *args: pytest.fail("Cancelled jobs must not spawn a worker"))
    assert _dispatch(adapter, "job.status", workspace=str(workspace), job_id=job_id)["can_resume"]
    recent = adapter._recent_jobs(workspace)
    assert recent[0]["can_resume"]
    result = _dispatch(adapter, "job.resume", workspace=str(workspace), job_id=job_id)
    assert result["state"] == "CANCELLED" and not result["can_resume"]
