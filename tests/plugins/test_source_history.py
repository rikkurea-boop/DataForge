from __future__ import annotations

import hashlib
import socket
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import dataforge_workbench.sources.service as source_service
from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.diagnostics.engine import DiagnosticEngine
from dataforge_workbench.sources import SourceIngestionService
from dataforge_workbench.state import SQLiteSourceStateRepository


def test_plugin_probe_and_materialization_share_m3_source_lock_and_history_is_offline(
    tmp_path: Path, monkeypatch
) -> None:
    url = "https://example.org/lesson.txt"
    raw = b"A source line.\n"
    normalized = b"A source line.\n"
    store = LocalArtifactStore(tmp_path / "artifacts")
    state_path = tmp_path / "state.sqlite"
    staging = tmp_path / "plugin-staging"
    lock_held = False
    events: list[str] = []
    original_lock = source_service.source_lock

    @contextmanager
    def tracked_lock(*args, **kwargs):
        nonlocal lock_held
        with original_lock(*args, **kwargs):
            lock_held = True
            events.append("locked")
            try:
                yield
            finally:
                lock_held = False

    monkeypatch.setattr(source_service, "source_lock", tracked_lock)

    def inspect(locked_url: str):
        assert lock_held
        assert locked_url == url
        events.append("inspect")
        return {"url_class": "DIRECT_FILE", "logical_suffix": ".txt"}

    def probe():
        assert lock_held
        events.append("probe")
        return {"logical_suffix": ".txt"}

    def acquire(path: Path):
        assert lock_held
        events.append("acquire")
        path.write_bytes(raw)
        return {
            "content_sha256": f"sha256:{hashlib.sha256(raw).hexdigest()}",
            "content_type": "text/plain",
            "final_url": url,
            "status": 200,
            "size_bytes": len(raw),
            "content_length": str(len(raw)),
            "etag": "",
            "last_modified": "",
        }

    def extract(_source: Path, output: Path, _acquired):
        assert lock_held
        events.append("extract")
        output.write_bytes(normalized)
        return {
            "logical_suffix": ".txt",
            "content_sha256": f"sha256:{hashlib.sha256(normalized).hexdigest()}",
            "size_bytes": len(normalized),
            "block_count": 1,
        }

    with SQLiteSourceStateRepository(state_path) as state:
        service = SourceIngestionService(state=state, store=store)
        inspected = service.inspect_plugin_source(
            source_locator=url,
            plugin_id="dataforge-plugin-direct-url",
            inspect=inspect,
        )
        assert inspected["logical_suffix"] == ".txt"
        result = service.ingest_plugin_source(
            source_locator=url,
            plugin_id="dataforge-plugin-direct-url",
            plugin_version="1.0.0",
            plugin_source="builtin",
            plugin_revision="builtin:1.0.0",
            logical_suffix=".txt",
            staging_root=staging,
            probe=probe,
            acquire=acquire,
            extract=extract,
        )
        assert result.materialized.asset.kind == "plugin"
        assert result.materialized.asset.source_locator == url
        assert result.materialized.asset.provenance["plugin_id"] == "dataforge-plugin-direct-url"
        assert result.materialized.asset.metadata["logical_suffix"] == ".txt"
        assert [row["name"] for row in state.migration_rows()] == [
            "0001_initial", "0002_source_materializations", "0003_external_teacher",
            "0004_review_repair", "0005_multiworker", "0006_dataset_display_names",
            "0007_m8_task_counts",
        ]

    assert events == ["locked", "inspect", "locked", "probe", "acquire", "extract"]

    def no_network(*_args, **_kwargs):
        raise AssertionError("offline diagnostics attempted network access")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    report = DiagnosticEngine(state_path, store.root).verify()
    assert "DF109" not in {finding.code for finding in report.findings}
    assert "DF106" not in {finding.code for finding in report.findings}

    with sqlite3.connect(state_path) as connection:
        connection.execute(
            "UPDATE source_materializations SET source_locator = ?",
            ("https://user:secret@example.org/lesson.txt",),
        )
    tampered = DiagnosticEngine(state_path, store.root).verify()
    assert "DF109" in {finding.code for finding in tampered.findings}
    assert "secret" not in tampered.as_json()
