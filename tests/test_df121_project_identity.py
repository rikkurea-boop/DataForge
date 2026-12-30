from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import stat
import threading
import uuid
from pathlib import Path

import pytest

from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.cli.parser import _build_parser
from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.protocol import ProtocolFault, parse_request
from dataforge_workbench.state import (
    PROJECT_METADATA_DIR_NAME,
    PROJECT_METADATA_FILE_NAME,
    PROJECT_SCHEMA_VERSION,
    KnownProjectLocation,
    ProjectIdentityError,
    SQLiteSourceStateRepository,
    create_project,
    detect_project_conflict,
    ensure_project_identity,
    inspect_project_identity,
    project_metadata_path,
    rename_project,
    resolve_duplicate_project_id,
)


def _snapshot_tree(root: Path) -> dict[str, tuple[str, int, str]]:
    """Snapshot every path (files & dirs) with kind, size, and SHA-256 hash."""
    snap: dict[str, tuple[str, int, str]] = {}
    for entry in sorted(root.rglob("*")):
        rel = entry.relative_to(root).as_posix()
        meta = entry.lstat()
        if stat.S_ISLNK(meta.st_mode):
            snap[rel] = ("symlink", 0, os.readlink(entry))
        elif stat.S_ISDIR(meta.st_mode):
            snap[rel] = ("dir", 0, "")
        else:
            digest = hashlib.sha256(entry.read_bytes()).hexdigest()
            snap[rel] = ("file", meta.st_size, digest)
    return snap


def _make_legacy_workspace(root: Path, *, with_data: bool = True) -> dict[str, bytes]:
    """Build a realistic 1.4.x workspace WITHOUT .dataforge/project.json."""
    root.mkdir(parents=True, exist_ok=True)
    state_db = root / "state" / "dataforge.sqlite"
    artifacts = root / "artifacts"
    LocalArtifactStore(artifacts)
    with SQLiteSourceStateRepository(state_db) as repo:
        if with_data:
            repo._connection.execute(
                "INSERT INTO runs (run_id, pipeline_name, state, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                ("run-legacy-1", "dataforge-single-node-v1:test", "SUCCEEDED", "2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z"),
            )
            repo._connection.execute(
                "INSERT INTO runs (run_id, pipeline_name, state, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                ("run-legacy-2", "dataforge-single-node-v1:study2", "SUCCEEDED", "2026-01-02T00:00:00Z", "2026-01-02T00:01:00Z"),
            )
    extra_file = root / "artifacts" / "objects" / "study-note.txt"
    extra_file.parent.mkdir(parents=True, exist_ok=True)
    extra_file.write_bytes(b"multi-study legacy payload\n")
    assert not project_metadata_path(root).exists()
    return {
        "state/dataforge.sqlite": state_db.read_bytes(),
        "artifacts/objects/study-note.txt": extra_file.read_bytes(),
    }


def _dispatch(adapter: DesktopAdapter, method: str, payload: dict[str, object]) -> dict[str, object]:
    raw = json.dumps(
        {
            "protocol": "dataforge.desktop.v1",
            "type": "request",
            "id": str(uuid.uuid4()),
            "method": method,
            "payload": payload,
        }
    ).encode("utf-8")
    return adapter.dispatch(parse_request(raw))


def test_read_only_inspect_of_legacy_workspace_writes_nothing(tmp_path: Path) -> None:
    ws = tmp_path / "legacy-14x-research"
    _make_legacy_workspace(ws)
    before = _snapshot_tree(ws)

    identity = inspect_project_identity(ws)
    assert identity is not None
    assert identity.project_id is None
    assert identity.persisted is False
    assert identity.origin == "opened_legacy"
    assert identity.schema_version == PROJECT_SCHEMA_VERSION
    assert identity.display_name == "legacy-14x-research"
    assert identity.created_at is None
    assert identity.updated_at is None
    assert _snapshot_tree(ws) == before

    # Desktop adapter workspace.check never creates .dataforge/project.json or modifies existing files.
    # (SQLiteStateInspector uses pre-existing `?mode=ro` which may touch transient WAL `-shm`/`-wal` files.)
    adapter = DesktopAdapter(start_workers=False)
    res = _dispatch(adapter, "workspace.check", {"workspace": str(ws)})
    assert res["state"] == "valid"
    assert res["has_identity"] is False
    assert res["project_id"] is None
    assert res["origin"] == "opened_legacy"
    assert res["display_name"] == "legacy-14x-research"
    assert not (ws / PROJECT_METADATA_DIR_NAME).exists()
    after_adapter = _snapshot_tree(ws)
    for rel, entry in before.items():
        assert after_adapter[rel] == entry
    new_entries = set(after_adapter) - set(before)
    assert new_entries <= {"state/dataforge.sqlite-shm", "state/dataforge.sqlite-wal"}


def test_ensure_identity_preserves_legacy_data_byte_for_byte(tmp_path: Path) -> None:
    ws = tmp_path / "legacy-multi-study"
    original_bytes = _make_legacy_workspace(ws, with_data=True)
    before = _snapshot_tree(ws)

    identity = ensure_project_identity(ws, display_name="Multi Study Corpus")
    assert identity.persisted is True
    assert identity.origin == "opened_legacy"
    assert identity.project_id is not None
    uuid.UUID(identity.project_id)
    assert identity.display_name == "Multi Study Corpus"
    assert identity.created_at is not None
    assert identity.updated_at == identity.created_at

    # Verify EVERY pre-existing file is byte-for-byte identical.
    after = _snapshot_tree(ws)
    for rel, snap_entry in before.items():
        assert after[rel] == snap_entry
    for rel, raw in original_bytes.items():
        assert (ws / rel).read_bytes() == raw

    # Verify both legacy runs remain intact.
    conn = sqlite3.connect(str(ws / "state" / "dataforge.sqlite"))
    try:
        run_ids = [r[0] for r in conn.execute("SELECT run_id FROM runs ORDER BY run_id").fetchall()]
    finally:
        conn.close()
    assert run_ids == ["run-legacy-1", "run-legacy-2"]

    # Re-running ensure_project_identity is idempotent and preserves exact project_id.
    reopened = ensure_project_identity(ws, display_name="Ignored New Name")
    assert reopened.project_id == identity.project_id
    assert reopened.display_name == "Multi Study Corpus"
    assert reopened.created_at == identity.created_at
    assert reopened.origin == "opened_legacy"


def test_create_project_in_empty_dir_and_rejections(tmp_path: Path) -> None:
    # Valid empty dir
    empty = tmp_path / "folder-name-abc"
    empty.mkdir()
    created = create_project(
        empty,
        display_name="My Research Project",
        initializer=lambda root: init_workspace(root, persist_identity=False),
    )
    assert created.persisted is True
    assert created.origin == "created"
    assert created.display_name == "My Research Project"
    assert created.project_id is not None
    assert empty.name == "folder-name-abc"
    meta_file = project_metadata_path(empty)
    assert meta_file.is_file()
    stored = json.loads(meta_file.read_text(encoding="utf-8"))
    assert set(stored) == {
        "schema_version",
        "project_id",
        "display_name",
        "created_at",
        "updated_at",
        "origin",
    }

    # Reject non-empty directory
    non_empty = tmp_path / "has-files"
    non_empty.mkdir()
    keep = non_empty / "user-notes.md"
    keep.write_text("do not delete", encoding="utf-8")
    with pytest.raises(ProjectIdentityError) as exc_info:
        create_project(non_empty, display_name="Bad Target")
    assert exc_info.value.code == "PROJECT_DIR_NOT_EMPTY"
    assert keep.read_text(encoding="utf-8") == "do not delete"
    assert [p.name for p in non_empty.iterdir()] == ["user-notes.md"]

    # Reject symlink directory
    link = tmp_path / "symlink-dir"
    target = tmp_path / "real-empty"
    target.mkdir()
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ProjectIdentityError) as exc_info:
        create_project(link, display_name="Via Symlink")
    assert exc_info.value.code == "PROJECT_SYMLINK_FORBIDDEN"
    assert list(target.iterdir()) == []

    # Reject missing directory
    with pytest.raises(ProjectIdentityError) as exc_info:
        create_project(tmp_path / "does-not-exist", display_name="Missing")
    assert exc_info.value.code == "PROJECT_PATH_INVALID"


def test_create_project_rolls_back_on_interrupted_or_failed_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "rollback-ws"
    ws.mkdir()

    def _boom_init(root: Path) -> None:
        (root / "state").mkdir()
        (root / "state" / "partial.sqlite").write_bytes(b"half")
        raise RuntimeError("simulated interruption")

    with pytest.raises(RuntimeError, match="simulated interruption"):
        create_project(ws, display_name="Failed Init", initializer=_boom_init)
    assert list(ws.iterdir()) == []

    # Also fail during atomic_write_bytes after initializer succeeds.
    import dataforge_workbench.state.project_identity as mod

    def _fail_write(*_args, **_kwargs) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(mod, "atomic_write_bytes", _fail_write)
    with pytest.raises(ProjectIdentityError) as exc_info:
        create_project(
            ws,
            display_name="Failed Write",
            initializer=lambda root: init_workspace(root, persist_identity=False),
        )
    assert exc_info.value.code == "PROJECT_WRITE_FAILED"
    assert list(ws.iterdir()) == []


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX chmod read-only check skipped on Windows/root")
def test_unwritable_directory_fails_closed(tmp_path: Path) -> None:
    ws = tmp_path / "readonly-ws"
    ws.mkdir()
    os.chmod(ws, stat.S_IRUSR | stat.S_IXUSR)
    try:
        with pytest.raises(ProjectIdentityError) as exc_info:
            create_project(ws, display_name="Read Only")
        assert exc_info.value.code == "PROJECT_PERMISSION_DENIED"
        assert exc_info.value.diagnostic_code == "DF002"
    finally:
        os.chmod(ws, stat.S_IRWXU)


def test_duplicate_display_names_allowed_with_distinct_project_ids(tmp_path: Path) -> None:
    ws1 = tmp_path / "study-a"
    ws2 = tmp_path / "study-b"
    ws1.mkdir()
    ws2.mkdir()
    id1 = create_project(ws1, display_name="Same Title", initializer=lambda r: init_workspace(r, persist_identity=False))
    id2 = create_project(ws2, display_name="Same Title", initializer=lambda r: init_workspace(r, persist_identity=False))
    assert id1.display_name == id2.display_name == "Same Title"
    assert id1.project_id != id2.project_id


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        "../escape",
        "..\\escape",
        "nested/name",
        "nested\\name",
        "..",
        ".",
        "bad\x00name",
        "bad\nname",
        "C:relative",
        "x" * 121,
    ],
)
def test_display_name_rejects_traversal_and_invalid_values(tmp_path: Path, bad_name: str) -> None:
    ws = tmp_path / "safe-dir"
    ws.mkdir()
    with pytest.raises(ProjectIdentityError) as exc_info:
        create_project(ws, display_name=bad_name)
    assert exc_info.value.code == "PROJECT_DISPLAY_NAME_INVALID"
    assert list(ws.iterdir()) == []

    # Even when renaming an existing project, traversal names fail and leave files untouched.
    created = create_project(ws, display_name="Safe Name", initializer=lambda r: init_workspace(r, persist_identity=False))
    with pytest.raises(ProjectIdentityError) as exc_info:
        rename_project(ws, bad_name)
    assert exc_info.value.code == "PROJECT_DISPLAY_NAME_INVALID"
    after = inspect_project_identity(ws)
    assert after is not None
    assert after.project_id == created.project_id
    assert after.display_name == "Safe Name"


def test_preexisting_path_like_display_name_never_touches_filesystem(tmp_path: Path) -> None:
    ws = tmp_path / "weird-display"
    _make_legacy_workspace(ws)
    meta = project_metadata_path(ws)
    meta.parent.mkdir(parents=True, exist_ok=True)
    pid = str(uuid.uuid4())
    meta.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "project_id": pid,
                "display_name": "../outside/escape",
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
                "origin": "created",
            }
        ),
        encoding="utf-8",
    )
    inspected = inspect_project_identity(ws)
    assert inspected is not None
    assert inspected.project_id == pid
    assert inspected.display_name == "../outside/escape"
    assert not (tmp_path / "outside").exists()


def test_rename_changes_display_name_only_and_preserves_folder_and_id(tmp_path: Path) -> None:
    ws = tmp_path / "original-folder-name"
    ws.mkdir()
    created = create_project(
        ws,
        display_name="Initial Label",
        initializer=lambda r: init_workspace(r, persist_identity=False),
    )
    db_bytes_before = (ws / "state" / "dataforge.sqlite").read_bytes()

    renamed = rename_project(ws, "Updated Label")
    assert renamed.project_id == created.project_id
    assert renamed.display_name == "Updated Label"
    assert renamed.created_at == created.created_at
    assert renamed.origin == "created"
    assert ws.exists()
    assert ws.name == "original-folder-name"
    assert (ws / "state" / "dataforge.sqlite").read_bytes() == db_bytes_before


def test_move_workspace_preserves_id_and_flags_reauth_required(tmp_path: Path) -> None:
    old_ws = tmp_path / "old-location"
    new_ws = tmp_path / "moved-location"
    old_ws.mkdir()
    created = create_project(
        old_ws,
        display_name="Movable Project",
        initializer=lambda r: init_workspace(r, persist_identity=False),
    )
    assert created.project_id is not None
    known = [KnownProjectLocation(project_id=created.project_id, workspace_path=str(old_ws))]

    old_ws.rename(new_ws)
    conflict = detect_project_conflict(new_ws, known_projects=known)
    assert conflict is not None
    assert conflict.kind == "moved"
    assert conflict.project_id == created.project_id
    assert conflict.reauth_required is True

    inspected = inspect_project_identity(new_ws, known_projects=known)
    assert inspected is not None
    assert inspected.project_id == created.project_id
    assert inspected.location_changed is True
    assert inspected.reauth_required is True
    assert inspected.duplicate_detected is False


def test_duplicate_project_id_requires_explicit_choice_and_strips_grants_on_fork(
    tmp_path: Path,
) -> None:
    orig = tmp_path / "original-ws"
    copy = tmp_path / "copied-ws"
    orig.mkdir()
    created = create_project(
        orig,
        display_name="Original",
        initializer=lambda r: init_workspace(r, persist_identity=False),
    )
    assert created.project_id is not None
    shutil.copytree(orig, copy)

    # Simulate stale extra grant/token fields accidentally copied inside project.json.
    copy_meta = project_metadata_path(copy)
    raw = json.loads(copy_meta.read_text(encoding="utf-8"))
    raw["agent_grants"] = ["grant-secret-1"]
    raw["tokens"] = {"api": "should-never-survive-fork"}
    copy_meta.write_text(json.dumps(raw), encoding="utf-8")

    known = [KnownProjectLocation(project_id=created.project_id, workspace_path=str(orig))]

    conflict = detect_project_conflict(copy, known_projects=known)
    assert conflict is not None
    assert conflict.kind == "duplicate_id"
    assert conflict.reauth_required is True

    # ensure_project_identity refuses silent acceptance when duplicate exists.
    with pytest.raises(ProjectIdentityError) as exc_info:
        ensure_project_identity(copy, known_projects=known)
    assert exc_info.value.code == "PROJECT_DUPLICATE_ID"

    # Missing explicit choice fails closed.
    with pytest.raises(ProjectIdentityError) as exc_info:
        resolve_duplicate_project_id(copy, action=None, known_projects=known)
    assert exc_info.value.code == "PROJECT_DUPLICATE_ID"

    # Fork generates a brand-new project_id and strips all grants/tokens.
    forked = resolve_duplicate_project_id(
        copy,
        action="fork_new_id",
        known_projects=known,
        display_name="Copied Study",
        existing_grants={"hf_token": "secret", "agent_read": "grant"},
    )
    assert forked.action == "fork_new_id"
    assert forked.previous_project_id == created.project_id
    assert forked.identity.project_id is not None
    assert forked.identity.project_id != created.project_id
    assert forked.identity.origin == "cloned"
    assert forked.identity.display_name == "Copied Study"
    assert forked.grants_cleared is True
    assert forked.reauth_required is True
    assert forked.location_changed is True
    assert "agent_grants" in forked.scrubbed_grants
    assert "tokens" in forked.scrubbed_grants
    assert "hf_token" in forked.scrubbed_grants

    stored_copy = json.loads(copy_meta.read_text(encoding="utf-8"))
    assert "agent_grants" not in stored_copy
    assert "tokens" not in stored_copy
    assert stored_copy["project_id"] == forked.identity.project_id
    # Original workspace stays untouched with original ID.
    assert inspect_project_identity(orig).project_id == created.project_id

    # Also test explicit reattach on a separate copy.
    copy2 = tmp_path / "reattach-ws"
    shutil.copytree(orig, copy2)
    reattached = resolve_duplicate_project_id(
        copy2,
        action="reattach",
        known_projects=known,
    )
    assert reattached.action == "reattach"
    assert reattached.identity.project_id == created.project_id
    assert reattached.reauth_required is True
    assert reattached.grants_cleared is True


def test_corrupt_and_symlinked_project_metadata_fail_closed(tmp_path: Path) -> None:
    ws = tmp_path / "corrupt-ws"
    _make_legacy_workspace(ws)
    meta = project_metadata_path(ws)
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ProjectIdentityError) as exc_info:
        inspect_project_identity(ws)
    assert exc_info.value.code == "PROJECT_METADATA_INVALID"

    adapter = DesktopAdapter(start_workers=False)
    assert _dispatch(adapter, "workspace.check", {"workspace": str(ws)}) == {"state": "invalid"}

    # Unsupported schema_version fails closed.
    meta.write_text(
        json.dumps(
            {
                "schema_version": 99,
                "project_id": str(uuid.uuid4()),
                "display_name": "Future",
                "origin": "created",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ProjectIdentityError) as exc_info:
        inspect_project_identity(ws)
    assert exc_info.value.code == "PROJECT_METADATA_INVALID"

    # Symlinked project.json fails closed.
    outside = tmp_path / "outside.json"
    outside.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "project_id": str(uuid.uuid4()),
                "display_name": "Outside",
                "origin": "created",
            }
        ),
        encoding="utf-8",
    )
    meta.unlink()
    meta.symlink_to(outside)
    with pytest.raises(ProjectIdentityError) as exc_info:
        inspect_project_identity(ws)
    assert exc_info.value.code == "PROJECT_SYMLINK_FORBIDDEN"
    assert _dispatch(adapter, "workspace.check", {"workspace": str(ws)}) == {"state": "invalid"}


def test_concurrent_double_open_never_mints_conflicting_ids(tmp_path: Path) -> None:
    ws = tmp_path / "concurrent-legacy"
    _make_legacy_workspace(ws)
    barrier = threading.Barrier(6)
    results: list[str] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def _worker() -> None:
        try:
            barrier.wait(timeout=5)
            ident = ensure_project_identity(ws, display_name="Concurrent Study")
            with lock:
                assert ident.project_id is not None
                results.append(ident.project_id)
        except BaseException as exc:  # noqa: BLE001
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors
    assert len(results) == 6
    assert len(set(results)) == 1
    assert inspect_project_identity(ws).project_id == results[0]


def test_cli_and_desktop_adapter_init_and_reopen_compatibility(tmp_path: Path) -> None:
    # CLI parser accepts optional --name without breaking existing init invocation.
    parser = _build_parser()
    parsed = parser.parse_args(["init", "--workspace", str(tmp_path / "cli-ws"), "--name", "CLI Project"])
    assert parsed.name == "CLI Project"
    parsed_default = parser.parse_args(["init", "--workspace", str(tmp_path / "cli-ws")])
    assert parsed_default.name is None

    cli_ws = tmp_path / "cli-ws"
    init_res = init_workspace(cli_ws, display_name="CLI Project")
    assert init_res["origin"] == "created"
    assert init_res["display_name"] == "CLI Project"
    assert init_res["project_id"]
    assert init_res["project_schema_version"] == 1

    # Desktop adapter recognizes the CLI-created project and preserves exact project_id.
    adapter = DesktopAdapter(start_workers=False)
    checked = _dispatch(adapter, "workspace.check", {"workspace": str(cli_ws)})
    assert checked["state"] == "valid"
    assert checked["project_id"] == init_res["project_id"]
    assert checked["display_name"] == "CLI Project"
    assert checked["has_identity"] is True

    # Explicit workspace.init on an existing valid project keeps project_id & created=False.
    reinit = _dispatch(adapter, "workspace.init", {"workspace": str(cli_ws)})
    assert reinit["state"] == "valid"
    assert reinit["created"] is False
    assert reinit["project_id"] == init_res["project_id"]
    assert reinit["display_name"] == "CLI Project"

    # Explicit workspace.init on legacy workspace persists identity safely.
    legacy = tmp_path / "legacy-via-adapter"
    _make_legacy_workspace(legacy)
    before_db = (legacy / "state" / "dataforge.sqlite").read_bytes()
    upgraded = _dispatch(adapter, "workspace.init", {"workspace": str(legacy)})
    assert upgraded["state"] == "valid"
    assert upgraded["created"] is False
    assert upgraded["has_identity"] is True
    assert upgraded["origin"] == "opened_legacy"
    assert upgraded["project_id"] is not None
    assert (legacy / "state" / "dataforge.sqlite").read_bytes() == before_db

    # Ensure project_metadata_dir lives inside workspace root (no extra wrapper dir).
    assert (legacy / PROJECT_METADATA_DIR_NAME / PROJECT_METADATA_FILE_NAME).is_file()

    # Desktop adapter rejects symlinked .dataforge dir on init.
    bad_ws = tmp_path / "bad-adapter-ws"
    bad_ws.mkdir()
    outside = tmp_path / "outside-meta"
    outside.mkdir()
    (bad_ws / PROJECT_METADATA_DIR_NAME).symlink_to(outside, target_is_directory=True)
    with pytest.raises(ProtocolFault) as exc_info:
        _dispatch(adapter, "workspace.init", {"workspace": str(bad_ws)})
    assert exc_info.value.code == "DF003"
