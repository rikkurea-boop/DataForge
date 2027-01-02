"""Tests for v0.6.1 Gói 3: canonical contracts, ARCH-04 commit ledger, ARCH-03 scheduler, and MM-S07 2PC reconciler."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import threading
import uuid
from pathlib import Path

import pytest

from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.commit_state import (
    CommitConflictError,
    CommitLedger,
    CommitState,
)
from dataforge_workbench.desktop.errors import ProtocolFault
from dataforge_workbench.desktop.protocol import (
    _REQUEST_METHODS,
    PROTOCOL_VERSION,
    parse_request,
)
from dataforge_workbench.desktop.scheduler import (
    BackpressureError,
    BoundedRequestScheduler,
    RequestLane,
    classify_request_lane,
)
from dataforge_workbench.domain.artifact import ArtifactRef
from dataforge_workbench.studio import (
    BundleReconcileReport,
    MultimodalBundleStore,
    MultimodalSample,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_png_bytes(width: int, height: int, payload: bytes = b"px") -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + b"\x00\x00\x00\x00" + payload


def _build_minimal_vlm_bundle(
    store: MultimodalBundleStore,
    raw_dir: Path,
    *,
    tag: str,
    image_bytes: bytes | None = None,
):
    img = raw_dir / f"{tag}.png"
    img.write_bytes(image_bytes if image_bytes is not None else _make_png_bytes(32, 32, payload=tag.encode("utf-8")))
    asset = store.register_asset(img, media_type="image/png", rights={"license": "apache-2.0"})
    samples = [
        MultimodalSample(
            sample_id=f"{tag}-s1",
            split="train",
            split_group=f"{tag}-grp-1",
            messages=(
                {"role": "user", "content": [{"type": "image", "rel_path": "images/a.png", "asset_digest": asset.asset_digest}, {"type": "text", "text": "describe"}]},
                {"role": "assistant", "content": f"caption-{tag}"},
            ),
        )
    ]
    return store.build_bundle(samples, modality="vlm")


def test_canonical_contracts_check_matches_codebase_and_strict_protocol() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "generate_contracts.py"), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"contracts drift failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"

    methods_doc = json.loads((REPO_ROOT / "contracts" / "live" / "methods.json").read_text(encoding="utf-8"))
    mcp_doc = json.loads((REPO_ROOT / "contracts" / "mcp" / "tools.json").read_text(encoding="utf-8"))
    errors_doc = json.loads((REPO_ROOT / "contracts" / "errors" / "codes.json").read_text(encoding="utf-8"))

    contract_methods = {entry["method"]: entry for entry in methods_doc["methods"]}
    assert set(contract_methods) == set(_REQUEST_METHODS)
    assert len(contract_methods) == 109
    assert contract_methods["shutdown"]["internal_sidecar_only"] is True
    for method_name, entry in contract_methods.items():
        assert classify_request_lane(method_name).value == entry["lane"]

    assert mcp_doc["tool_count"] == 17
    assert len(mcp_doc["tools"]) == 17
    assert any(item["code"] == "DF618" for item in errors_doc["codes"])

    # Red-Team 1/3 guardrail: protocol parser must continue rejecting unknown keys.
    bad_frame = json.dumps(
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": str(uuid.uuid4()),
            "method": "health.ping",
            "payload": {"unexpected_smuggled_key": "100"},
        }
    ).encode("utf-8")
    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(bad_frame)
    assert exc_info.value.code == "DF618"


def test_arch04_commit_ledger_idempotency_conflict_and_retry() -> None:
    ledger = CommitLedger(max_entries=16)

    replayed, rec1 = ledger.begin("req-1", "dataset.rename", "idem-abc")
    assert replayed is False
    assert rec1.state == CommitState.IN_FLIGHT

    # Concurrent duplicate in-flight key raises CommitConflictError.
    with pytest.raises(CommitConflictError):
        ledger.begin("req-2", "dataset.rename", "idem-abc")

    committed = ledger.mark_committed("req-1", "dataset.rename", "idem-abc", {"ok": True, "display_name": "Clean"})
    assert committed.state == CommitState.COMMITTED

    # Duplicate retry after client timeout replays cached result without re-running mutation.
    replayed_again, cached = ledger.begin("req-3", "dataset.rename", "idem-abc")
    assert replayed_again is True
    assert cached.result == {"ok": True, "display_name": "Clean"}
    assert ledger.lookup(request_id="req-1") == committed

    # Failed execution allows safe retry with the same idempotency_key.
    ledger.begin("req-4", "job.submit", "idem-fail")
    failed = ledger.mark_failed("req-4", "job.submit", "idem-fail", "DF910")
    assert failed.state == CommitState.FAILED
    assert failed.error_code == "DF910"

    replayed_retry, retry_rec = ledger.begin("req-5", "job.submit", "idem-fail")
    assert replayed_retry is False
    assert retry_rec.state == CommitState.IN_FLIGHT
    assert retry_rec.request_id == "req-5"


def test_arch04_desktop_adapter_dispatch_idempotent(monkeypatch, tmp_path: Path) -> None:
    adapter = DesktopAdapter(start_workers=False)
    calls = 0

    def _fake_untracked(_request):
        nonlocal calls
        calls += 1
        return {"state": "initialized", "calls": calls, "workspace": str(tmp_path)}

    monkeypatch.setattr(adapter, "_dispatch_untracked", _fake_untracked)
    req1 = parse_request(
        json.dumps(
            {
                "protocol": PROTOCOL_VERSION,
                "type": "request",
                "id": str(uuid.uuid4()),
                "method": "workspace.init",
                "payload": {"workspace": str(tmp_path)},
            }
        ).encode("utf-8")
    )
    req2 = parse_request(
        json.dumps(
            {
                "protocol": PROTOCOL_VERSION,
                "type": "request",
                "id": str(uuid.uuid4()),
                "method": "workspace.init",
                "payload": {"workspace": str(tmp_path)},
            }
        ).encode("utf-8")
    )
    try:
        res1 = adapter.dispatch_idempotent(req1, idempotency_key="ws-init-001")
        res2 = adapter.dispatch_idempotent(req2, idempotency_key="ws-init-001")
        assert res1 == res2 == {"state": "initialized", "calls": 1, "workspace": str(tmp_path)}
        assert calls == 1
        assert adapter.commit_ledger.lookup(request_id=req1.request_id).state == CommitState.COMMITTED
    finally:
        adapter.close()


def test_arch03_bounded_scheduler_control_lane_fifo_write_and_backpressure() -> None:
    scheduler = BoundedRequestScheduler(
        max_control_workers=1,
        max_control_pending=4,
        max_read_workers=2,
        max_read_pending=4,
        max_write_pending=2,
    )
    assert classify_request_lane("health.ping") is RequestLane.CONTROL
    assert classify_request_lane("job.status") is RequestLane.CONTROL
    assert classify_request_lane("dataset.page") is RequestLane.READ
    assert classify_request_lane("workspace.init") is RequestLane.WRITE

    write_started = threading.Event()
    release_write = threading.Event()
    write_order: list[int] = []

    try:
        def _blocking_write() -> str:
            write_started.set()
            assert release_write.wait(timeout=5.0)
            write_order.append(1)
            return "w1"

        def _second_write() -> str:
            write_order.append(2)
            return "w2"

        f_w1 = scheduler.submit("workspace.init", _blocking_write, workspace_key="/ws/a")
        assert write_started.wait(timeout=2.0)

        # Second write on same workspace queues cleanly (total 2 in-flight/queued == max_write_pending).
        f_w2 = scheduler.submit("dataset.rename", _second_write, workspace_key="/ws/a")

        # Control lane must remain responsive and finish immediately while write is blocked!
        f_ctrl = scheduler.submit("job.status", lambda: {"status": "ok"}, workspace_key="/ws/a")
        assert f_ctrl.result(timeout=2.0) == {"status": "ok"}

        # Saturating write lane for /ws/a must fail fast with BackpressureError.
        with pytest.raises(BackpressureError):
            scheduler.submit("review.accept", lambda: "w3", workspace_key="/ws/a")

        release_write.set()
        assert f_w1.result(timeout=2.0) == "w1"
        assert f_w2.result(timeout=2.0) == "w2"
        assert write_order == [1, 2]

        stats = scheduler.stats()
        assert stats.control_submitted == 1
        assert stats.write_submitted == 2
        assert stats.rejected_backpressure == 1
        assert stats.in_flight_control == 0
        assert stats.in_flight_write == 0
    finally:
        release_write.set()
        scheduler.shutdown(wait=True)


def test_mm_s07_bundle_2pc_journal_and_crash_recovery_reconciler(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    with MultimodalBundleStore.for_workspace(ws) as store:
        # 1. Normal bundle build writes committed journal row and passes reconcile cleanly.
        manifest_ok = _build_minimal_vlm_bundle(store, raw_dir, tag="ok")
        journal_row = store.state_repo._connection.execute(
            "SELECT commit_state FROM multimodal_bundle_commits WHERE bundle_id = ?",
            (manifest_ok.bundle_id,),
        ).fetchone()
        assert journal_row is not None
        assert journal_row["commit_state"] == "committed"

        clean_report = store.reconcile_bundle_store()
        assert isinstance(clean_report, BundleReconcileReport)
        assert clean_report.ok is True
        assert clean_report.corrupt_bundles == ()
        assert clean_report.orphan_artifacts == ()

        # 2. Simulate crash between artifact publish and SQLite transaction commit (MM-S07):
        #    journal stays 'preparing', orphan manifest + shard exist in ArtifactStore, no row in multimodal_bundles.
        orphan_manifest_id = "mm-manifest:" + ("a" * 64)
        orphan_shard_id = "mm-shard:" + ("b" * 64)
        for art_id, payload in ((orphan_manifest_id, b'{"orphan":true}\n'), (orphan_shard_id, b'{"sample":"orphan"}\n')):
            temp = store.artifact_store.put_temp()
            try:
                temp.write(payload)
                temp.close()
                store.artifact_store.publish_atomic(temp, artifact_id=art_id)
            finally:
                temp.discard()

        # Also drop a stale temp file in tmp_dir.
        stale_tmp = store.artifact_store.tmp_dir / "crashed-upload.tmp"
        stale_tmp.write_bytes(b"incomplete")

        with store.state_repo.transaction() as conn:
            conn.execute(
                """
                INSERT INTO multimodal_bundle_commits (
                    bundle_id, bundle_digest, manifest_artifact_id,
                    shard_artifact_ids_json, commit_state, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'preparing', '2026-12-07T00:00:00Z', '2026-12-07T00:00:00Z')
                """,
                (
                    "mmb-orphan00000001",
                    "sha256:" + ("a" * 64),
                    orphan_manifest_id,
                    json.dumps([orphan_shard_id]),
                ),
            )

        dry_report = store.reconcile_bundle_store(prune_orphans=False)
        assert dry_report.ok is False
        assert dry_report.aborted_commits == ("mmb-orphan00000001",)
        assert set(dry_report.orphan_artifacts) == {orphan_manifest_id, orphan_shard_id}
        assert dry_report.pruned_artifacts == ()
        assert dry_report.stale_temp_files == ("crashed-upload.tmp",)

        prune_report = store.reconcile_bundle_store(prune_orphans=True)
        assert prune_report.ok is True
        assert set(prune_report.pruned_artifacts) == {orphan_manifest_id, orphan_shard_id}
        assert not store.artifact_store.exists(ArtifactRef(orphan_manifest_id, ""))
        assert not store.artifact_store.exists(ArtifactRef(orphan_shard_id, ""))
        assert not stale_tmp.exists()
        # Committed bundle remains completely intact!
        assert store.verify_bundle(manifest_ok.bundle_id)["ok"] is True

        # 3. Missing shard on a committed bundle must be flagged 'corrupt' without deleting SQLite row.
        assert store.artifact_store.delete_object_if_present(manifest_ok.shards[0].artifact_id) is True
        corrupt_report = store.reconcile_bundle_store(prune_orphans=True)
        assert corrupt_report.ok is False
        assert corrupt_report.corrupt_bundles == (manifest_ok.bundle_id,)
        corrupt_row = store.state_repo._connection.execute(
            "SELECT commit_state FROM multimodal_bundle_commits WHERE bundle_id = ?",
            (manifest_ok.bundle_id,),
        ).fetchone()
        assert corrupt_row is not None
        assert corrupt_row["commit_state"] == "corrupt"
        # SQLite user metadata row is preserved for diagnostics/recovery.
        still_present = store.state_repo._connection.execute(
            "SELECT bundle_id FROM multimodal_bundles WHERE bundle_id = ?",
            (manifest_ok.bundle_id,),
        ).fetchone()
        assert still_present is not None


def test_sec01_verify_windows_owner_sid_accepts_token_owner_and_rejects_foreign(
    monkeypatch, tmp_path: Path
) -> None:
    import ctypes

    from dataforge_workbench.security import windows_acl

    class _FakeApi:
        def __init__(self, *, path_owner_ptr: int, user_ptr: int, token_owner_ptr: int) -> None:
            self.path_owner_ptr = path_owner_ptr
            self.user_ptr = user_ptr
            self.token_owner_ptr = token_owner_ptr

        def GetCurrentProcess(self) -> int:
            return 100

        def CloseHandle(self, _h) -> int:
            return 1

        def LocalFree(self, _p) -> int:
            return 0

        def OpenProcessToken(self, _proc, _access, out_tok) -> int:
            ctypes.cast(out_tok, ctypes.POINTER(ctypes.c_void_p))[0] = 200
            return 1

        def GetTokenInformation(self, _tok, info_class, buf, buf_len, req_out) -> int:
            need = ctypes.sizeof(windows_acl._SidAndAttributes) if info_class == 1 else ctypes.sizeof(windows_acl._TokenOwner)
            ctypes.cast(req_out, ctypes.POINTER(ctypes.wintypes.DWORD))[0] = need
            if buf is None or buf_len < need:
                return 0
            if info_class == 1:
                struct_val = windows_acl._SidAndAttributes.from_buffer(buf)
                struct_val.Sid = self.user_ptr
            else:
                struct_val = windows_acl._TokenOwner.from_buffer(buf)
                struct_val.Owner = self.token_owner_ptr
            return 1

        def GetNamedSecurityInfoW(self, _path, _obj, _info, out_owner, _g, _d, _s, out_sd) -> int:
            ctypes.cast(out_owner, ctypes.POINTER(ctypes.c_void_p))[0] = self.path_owner_ptr
            ctypes.cast(out_sd, ctypes.POINTER(ctypes.c_void_p))[0] = 300
            return 0

        def EqualSid(self, a, b) -> int:
            va = a.value if hasattr(a, "value") else a
            vb = b.value if hasattr(b, "value") else b
            return int(bool(va) and bool(vb) and va == vb)

    monkeypatch.setattr(windows_acl.ctypes, "get_last_error", lambda: 122, raising=False)

    # Case 1: Path owned by elevated TokenOwner (e.g. BUILTIN\Administrators) passes.
    api_admin = _FakeApi(path_owner_ptr=999, user_ptr=111, token_owner_ptr=999)
    monkeypatch.setattr(windows_acl, "_win32_security_apis", lambda: (api_admin, api_admin))
    windows_acl.verify_windows_owner_sid(tmp_path)

    # Case 2: Path owned by foreign SID matching neither TokenUser nor TokenOwner fails closed.
    api_foreign = _FakeApi(path_owner_ptr=777, user_ptr=111, token_owner_ptr=999)
    monkeypatch.setattr(windows_acl, "_win32_security_apis", lambda: (api_foreign, api_foreign))
    with pytest.raises(PermissionError, match="not owned by current user"):
        windows_acl.verify_windows_owner_sid(tmp_path)
