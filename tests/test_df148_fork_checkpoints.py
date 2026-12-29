"""Tests for DF-148: Project-scoped immutable checkpoints, branches, and GC on ModelGitStore."""

from __future__ import annotations

import errno
import hashlib
import os
import sqlite3
from pathlib import Path

import pytest

from dataforge_workbench.labs import (
    ENTITY_TABLES,
    CheckpointIntegrityError,
    DuplicateBranchError,
    HeadConflictError,
    IdempotencyConflictError,
    ModelGitStore,
    ProjectScopeError,
    fork_checkpoint_branch,
    resolve_project_id_from_workspace,
    save_verified_checkpoint,
)
from dataforge_workbench.sdk import DataForgeSDK
from dataforge_workbench.state import create_project


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_fixture_files(root: Path) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    base = root / "base_model.safetensors"
    base.write_bytes(b"BASE-MODEL-WEIGHTS-" * 1024)
    dataset = root / "train.jsonl"
    dataset.write_bytes(b'{"prompt":"hi","completion":"xin chao"}\n')
    ad1 = root / "adapter_m1.safetensors"
    ad1.write_bytes(b"ADAPTER-V1")
    ad2 = root / "adapter_m2.safetensors"
    ad2.write_bytes(b"ADAPTER-V2-GENERAL")
    ad3 = root / "adapter_m3.safetensors"
    ad3.write_bytes(b"ADAPTER-V3-TERMS")
    ad4 = root / "adapter_m4.safetensors"
    ad4.write_bytes(b"ADAPTER-V4-CONTRACT")
    out4 = root / "summary_m4.json"
    out4.write_bytes(b'{"loss":0.42}')
    opt = root / "optimizer_m2.pt"
    opt.write_bytes(b"OPTIMIZER-STATE-STEP-800")
    return {
        "base": base,
        "dataset": dataset,
        "ad1": ad1,
        "ad2": ad2,
        "ad3": ad3,
        "ad4": ad4,
        "out4": out4,
        "opt": opt,
    }


def _dataset_spec(path: Path, version: str = "v1", split: str = "train") -> dict[str, object]:
    return {"name": "vi-legal", "version": version, "split": split, "path": str(path), "row_count": 100}


def test_fork_two_branches_from_non_head_checkpoint_and_reopen(tmp_path: Path) -> None:
    files = _write_fixture_files(tmp_path / "files")
    db_path = tmp_path / "model_git.sqlite"
    pid = "proj-fork-01"

    with ModelGitStore(db_path) as store:
        m1 = store.save_checkpoint(
            pid,
            "main",
            name="M1",
            dataset=_dataset_spec(files["dataset"], version="v1"),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad1"],
            config={"lr": 1e-4, "lora_r": 16},
            run_id="run-1",
            environment={"device": "cpu", "python": "3.11"},
            auto_create_branch=True,
        )
        m2 = store.save_checkpoint(
            pid,
            "main",
            name="M2",
            dataset=_dataset_spec(files["dataset"], version="v1"),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad2"],
            resumable_state_path=files["opt"],
            config={"lr": 2e-4, "lora_r": 16},
            run_id="run-2",
            environment={"device": "cpu", "python": "3.11"},
            eval_evidence_ref={"metric_name": "bleu_general", "metric_value": 0.78, "split_name": "held_out"},
            expected_head_checkpoint_id=m1["checkpoint_id"],
        )
        # Advance main past M2 to M3.
        m3 = store.save_checkpoint(
            pid,
            "main",
            name="M3",
            dataset=_dataset_spec(files["dataset"], version="v2"),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad3"],
            config={"lr": 3e-4, "lora_r": 32},
            run_id="run-3",
            environment={"device": "cpu", "python": "3.11"},
            expected_head_checkpoint_id=m2["checkpoint_id"],
        )

        # Fork TWO branches from historical non-head M2 while main is already at M3.
        br_contract = store.fork_branch(
            pid,
            "contract-vn",
            m2["checkpoint_id"],
            source_branch_name="main",
            expected_source_head_checkpoint_id=m3["checkpoint_id"],
        )
        br_draft = store.fork_branch(
            pid,
            "draft-exp",
            m2["checkpoint_id"],
            create_draft=True,
            draft_name="Draft from M2",
            draft_config_patch={"lr": 5e-5},
        )
        assert br_contract["head_checkpoint_id"] == m2["checkpoint_id"]
        assert br_contract["incremental_bytes_written"] == 0
        assert br_draft["draft_checkpoint_id"] is not None
        assert br_draft["incremental_bytes_written"] == 0

        # Draft checkpoint must NOT inherit parent's eval score.
        draft_ckpt = store.get_checkpoint(pid, br_draft["draft_checkpoint_id"])
        assert draft_ckpt["is_draft"] is True
        assert draft_ckpt["eval_evidence_ref"] is None
        assert draft_ckpt["parent_checkpoint_id"] == m2["checkpoint_id"]
        assert draft_ckpt["config"]["lr"] == 5e-5

        # Modify contract-vn branch -> M4.
        m4 = store.save_checkpoint(
            pid,
            "contract-vn",
            name="M4",
            dataset=_dataset_spec(files["dataset"], version="v1"),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad4"],
            output_files=[files["out4"]],
            config={"lr": 1.5e-4, "lora_r": 16},
            run_id="run-4",
            environment={"device": "cpu", "python": "3.11"},
            expected_head_checkpoint_id=m2["checkpoint_id"],
        )
        assert m4["incremental_bytes_written"] == files["ad4"].stat().st_size + files["out4"].stat().st_size

        # Deduplicate unchanged checkpoint save: returns same checkpoint and 0 bytes.
        m4_dup = store.save_checkpoint(
            pid,
            "contract-vn",
            name="M4",
            dataset=_dataset_spec(files["dataset"], version="v1"),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad4"],
            output_files=[files["out4"]],
            config={"lr": 1.5e-4, "lora_r": 16},
            run_id="run-4",
            environment={"device": "cpu", "python": "3.11"},
        )
        assert m4_dup["checkpoint_id"] == m4["checkpoint_id"]
        assert m4_dup["reused"] is True
        assert m4_dup["incremental_bytes_written"] == 0

    # Reopen store from disk and verify digests, branch heads, and ancestry.
    with ModelGitStore(db_path) as reopened:
        assert reopened.checkout_checkpoint(pid, "main")["checkpoint_id"] == m3["checkpoint_id"]
        assert reopened.checkout_checkpoint(pid, "contract-vn")["checkpoint_id"] == m4["checkpoint_id"]
        assert reopened.checkout_checkpoint(pid, "draft-exp")["checkpoint_id"] == br_draft["draft_checkpoint_id"]

        m2_reloaded = reopened.get_checkpoint(pid, m2["checkpoint_id"])
        m3_reloaded = reopened.get_checkpoint(pid, m3["checkpoint_id"])
        m4_reloaded = reopened.get_checkpoint(pid, m4["checkpoint_id"])
        assert m2_reloaded["content_digest"] == m2["content_digest"]
        assert m3_reloaded["content_digest"] == m3["content_digest"]
        assert m4_reloaded["content_digest"] == m4["content_digest"]
        assert m2_reloaded["eval_evidence_ref"]["metric_value"] == 0.78
        assert m3_reloaded["eval_evidence_ref"] is None
        assert m4_reloaded["eval_evidence_ref"] is None

        ancestry_m4 = reopened.trace_checkpoint_ancestry(pid, m4["checkpoint_id"])
        assert [c["checkpoint_id"] for c in ancestry_m4] == [
            m4["checkpoint_id"],
            m2["checkpoint_id"],
            m1["checkpoint_id"],
        ]
        ancestry_m3 = reopened.trace_checkpoint_ancestry(pid, m3["checkpoint_id"])
        assert [c["checkpoint_id"] for c in ancestry_m3] == [
            m3["checkpoint_id"],
            m2["checkpoint_id"],
            m1["checkpoint_id"],
        ]
        assert reopened.verify_checkpoint_integrity(pid, m2["checkpoint_id"])["ok"] is True
        assert reopened.verify_checkpoint_integrity(pid, m3["checkpoint_id"])["ok"] is True
        assert reopened.verify_checkpoint_integrity(pid, m4["checkpoint_id"])["ok"] is True

        # Immutable checkpoint rows cannot be updated or deleted directly in SQLite.
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            reopened._conn.execute(
                "UPDATE fork_checkpoints SET name = 'tampered' WHERE checkpoint_id = ?",
                (m2["checkpoint_id"],),
            )
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            reopened._conn.execute(
                "DELETE FROM fork_checkpoints WHERE checkpoint_id = ?",
                (m2["checkpoint_id"],),
            )


def test_duplicate_branch_idempotency_and_optimistic_concurrency(tmp_path: Path) -> None:
    files = _write_fixture_files(tmp_path / "files")
    pid = "proj-conc-02"

    with ModelGitStore(tmp_path / "model_git.sqlite") as store:
        m1 = store.save_checkpoint(
            pid,
            "main",
            dataset=_dataset_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad1"],
            config={"lr": 1e-4},
            idempotency_key="save-m1-key",
            auto_create_branch=True,
        )
        # Idempotent replay returns exact same result even without moving branch.
        m1_replay = store.save_checkpoint(
            pid,
            "main",
            dataset=_dataset_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad1"],
            config={"lr": 1e-4},
            idempotency_key="save-m1-key",
            auto_create_branch=True,
        )
        assert m1_replay["idempotent_replay"] is True
        assert m1_replay["checkpoint_id"] == m1["checkpoint_id"]

        # Same idempotency key with different payload fails closed.
        with pytest.raises(IdempotencyConflictError):
            store.save_checkpoint(
                pid,
                "main",
                dataset=_dataset_spec(files["dataset"]),
                base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
                adapter_path=files["ad2"],
                config={"lr": 9e-4},
                idempotency_key="save-m1-key",
            )

        # Fork with idempotency key succeeds, replay returns same branch, duplicate fails closed.
        f1 = store.fork_branch(pid, "exp-a", m1["checkpoint_id"], idempotency_key="fork-a-key")
        f1_replay = store.fork_branch(pid, "exp-a", m1["checkpoint_id"], idempotency_key="fork-a-key")
        assert f1_replay["idempotent_replay"] is True
        assert f1_replay["branch_id"] == f1["branch_id"]

        with pytest.raises(DuplicateBranchError):
            store.fork_branch(pid, "exp-a", m1["checkpoint_id"])
        with pytest.raises(DuplicateBranchError):
            store.fork_branch(pid, "exp-a", m1["checkpoint_id"], idempotency_key="other-key")
        with pytest.raises(IdempotencyConflictError):
            store.fork_branch(pid, "exp-b", m1["checkpoint_id"], idempotency_key="fork-a-key")

        # Expected-head mismatch detects concurrent drift.
        m2 = store.save_checkpoint(
            pid,
            "main",
            dataset=_dataset_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad2"],
            config={"lr": 2e-4},
            expected_head_checkpoint_id=m1["checkpoint_id"],
        )
        with pytest.raises(HeadConflictError):
            store.save_checkpoint(
                pid,
                "main",
                dataset=_dataset_spec(files["dataset"]),
                base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
                adapter_path=files["ad3"],
                config={"lr": 3e-4},
                expected_head_checkpoint_id=m1["checkpoint_id"],
            )
        # Replaying a committed save after head drift still returns the original response.
        assert store.get_branch(pid, "main")["head_checkpoint_id"] == m2["checkpoint_id"]
        with pytest.raises(HeadConflictError):
            store.fork_branch(
                pid,
                "exp-stale",
                m1["checkpoint_id"],
                source_branch_name="main",
                expected_source_head_checkpoint_id=m1["checkpoint_id"],
            )


def test_failures_leave_no_dangling_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = _write_fixture_files(tmp_path / "files")
    pid = "proj-fail-03"

    with ModelGitStore(tmp_path / "model_git.sqlite") as store:
        m1 = store.save_checkpoint(
            pid,
            "main",
            dataset=_dataset_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad1"],
            config={"lr": 1e-4},
            auto_create_branch=True,
        )

        # 1. Missing file fails cleanly without advancing branch.
        with pytest.raises(FileNotFoundError):
            store.save_checkpoint(
                pid,
                "main",
                dataset=_dataset_spec(files["dataset"]),
                base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
                adapter_path=tmp_path / "does_not_exist.safetensors",
                config={"lr": 2e-4},
            )

        # 2. Symlink artifact is rejected fail-closed.
        symlink_ad = tmp_path / "files" / "sym_adapter.safetensors"
        symlink_ad.symlink_to(files["ad2"])
        with pytest.raises(CheckpointIntegrityError, match="symlink"):
            store.save_checkpoint(
                pid,
                "main",
                dataset=_dataset_spec(files["dataset"]),
                base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
                adapter_path=symlink_ad,
                config={"lr": 2e-4},
            )

        # 3. Simulated interrupted write / ENOSPC during fsync leaves no checkpoint or orphan blob.
        def fail_enospc(_fd: int) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(os, "fsync", fail_enospc)
        with pytest.raises(OSError) as exc_info:
            store.save_checkpoint(
                pid,
                "main",
                dataset=_dataset_spec(files["dataset"]),
                base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
                adapter_path=files["ad2"],
                config={"lr": 2e-4},
            )
        assert exc_info.value.errno == errno.ENOSPC
        monkeypatch.undo()

        # 4. Simulated failure on second artifact cleans up first staged blob and rolls back.
        with pytest.raises(FileNotFoundError):
            store.save_checkpoint(
                pid,
                "main",
                dataset=_dataset_spec(files["dataset"]),
                base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
                adapter_path=files["ad3"],
                output_files=[tmp_path / "missing_output.json"],
                config={"lr": 3e-4},
            )

        # Verify no dangling checkpoint and no stray staged blobs for ad2/ad3.
        assert store.checkpoint_count(pid) == 1
        assert store.get_branch(pid, "main")["head_checkpoint_id"] == m1["checkpoint_id"]
        ad2_sha = _sha256_bytes(files["ad2"].read_bytes())
        ad3_sha = _sha256_bytes(files["ad3"].read_bytes())
        assert not (store.blob_root / "sha256" / ad2_sha[:2] / ad2_sha).exists()
        assert not (store.blob_root / "sha256" / ad3_sha[:2] / ad3_sha).exists()
        staging = store.blob_root / ".staging"
        assert not staging.exists() or list(staging.iterdir()) == []

        # 5. Permission failure on source artifact (skipped if running as root).
        if hasattr(os, "geteuid") and os.geteuid() != 0:
            unreadable = tmp_path / "files" / "locked_adapter.safetensors"
            unreadable.write_bytes(b"SECRET")
            unreadable.chmod(0o000)
            try:
                with pytest.raises(PermissionError):
                    store.save_checkpoint(
                        pid,
                        "main",
                        dataset=_dataset_spec(files["dataset"]),
                        base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
                        adapter_path=unreadable,
                        config={"lr": 4e-4},
                    )
            finally:
                unreadable.chmod(0o644)
        assert store.checkpoint_count(pid) == 1


def test_cross_project_branch_isolation_and_df121_identity(tmp_path: Path) -> None:
    files = _write_fixture_files(tmp_path / "files")
    ws_a = tmp_path / "ws_alpha"
    ws_b = tmp_path / "ws_beta"
    ws_a.mkdir()
    ws_b.mkdir()
    create_project(ws_a, display_name="Alpha")
    create_project(ws_b, display_name="Beta")
    proj_a = resolve_project_id_from_workspace(ws_a)
    proj_b = resolve_project_id_from_workspace(ws_b)
    assert proj_a != proj_b

    with ModelGitStore(tmp_path / "model_git.sqlite") as store:
        a1 = store.save_checkpoint(
            proj_a,
            "main",
            dataset=_dataset_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad1"],
            config={"lr": 1e-4},
            auto_create_branch=True,
        )
        b1 = store.save_checkpoint(
            proj_b,
            "main",
            dataset=_dataset_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad2"],
            config={"lr": 2e-4},
            auto_create_branch=True,
        )
        # Same branch name "experiment" allowed independently in both projects.
        store.fork_branch(proj_a, "experiment", a1["checkpoint_id"])
        store.fork_branch(proj_b, "experiment", b1["checkpoint_id"])

        assert store.checkout_checkpoint(proj_a, "main")["checkpoint_id"] == a1["checkpoint_id"]
        assert store.checkout_checkpoint(proj_b, "main")["checkpoint_id"] == b1["checkpoint_id"]
        assert store.checkout_checkpoint(proj_a, "experiment")["checkpoint_id"] == a1["checkpoint_id"]
        assert store.checkout_checkpoint(proj_b, "experiment")["checkpoint_id"] == b1["checkpoint_id"]

        # Cross-project fork and read fail closed.
        with pytest.raises(ProjectScopeError):
            store.fork_branch(proj_b, "steal", a1["checkpoint_id"])
        with pytest.raises(ProjectScopeError):
            store.get_checkpoint(proj_b, a1["checkpoint_id"])
        with pytest.raises(ProjectScopeError):
            store.checkout_checkpoint(proj_b, a1["checkpoint_id"])


def test_gc_protects_referenced_blobs_and_removes_unreferenced(tmp_path: Path) -> None:
    files = _write_fixture_files(tmp_path / "files")
    pid = "proj-gc-05"

    with ModelGitStore(tmp_path / "model_git.sqlite") as store:
        m1 = store.save_checkpoint(
            pid,
            "main",
            dataset=_dataset_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad1"],
            config={"lr": 1e-4},
            auto_create_branch=True,
        )
        m2 = store.save_checkpoint(
            pid,
            "main",
            dataset=_dataset_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad2"],
            config={"lr": 2e-4},
            expected_head_checkpoint_id=m1["checkpoint_id"],
        )

        # Place three extra blobs directly in the managed blob store:
        # 1) orphan (unreferenced) -> must be deleted
        # 2) serving_model pinned -> must be protected
        # 3) active run pinned -> must be protected until unpinned
        orphan_data = b"ORPHAN-GARBAGE-BYTES"
        serving_data = b"SERVING-MODEL-DELTA"
        run_data = b"ACTIVE-RUN-SCRATCH"
        digests = {}
        for key, payload in (("orphan", orphan_data), ("serving", serving_data), ("run", run_data)):
            digest = _sha256_bytes(payload)
            bpath = store.blob_root / "sha256" / digest[:2] / digest
            bpath.parent.mkdir(parents=True, exist_ok=True)
            bpath.write_bytes(payload)
            digests[key] = (digest, bpath)

        store.pin_blob(pid, digests["serving"][0], owner_kind="serving_model", owner_id="srv-prod")
        run_pin = store.pin_blob(pid, digests["run"][0], owner_kind="run", owner_id="run-live-9")

        dry = store.gc_unreferenced_blobs(dry_run=True)
        assert dry["removed_digests"] == [digests["orphan"][0]]
        assert digests["orphan"][1].exists()

        res = store.gc_unreferenced_blobs(dry_run=False)
        assert res["removed_digests"] == [digests["orphan"][0]]
        assert res["removed_bytes"] == len(orphan_data)
        assert not digests["orphan"][1].exists()
        assert digests["serving"][1].exists()
        assert digests["run"][1].exists()

        # Historical M1 and head M2 adapters remain intact.
        assert store.verify_checkpoint_integrity(pid, m1["checkpoint_id"])["ok"] is True
        assert store.verify_checkpoint_integrity(pid, m2["checkpoint_id"])["ok"] is True

        # After unpinning the finished run, its blob becomes eligible for GC.
        assert store.unpin_blob(run_pin) is True
        res2 = store.gc_unreferenced_blobs(dry_run=False)
        assert res2["removed_digests"] == [digests["run"][0]]
        assert not digests["run"][1].exists()
        assert digests["serving"][1].exists()


def test_base_model_is_never_duplicated_and_legacy_9_tables_preserved(tmp_path: Path) -> None:
    files = _write_fixture_files(tmp_path / "files")
    base_stat_before = files["base"].stat()
    base_size = base_stat_before.st_size
    assert base_size > 10_000

    sdk = DataForgeSDK(tmp_path)
    with sdk.create_model_git(tmp_path / "model_git.sqlite") as store:
        # Backward compatibility: a fresh store still reports the exact 9 legacy entity tables.
        assert tuple(sorted(ENTITY_TABLES)) == tuple(store.list_tables())
        assert len(store.list_tables()) == 9

        pid = "proj-base-06"
        res = save_verified_checkpoint(
            store,
            project_id=pid,
            branch_name="main",
            dataset=_dataset_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            config={"lr": 1e-4},
            auto_create_branch=True,
        )
        assert res["incremental_bytes_written"] == 0
        assert res["integrity"]["ok"] is True
        assert res["integrity"]["conditional_recovery"] is True

        ckpt = store.get_checkpoint(pid, res["checkpoint_id"])
        assert ckpt["base_model"]["copied"] is False
        assert ckpt["base_model"]["storage"] == "external_ref"
        assert ckpt["base_model"]["size_bytes"] == base_size

        # Fork via studio_bridge copies zero bytes and keeps exact same base inode.
        forked = fork_checkpoint_branch(
            store,
            project_id=pid,
            branch_name="alt",
            from_checkpoint_id=res["checkpoint_id"],
        )
        assert forked["incremental_bytes_written"] == 0

        base_stat_after = files["base"].stat()
        assert base_stat_after.st_ino == base_stat_before.st_ino
        assert not (store.blob_root / "sha256").exists()

        # Verify external file tampering is detected by integrity check (no silent fallback).
        files["base"].write_bytes(b"CORRUPTED-BASE")
        check = store.verify_checkpoint_integrity(pid, res["checkpoint_id"])
        assert check["ok"] is False
        assert any(item["component"] == "base_model" for item in check["mismatched"])

        # Snapshot mode copies dataset into immutable managed blob storage.
        files["base"].write_bytes(b"BASE-MODEL-WEIGHTS-" * 1024)
        snap = store.save_checkpoint(
            pid,
            "alt",
            dataset=_dataset_spec(files["dataset"], version="v1-snap"),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            external_dataset_mode="snapshot",
            config={"lr": 1e-4},
        )
        assert snap["incremental_bytes_written"] == files["dataset"].stat().st_size
        snap_ckpt = store.get_checkpoint(pid, snap["checkpoint_id"])
        assert snap_ckpt["dataset"]["conditional_recovery"] is False
        assert snap_ckpt["dataset"]["storage"] == "managed_blob"
