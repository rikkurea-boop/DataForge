"""Tests for DF-149: Bind Fork checkpoints to training resume contract and branch isolation."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from dataforge_workbench.labs import ModelGitStore
from dataforge_workbench.labs.studio_bridge import (
    finalize_fork_training_dispatch,
    prepare_fork_training_dispatch,
    scope_fork_agent_context,
)
from dataforge_workbench.studio.checkpoint_manifest import (
    build_checkpoint_manifest,
    write_checkpoint_manifest,
)
from dataforge_workbench.studio.fork_resume import (
    AccessGrant,
    ForkResumeError,
    build_scoped_branch_context,
    finalize_fork_training,
    open_fork_dispatch,
    prepare_fork_training,
)
from dataforge_workbench.studio.resume_contract import ResumeExpectation


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_fixtures(root: Path) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    base = root / "base_model.safetensors"
    base.write_bytes(b"BASE-MODEL-2B-SIM" * 256)
    dataset = root / "train_vi.jsonl"
    dataset.write_bytes(b'{"prompt":"hello","completion":"xin chao"}\n')
    ad1 = root / "adapter_step400.safetensors"
    ad1.write_bytes(b"ADAPTER-STEP-400")
    ad2 = root / "adapter_step800.safetensors"
    ad2.write_bytes(b"ADAPTER-STEP-800")
    ad3 = root / "adapter_side.safetensors"
    ad3.write_bytes(b"ADAPTER-SIDE-RESULT")
    opt400 = root / "resumable_step400.json"
    opt400.write_text(
        json.dumps(
            {
                "step": 400,
                "optimizer_state": {"momentum": 0.9, "lr": 2e-4},
                "scheduler_state": {"last_epoch": 400},
                "data_progress": {"epoch": 1, "cursor": 800},
            }
        ),
        encoding="utf-8",
    )
    opt800 = root / "resumable_step800.json"
    opt800.write_text(
        json.dumps(
            {
                "step": 800,
                "optimizer_state": {"momentum": 0.9, "lr": 1e-4},
                "scheduler_state": {"last_epoch": 800},
                "data_progress": {"epoch": 2, "cursor": 1600},
            }
        ),
        encoding="utf-8",
    )
    return {
        "base": base,
        "dataset": dataset,
        "ad1": ad1,
        "ad2": ad2,
        "ad3": ad3,
        "opt400": opt400,
        "opt800": opt800,
    }


def _grant(
    project_id: str,
    *,
    scopes: frozenset[str] = frozenset({"read", "train"}),
    expires_at: datetime | None = None,
    allowed_branches: frozenset[str] | None = None,
    principal_id: str = "user-alice",
) -> AccessGrant:
    if expires_at is None:
        expires_at = datetime.now(UTC) + timedelta(hours=1)
    return AccessGrant(
        principal_id=principal_id,
        project_id=project_id,
        scopes=scopes,
        expires_at=expires_at,
        allowed_branches=allowed_branches,
    )


def _ds_spec(path: Path, version: str = "v1") -> dict[str, object]:
    return {"name": "vi-translate", "version": version, "split": "train", "path": str(path), "row_count": 100}


def _write_local_manifest_dir(
    ckpt_dir: Path,
    *,
    step: int,
    base_model: str,
    dataset_sha256: str,
    recipe_id: str = "text_sft",
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "adapter_model.safetensors").write_bytes(b"LOCAL-ADAPTER-BYTES")
    (ckpt_dir / "trainer_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")
    manifest = build_checkpoint_manifest(
        ckpt_dir,
        step=step,
        recipe_id=recipe_id,
        dataset_digest=f"sha256:{dataset_sha256}",
        base_model=base_model,
    )
    write_checkpoint_manifest(ckpt_dir, manifest)
    return ckpt_dir


def test_resume_run_reopen_roundtrip_with_manifest_verification(tmp_path: Path) -> None:
    files = _make_fixtures(tmp_path / "files")
    db_path = tmp_path / "model_git.sqlite"
    pid = "proj-resume-01"
    base_sha = _sha256_file(files["base"])
    ds_sha = _sha256_file(files["dataset"])
    parent_out = tmp_path / "runs" / "run-1"
    parent_out.mkdir(parents=True)
    local_ckpt = _write_local_manifest_dir(
        parent_out / "checkpoint-400",
        step=400,
        base_model="qwen3-2b",
        dataset_sha256=ds_sha,
    )

    with ModelGitStore(db_path) as store:
        m1 = store.save_checkpoint(
            pid,
            "main",
            name="M1-step400",
            dataset=_ds_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad1"],
            resumable_state_path=files["opt400"],
            run_id="run-1",
            environment={"output_dir": str(parent_out), "device": "cpu_sim"},
            auto_create_branch=True,
        )

    # Simulate stop & reopen SQLite store before resuming to step 800.
    with ModelGitStore(db_path) as store:
        grant = _grant(pid)
        target = prepare_fork_training(
            store,
            project_id=pid,
            branch_name="main",
            source_checkpoint_id=m1["checkpoint_id"],
            mode="resume_run",
            operation_id="op-resume-001",
            output_dir=parent_out,
            access_grant=grant,
            expected_base_model="qwen3-2b",
            expected_base_model_sha256=base_sha,
            expected_dataset_sha256=f"sha256:{ds_sha}",
            checkpoint_dir=local_ckpt,
            resume_expectation=ResumeExpectation(
                recipe_id="text_sft",
                base_model="qwen3-2b",
                dataset_digest=f"sha256:{ds_sha}",
                require_manifest=True,
            ),
            require_optimizer_state=True,
            require_scheduler_state=True,
            require_data_progress=True,
            expected_step=400,
            required_free_bytes=1024,
            disk_free_bytes=10 * 1024,
        )
        assert target.mode == "resume_run"
        assert target.run_id == "run-1"
        assert target.expected_start_step == 400
        assert target.source_checkpoint_id == m1["checkpoint_id"]
        assert target.resume_decision is not None
        assert target.resume_decision.mode == "resume"

        res = finalize_fork_training(
            store,
            target,
            access_grant=grant,
            dataset=_ds_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad2"],
            resumable_state_path=files["opt800"],
            name="M2-step800",
            disk_free_bytes=10 * 1024,
        )
        assert res["status"] == "committed"
        assert res["quarantined"] is False
        assert res["landed_branch_name"] == "main"
        assert store.get_checkpoint(pid, res["checkpoint"]["checkpoint_id"])["run_id"] == "run-1"

        # Tampering local checkpoint_manifest.json file must fail closed.
        (local_ckpt / "adapter_model.safetensors").write_bytes(b"TAMPERED")
        with pytest.raises(ForkResumeError) as exc_info:
            prepare_fork_training(
                store,
                project_id=pid,
                branch_name="main",
                source_checkpoint_id=m1["checkpoint_id"],
                mode="resume_run",
                operation_id="op-resume-tampered",
                output_dir=parent_out,
                access_grant=grant,
                checkpoint_dir=local_ckpt,
                disk_free_bytes=10 * 1024,
            )
        assert exc_info.value.reason == "manifest_verification_failed"
        assert exc_info.value.suggested_mode == "new_run_from_weights"


def test_new_run_from_weights_isolates_run_id_and_output_dir(tmp_path: Path) -> None:
    files = _make_fixtures(tmp_path / "files")
    db_path = tmp_path / "model_git.sqlite"
    pid = "proj-newrun-01"
    parent_out = tmp_path / "runs" / "parent-run"
    parent_out.mkdir(parents=True)
    child_out = tmp_path / "runs" / "fork-contract"
    grant = _grant(pid)

    with ModelGitStore(db_path) as store:
        # Checkpoint saved WITHOUT optimizer state (weights only).
        m1 = store.save_checkpoint(
            pid,
            "main",
            name="M1-weights-only",
            dataset=_ds_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad1"],
            run_id="run-parent",
            environment={"output_dir": str(parent_out)},
            auto_create_branch=True,
        )
        store.fork_branch(pid, "contract", m1["checkpoint_id"])

        # Reusing parent run_id must be rejected.
        with pytest.raises(ForkResumeError) as exc_reuse:
            prepare_fork_training(
                store,
                project_id=pid,
                branch_name="contract",
                source_checkpoint_id=m1["checkpoint_id"],
                mode="new_run_from_weights",
                operation_id="op-reuse-runid",
                run_id="run-parent",
                output_dir=child_out,
                parent_output_dir=parent_out,
                access_grant=grant,
                disk_free_bytes=10 * 1024,
            )
        assert exc_reuse.value.reason == "run_id_reused"

        # Overlapping output_dir (exact, nested, or blob_root) must be rejected.
        for bad_dir in (parent_out, parent_out / "sub", store.blob_root / "out"):
            with pytest.raises(ForkResumeError) as exc_col:
                prepare_fork_training(
                    store,
                    project_id=pid,
                    branch_name="contract",
                    source_checkpoint_id=m1["checkpoint_id"],
                    mode="new_run_from_weights",
                    operation_id="op-dir-collision",
                    output_dir=bad_dir,
                    parent_output_dir=parent_out,
                    access_grant=grant,
                    disk_free_bytes=10 * 1024,
                )
            assert exc_col.value.reason == "output_dir_collision"

        # Valid new_run_from_weights generates fresh run_id and succeeds without optimizer state.
        target = prepare_fork_training(
            store,
            project_id=pid,
            branch_name="contract",
            source_checkpoint_id=m1["checkpoint_id"],
            mode="new_run_from_weights",
            operation_id="op-newrun-ok",
            output_dir=child_out,
            parent_output_dir=parent_out,
            access_grant=grant,
            disk_free_bytes=10 * 1024,
        )
        assert target.mode == "new_run_from_weights"
        assert target.run_id != "run-parent"
        assert target.parent_run_id == "run-parent"
        assert target.output_dir != str(parent_out.resolve())


def test_fail_closed_guards_missing_opt_mismatch_corrupt_disk_and_perms(tmp_path: Path) -> None:
    files = _make_fixtures(tmp_path / "files")
    db_path = tmp_path / "model_git.sqlite"
    pid = "proj-guards-01"
    out_dir = tmp_path / "runs" / "guards"
    grant = _grant(pid)
    base_sha = _sha256_file(files["base"])
    ds_sha = _sha256_file(files["dataset"])

    partial_opt = tmp_path / "files" / "partial_state.json"
    partial_opt.write_text(json.dumps({"step": 200, "scheduler_state": {"last_epoch": 200}}), encoding="utf-8")

    with ModelGitStore(db_path) as store:
        m_no_opt = store.save_checkpoint(
            pid,
            "no-opt",
            dataset=_ds_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad1"],
            run_id="run-no-opt",
            auto_create_branch=True,
        )
        m_partial = store.save_checkpoint(
            pid,
            "partial-opt",
            dataset=_ds_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad1"],
            resumable_state_path=partial_opt,
            run_id="run-partial",
            auto_create_branch=True,
        )
        m_full = store.save_checkpoint(
            pid,
            "full",
            dataset=_ds_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad1"],
            resumable_state_path=files["opt400"],
            run_id="run-full",
            auto_create_branch=True,
        )

        # Missing checkpoint (never auto-restart).
        with pytest.raises(ForkResumeError) as exc:
            prepare_fork_training(
                store,
                project_id=pid,
                branch_name="full",
                source_checkpoint_id="ckpt_does_not_exist",
                mode="resume_run",
                operation_id="op-miss-ckpt",
                output_dir=out_dir,
                access_grant=grant,
                disk_free_bytes=10 * 1024,
            )
        assert exc.value.reason == "missing_checkpoint"

        # Missing optimizer state -> refuse resume_run and suggest new_run_from_weights.
        for br_name, ckpt_id in (("no-opt", m_no_opt["checkpoint_id"]), ("partial-opt", m_partial["checkpoint_id"])):
            with pytest.raises(ForkResumeError) as exc:
                prepare_fork_training(
                    store,
                    project_id=pid,
                    branch_name=br_name,
                    source_checkpoint_id=ckpt_id,
                    mode="resume_run",
                    operation_id=f"op-no-opt-{br_name}",
                    output_dir=out_dir,
                    access_grant=grant,
                    disk_free_bytes=10 * 1024,
                )
            assert exc.value.reason == "missing_optimizer_state"
            assert exc.value.suggested_mode == "new_run_from_weights"

        # Base model mismatch (id and sha256).
        with pytest.raises(ForkResumeError) as exc:
            prepare_fork_training(
                store,
                project_id=pid,
                branch_name="full",
                source_checkpoint_id=m_full["checkpoint_id"],
                mode="resume_run",
                operation_id="op-bad-model",
                output_dir=out_dir,
                access_grant=grant,
                expected_base_model="llama-3-8b",
                disk_free_bytes=10 * 1024,
            )
        assert exc.value.reason == "base_model_mismatch"

        with pytest.raises(ForkResumeError) as exc:
            prepare_fork_training(
                store,
                project_id=pid,
                branch_name="full",
                source_checkpoint_id=m_full["checkpoint_id"],
                mode="resume_run",
                operation_id="op-bad-model-sha",
                output_dir=out_dir,
                access_grant=grant,
                expected_base_model_sha256="0" * 64,
                disk_free_bytes=10 * 1024,
            )
        assert exc.value.reason == "base_model_mismatch"

        # Dataset digest mismatch.
        with pytest.raises(ForkResumeError) as exc:
            prepare_fork_training(
                store,
                project_id=pid,
                branch_name="full",
                source_checkpoint_id=m_full["checkpoint_id"],
                mode="resume_run",
                operation_id="op-bad-ds",
                output_dir=out_dir,
                access_grant=grant,
                expected_base_model_sha256=base_sha,
                expected_dataset_sha256="f" * 64,
                disk_free_bytes=10 * 1024,
            )
        assert exc.value.reason == "dataset_digest_mismatch"

        # Step mismatch.
        with pytest.raises(ForkResumeError) as exc:
            prepare_fork_training(
                store,
                project_id=pid,
                branch_name="full",
                source_checkpoint_id=m_full["checkpoint_id"],
                mode="resume_run",
                operation_id="op-bad-step",
                output_dir=out_dir,
                access_grant=grant,
                expected_step=999,
                disk_free_bytes=10 * 1024,
            )
        assert exc.value.reason == "step_mismatch"

        # Insufficient disk space.
        with pytest.raises(ForkResumeError) as exc:
            prepare_fork_training(
                store,
                project_id=pid,
                branch_name="full",
                source_checkpoint_id=m_full["checkpoint_id"],
                mode="resume_run",
                operation_id="op-no-disk",
                output_dir=out_dir,
                access_grant=grant,
                required_free_bytes=50_000,
                disk_free_bytes=1024,
            )
        assert exc.value.reason == "insufficient_disk_space"

        # Missing / expired / wrong-project / wrong-branch permission.
        with pytest.raises(ForkResumeError) as exc:
            prepare_fork_training(
                store,
                project_id=pid,
                branch_name="full",
                source_checkpoint_id=m_full["checkpoint_id"],
                mode="resume_run",
                operation_id="op-no-perm",
                output_dir=out_dir,
                access_grant=None,
                disk_free_bytes=10 * 1024,
            )
        assert exc.value.reason == "permission_denied"

        expired_grant = _grant(pid, expires_at=datetime.now(UTC) - timedelta(seconds=5))
        with pytest.raises(ForkResumeError) as exc:
            prepare_fork_training(
                store,
                project_id=pid,
                branch_name="full",
                source_checkpoint_id=m_full["checkpoint_id"],
                mode="resume_run",
                operation_id="op-expired-perm",
                output_dir=out_dir,
                access_grant=expired_grant,
                disk_free_bytes=10 * 1024,
            )
        assert exc.value.reason == "permission_expired"

        other_proj_grant = _grant("proj-other")
        with pytest.raises(ForkResumeError) as exc:
            prepare_fork_training(
                store,
                project_id=pid,
                branch_name="full",
                source_checkpoint_id=m_full["checkpoint_id"],
                mode="resume_run",
                operation_id="op-wrong-proj",
                output_dir=out_dir,
                access_grant=other_proj_grant,
                disk_free_bytes=10 * 1024,
            )
        assert exc.value.reason == "project_scope_violation"

        # Tampered artifact blob digest.
        ckpt_rec = store.get_checkpoint(pid, m_full["checkpoint_id"])
        ad_digest = ckpt_rec["adapter_ref"]["blob_digest"]
        _, ad_blob = store._blob_path(ad_digest)
        ad_blob.chmod(0o644)
        ad_blob.write_bytes(b"CORRUPTED-ADAPTER-DATA")
        with pytest.raises(ForkResumeError) as exc:
            prepare_fork_training(
                store,
                project_id=pid,
                branch_name="full",
                source_checkpoint_id=m_full["checkpoint_id"],
                mode="resume_run",
                operation_id="op-corrupt-blob",
                output_dir=out_dir,
                access_grant=grant,
                expected_dataset_sha256=ds_sha,
                disk_free_bytes=10 * 1024,
            )
        assert exc.value.reason == "artifact_integrity_failed"


        # Missing resumable_state_ref managed blob -> refuse resume_run and suggest new_run_from_weights.
        ad_blob.write_bytes(files["ad1"].read_bytes())
        rs_digest = ckpt_rec["resumable_state_ref"]["blob_digest"]
        _, rs_blob = store._blob_path(rs_digest)
        rs_blob.chmod(0o644)
        rs_blob.unlink()
        with pytest.raises(ForkResumeError) as exc:
            prepare_fork_training(
                store,
                project_id=pid,
                branch_name="full",
                source_checkpoint_id=m_full["checkpoint_id"],
                mode="resume_run",
                operation_id="op-missing-opt-blob",
                output_dir=out_dir,
                access_grant=grant,
                disk_free_bytes=10 * 1024,
            )
        assert exc.value.reason == "missing_optimizer_state"
        assert exc.value.suggested_mode == "new_run_from_weights"


def test_branch_lock_rejects_concurrent_duplicate_write(tmp_path: Path) -> None:
    files = _make_fixtures(tmp_path / "files")
    db_path = tmp_path / "model_git.sqlite"
    pid = "proj-lock-01"
    grant = _grant(pid)

    with ModelGitStore(db_path) as store:
        m1 = store.save_checkpoint(
            pid,
            "main",
            dataset=_ds_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad1"],
            resumable_state_path=files["opt400"],
            run_id="run-lock",
            auto_create_branch=True,
        )
        store.fork_branch(pid, "sibling", m1["checkpoint_id"])

        with open_fork_dispatch(
            store,
            project_id=pid,
            branch_name="main",
            source_checkpoint_id=m1["checkpoint_id"],
            mode="resume_run",
            operation_id="op-lock-1",
            output_dir=tmp_path / "out-main",
            access_grant=grant,
            disk_free_bytes=10 * 1024,
        ) as session:
            # Second concurrent attempt on the same branch MUST fail closed.
            with pytest.raises(ForkResumeError) as exc:
                prepare_fork_training(
                    store,
                    project_id=pid,
                    branch_name="main",
                    source_checkpoint_id=m1["checkpoint_id"],
                    mode="resume_run",
                    operation_id="op-lock-2",
                    output_dir=tmp_path / "out-main-2",
                    access_grant=grant,
                    disk_free_bytes=10 * 1024,
                )
            assert exc.value.reason == "branch_busy"

            # Different branch in the same project is NOT blocked.
            sibling_target = prepare_fork_training(
                store,
                project_id=pid,
                branch_name="sibling",
                source_checkpoint_id=m1["checkpoint_id"],
                mode="new_run_from_weights",
                operation_id="op-sibling",
                output_dir=tmp_path / "out-sibling",
                access_grant=grant,
                disk_free_bytes=10 * 1024,
            )
            assert sibling_target.branch_name == "sibling"

            # Session finalizes cleanly while holding its own lock.
            res = session.finalize(
                access_grant=grant,
                dataset=_ds_spec(files["dataset"]),
                base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
                adapter_path=files["ad2"],
                disk_free_bytes=10 * 1024,
            )
            assert res["status"] == "committed"


def test_branch_switch_and_head_drift_quarantine(tmp_path: Path) -> None:
    files = _make_fixtures(tmp_path / "files")
    db_path = tmp_path / "model_git.sqlite"
    pid = "proj-drift-01"
    grant = _grant(pid)

    with ModelGitStore(db_path) as store:
        m2 = store.save_checkpoint(
            pid,
            "main",
            name="M2",
            dataset=_ds_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad1"],
            resumable_state_path=files["opt400"],
            run_id="run-m2",
            auto_create_branch=True,
        )
        store.fork_branch(pid, "other-ui-branch", m2["checkpoint_id"])

        # Case 1: User switches active UI branch mid-run; result STILL lands on bound branch 'main'.
        target_switch = prepare_fork_training_dispatch(
            store,
            project_id=pid,
            branch_name="main",
            source_checkpoint_id=m2["checkpoint_id"],
            mode="new_run_from_weights",
            operation_id="op-switch-01",
            output_dir=tmp_path / "out-switch",
            access_grant=grant,
            disk_free_bytes=10 * 1024,
        )
        res_switch = finalize_fork_training_dispatch(
            store,
            target_switch,
            active_branch_name="other-ui-branch",
            access_grant=grant,
            dataset=_ds_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad2"],
            disk_free_bytes=10 * 1024,
        )
        assert res_switch["status"] == "committed"
        assert res_switch["branch_switched"] is True
        assert res_switch["landed_branch_name"] == "main"
        assert store.get_branch(pid, "other-ui-branch")["head_checkpoint_id"] == m2["checkpoint_id"]

        # Case 2: Bound branch head drifts while run is executing -> quarantine side-result, never move head!
        head_before = store.get_branch(pid, "main")["head_checkpoint_id"]
        target_drift = prepare_fork_training(
            store,
            project_id=pid,
            branch_name="main",
            source_checkpoint_id=head_before,
            mode="new_run_from_weights",
            operation_id="op-drift-01",
            output_dir=tmp_path / "out-drift",
            access_grant=grant,
            disk_free_bytes=10 * 1024,
        )
        # Concurrent advancement moves 'main' forward to M3.
        m3 = store.save_checkpoint(
            pid,
            "main",
            name="M3-concurrent",
            dataset=_ds_spec(files["dataset"], version="v2"),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad3"],
            run_id="run-m3",
            expected_head_checkpoint_id=head_before,
        )
        # Mid-run expired permission must also be rejected at finalize.
        with pytest.raises(ForkResumeError) as exc_exp:
            finalize_fork_training(
                store,
                target_drift,
                access_grant=_grant(pid, expires_at=datetime.now(UTC) - timedelta(seconds=1)),
                dataset=_ds_spec(files["dataset"]),
                base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
                adapter_path=files["ad2"],
                disk_free_bytes=10 * 1024,
            )
        assert exc_exp.value.reason == "permission_expired"

        # Now finalize with valid grant -> quarantined side branch; 'main' stays at M3!
        res_q = finalize_fork_training(
            store,
            target_drift,
            active_branch_name="other-ui-branch",
            access_grant=grant,
            dataset=_ds_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad2"],
            disk_free_bytes=10 * 1024,
        )
        assert res_q["status"] == "quarantined"
        assert res_q["quarantined"] is True
        assert res_q["quarantine_reason"] == "branch_head_drifted"
        assert res_q["actual_head_checkpoint_id"] == m3["checkpoint_id"]
        assert store.get_branch(pid, "main")["head_checkpoint_id"] == m3["checkpoint_id"]
        assert res_q["landed_branch_name"] != "main"

        # Idempotent retry returns the exact same quarantine checkpoint without creating duplicates.
        res_q_retry = finalize_fork_training(
            store,
            target_drift,
            active_branch_name="other-ui-branch",
            access_grant=grant,
            dataset=_ds_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad2"],
            disk_free_bytes=10 * 1024,
        )
        assert res_q_retry["status"] == "quarantined"
        assert res_q_retry["checkpoint"]["checkpoint_id"] == res_q["checkpoint"]["checkpoint_id"]
        assert res_q_retry["checkpoint"]["idempotent_replay"] is True


def test_agent_context_scoping_isolates_branch_and_project(tmp_path: Path) -> None:
    files = _make_fixtures(tmp_path / "files")
    db_path = tmp_path / "model_git.sqlite"

    with ModelGitStore(db_path) as store:
        m2 = store.save_checkpoint(
            "proj-a",
            "main",
            name="M2",
            dataset=_ds_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad1"],
            auto_create_branch=True,
        )
        m3 = store.save_checkpoint(
            "proj-a",
            "main",
            name="M3-main-only",
            dataset=_ds_spec(files["dataset"], version="v2"),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad2"],
            expected_head_checkpoint_id=m2["checkpoint_id"],
        )
        store.fork_branch("proj-a", "contract", m2["checkpoint_id"])
        m4 = store.save_checkpoint(
            "proj-a",
            "contract",
            name="M4-contract",
            dataset=_ds_spec(files["dataset"], version="v3"),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad3"],
            expected_head_checkpoint_id=m2["checkpoint_id"],
        )
        # Another project with same branch name 'contract'.
        mb = store.save_checkpoint(
            "proj-b",
            "contract",
            name="PROJECT-B-SECRET",
            dataset=_ds_spec(files["dataset"]),
            base_model={"model_id": "qwen3-2b", "path": str(files["base"])},
            adapter_path=files["ad1"],
            auto_create_branch=True,
        )

        grant_a = _grant("proj-a", scopes=frozenset({"read"}), allowed_branches=frozenset({"contract"}))
        ctx = scope_fork_agent_context(
            store,
            project_id="proj-a",
            branch_name="contract",
            access_grant=grant_a,
        )
        ids = {c["checkpoint_id"] for c in ctx["checkpoints"]}
        assert ids == {m4["checkpoint_id"], m2["checkpoint_id"]}
        assert m3["checkpoint_id"] not in ids
        assert mb["checkpoint_id"] not in ids
        assert all(c["project_id"] == "proj-a" for c in ctx["checkpoints"])

        # Accessing sibling branch 'main' denied by allowed_branches.
        with pytest.raises(ForkResumeError) as exc_br:
            build_scoped_branch_context(
                store,
                project_id="proj-a",
                branch_name="main",
                access_grant=grant_a,
            )
        assert exc_br.value.reason == "permission_denied"

        # Accessing proj-b with proj-a grant denied.
        with pytest.raises(ForkResumeError) as exc_proj:
            build_scoped_branch_context(
                store,
                project_id="proj-b",
                branch_name="contract",
                access_grant=grant_a,
            )
        assert exc_proj.value.reason == "project_scope_violation"
