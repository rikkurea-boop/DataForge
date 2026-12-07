"""Focused regression tests for Verified Audit Batch 1 fixes."""

from __future__ import annotations

from pathlib import Path

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.plugins.models import PluginError
from dataforge_workbench.plugins.protocol import validate_secret_handles
from dataforge_workbench.security.secrets import secure_wipe_file
from dataforge_workbench.state import (
    RegistrationBinding,
    ReviewRegistrationConflict,
    ReviewRepository,
    SQLiteStateRepository,
)
from dataforge_workbench.studio import service as studio_service_mod
from dataforge_workbench.studio.models import ColabConfig, SshHostConfig
from dataforge_workbench.studio.service import StudioService


def test_transaction_rolls_back_on_keyboard_interrupt(tmp_path: Path) -> None:
    """DF-P1-001: BaseException (e.g. KeyboardInterrupt) triggers transaction rollback."""
    with SQLiteStateRepository(tmp_path / "state.sqlite") as state:
        with pytest.raises(KeyboardInterrupt):
            with state.transaction() as conn:
                conn.execute(
                    "INSERT INTO runs(run_id, pipeline_name, state, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    ("run-abort", "demo", "RUNNING", "2026-12-05T00:00:00Z", "2026-12-05T00:00:00Z"),
                )
                raise KeyboardInterrupt("ctrl-c")
        row = state._connection.execute(
            "SELECT * FROM runs WHERE run_id = ?", ("run-abort",)
        ).fetchone()
        assert row is None


def test_accept_decision_rejects_cross_review_retry(tmp_path: Path) -> None:
    """DF-P1-007: accept_decision() rejects retrying an existing decision under another review_id."""
    h1 = "sha256:" + "a" * 64
    h2 = "sha256:" + "b" * 64
    h3 = "sha256:" + "c" * 64
    h4 = "sha256:" + "d" * 64
    h5 = "sha256:" + "e" * 64
    with SQLiteStateRepository(tmp_path / "state.sqlite") as state:
        for aid, chash in (("cand-1", h1), ("qa-1", h2), ("sel-1", h3), ("ev-1", h4), ("pkg-1", h5)):
            state.register_artifact(Artifact(aid, chash, 12, "application/x-ndjson"))
        repo = ReviewRepository(state)
        repo.register_items(
            [
                RegistrationBinding(
                    review_id="rev-1",
                    selection_id="sel-item-1",
                    candidate_id="cand-item-1",
                    candidate_artifact_id="cand-1",
                    candidate_artifact_hash=h1,
                    qa_result_id="qa-item-1",
                    qa_artifact_id="qa-1",
                    qa_artifact_hash=h2,
                    selection_artifact_id="sel-1",
                    selection_artifact_hash=h3,
                    qa_status="REJECT",
                ),
                RegistrationBinding(
                    review_id="rev-2",
                    selection_id="sel-item-2",
                    candidate_id="cand-item-2",
                    candidate_artifact_id="cand-1",
                    candidate_artifact_hash=h1,
                    qa_result_id="qa-item-2",
                    qa_artifact_id="qa-1",
                    qa_artifact_hash=h2,
                    selection_artifact_id="sel-1",
                    selection_artifact_hash=h3,
                    qa_status="REJECT",
                ),
            ]
        )
        kwargs = {
            "decision_id": "dec-1",
            "candidate_id": "cand-item-1",
            "qa_result_id": "qa-item-1",
            "expected_item_version": 1,
            "action": "ACCEPT",
            "semantic_hash": h4,
            "edit_value_hash": None,
            "reason_codes": ("NO_CHANGE",),
            "decision_evidence": ArtifactRef("ev-1", h4),
            "decision_ordinal": 0,
            "review_package_id": "pkg-1",
            "review_package": ArtifactRef("pkg-1", h5),
            "actor_ref": "operator",
        }
        repo.accept_decision(review_id="rev-1", **kwargs)
        # Same review_id + semantic_hash succeeds idempotently
        retried = repo.accept_decision(review_id="rev-1", **kwargs)
        assert retried.review_id == "rev-1"
        # Same decision_id + semantic_hash against a different review_id must fail DF440
        with pytest.raises(ReviewRegistrationConflict) as exc_info:
            repo.accept_decision(review_id="rev-2", **kwargs)
        assert exc_info.value.diagnostic_code == "DF440"


def test_validate_secret_handles_enforces_closed_schema() -> None:
    """P4-SEC-05: validate_secret_handles() allows only documented keys and bounded strings."""
    assert validate_secret_handles(["h1", {"handle_id": "h2", "scope": "hub"}]) == [
        {"handle_id": "h1"},
        {"handle_id": "h2", "scope": "hub"},
    ]
    for bad in (
        [{"handle_id": "h1", "extra": "unexpected"}],
        [{"handle_id": "h1", "scope": {"nested": 1}}],
        [{"handle_id": "h1", "provider": ""}],
        ["x" * 257],
    ):
        with pytest.raises(PluginError) as exc_info:
            validate_secret_handles(bad)
        assert exc_info.value.code == "DF907"


def test_secure_wipe_file_refuses_hard_link(tmp_path: Path) -> None:
    """P4-SEC-09: secure_wipe_file() refuses multi-link files so sibling links stay intact."""
    secret_a = tmp_path / "secret_a.bin"
    secret_b = tmp_path / "secret_b.bin"
    secret_a.write_bytes(b"top-secret-material")
    secret_b.hardlink_to(secret_a)

    with pytest.raises(OSError, match="hard-linked"):
        secure_wipe_file(secret_a)

    assert secret_a.exists()
    assert secret_b.read_bytes() == b"top-secret-material"


def test_colab_login_preserves_ssh_host_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P7-M07: colab_login() preserves existing ssh_host configuration."""
    ws = tmp_path / "ws-ssh-preserve"
    ws.mkdir()
    init_workspace(ws)
    svc = StudioService(ws)
    saved_ssh = SshHostConfig(
        host_id="gpu-box",
        hostname="gpu.example.net",
        port=2222,
        username="ubuntu",
    )
    svc._save_config(ColabConfig(default_spec="gpu_l4", ssh_host=saved_ssh, execution_mode="ssh_remote"))

    monkeypatch.setattr(studio_service_mod, "run_loopback_oauth_login", lambda **_kwargs: None)
    status = svc.colab_login(client_id="cid-keep-ssh", open_browser=False)

    assert status["execution_mode"] == "colab_api"
    assert status["client_id"] == "cid-keep-ssh"
    reloaded = svc.get_config()
    assert reloaded.ssh_host == saved_ssh
