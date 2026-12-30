"""Bind local Studio text SFT checkpoints to immutable project branches."""

import hashlib
import json
import re
from pathlib import Path
from uuid import uuid4

from ..labs.model_git import ModelGitStore
from ..security.paths import open_artifact_file, reject_link_ancestors
from .checkpoint_manifest import verify_checkpoint_manifest
from .fork_history_ops import get_fencing_token, resolve_model_git_db_path
from .fork_resume import AccessGrant, ForkResumeError, open_fork_dispatch


def _require(ok, message):
    if not ok:
        raise ForkResumeError("invalid_resume", message)


def _snapshot(service, run_id):
    """Reopen Studio's own artifacts. Never accept an arbitrary trainer directory."""
    run = service._read_run_record(run_id)
    cfg = run.config_summary
    _require(
        run.kind == "finetune"
        and run.execution_mode == "local"
        and cfg.get("training_objective") == "sft"
        and not cfg.get("vaccine_vector_id"),
        "Only local text SFT checkpoints without vaccine vectors can resume.",
    )
    _require(
        run.status in {"completed", "failed", "cancelled", "paused"},
        "Stop training before capture.",
    )
    revision = cfg.get("model_revision", "")
    _require(
        re.fullmatch("[a-fA-F0-9]{40}", revision),
        "Pin the base model to a commit before training.",
    )
    checkpoint = Path(run.artifacts.get("latest_checkpoint", ""))
    dataset = Path(run.artifacts.get("sft_jsonl_path", ""))
    for path, root in (
        (checkpoint, service.studio_dir / "local_work" / run_id),
        (dataset, service.studio_dir / "exports"),
    ):
        _require(
            path.is_absolute() and ".." not in path.parts and path.is_relative_to(root),
            "Missing or out-of-project local artifact.",
        )
        reject_link_ancestors(path)
    with open_artifact_file(dataset) as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    _require(cfg.get("dataset_digest") == f"sha256:{digest}", "Saved dataset changed.")
    manifest = verify_checkpoint_manifest(
        checkpoint,
        expected_dataset_digest=f"sha256:{digest}",
        expected_base_model=run.base_model,
        expected_model_revision=revision,
        expected_effective_settings_digest=cfg.get("effective_settings_digest"),
    )
    _require(
        run.artifacts.get("latest_checkpoint_id") == manifest.checkpoint_id,
        "Manifest does not match the checkpoint recorded by Studio.",
    )
    files = {f.rel_path for f in manifest.files if f.byte_size}
    _require(
        {
            "optimizer.pt",
            "scheduler.pt",
            "trainer_state.json",
            "adapter_model.safetensors",
        }
        <= files,
        "Incomplete trainer state. Refusing a fresh start.",
    )
    with open_artifact_file(checkpoint / "trainer_state.json") as handle:
        state = json.load(handle)
    _require(state.get("global_step") == manifest.step > 0, "Trainer step mismatch.")
    # ModelGit metadata references identify the pinned revision, not a digest of local weights.
    base_ref = f"{run.base_model}@{revision}"
    payload = {
        "dataset": {
            "name": cfg.get("manifest_artifact_id") or "sft",
            "split": "train",
            "path": str(dataset),
            "sha256": digest,
            "version": digest[:12],
            "row_count": cfg["record_count"],
        },
        "base_model": {
            "model_id": run.base_model,
            "ref": base_ref,
            "sha256": hashlib.sha256(base_ref.encode()).hexdigest(),
        },
        "adapter_path": checkpoint / "adapter_model.safetensors",
        "config": cfg,
        "environment": {"studio_run_id": run_id},
        "resumable_state_ref": {
            "sha256": manifest.checkpoint_id.removeprefix("sha256:"),
            "step": manifest.step,
            "has_optimizer_state": True,
            "has_scheduler_state": True,
        },
        "name": f"{run_id} · step {manifest.step}",
    }
    return payload, checkpoint, state


def capture_run(service, project_id, run_id, token):
    _require(
        get_fencing_token(service.workspace, project_id) == token,
        "Refresh the current project.",
    )
    payload, _, _ = _snapshot(service, run_id)
    with ModelGitStore(resolve_model_git_db_path(service.workspace)) as store:
        result = store.save_checkpoint(
            project_id,
            f"studio/{run_id}",
            auto_create_branch=True,
            run_id=run_id,
            expected_head_checkpoint_id=None,
            idempotency_key=f"studio:{run_id}",
            **payload,
        )
    return {"project_id": project_id, "checkpoint_id": result["checkpoint_id"]}


def resume_training(service, project_id, checkpoint_id, token, *, confirmed=False):
    _require(
        confirmed is True and get_fencing_token(service.workspace, project_id) == token,
        "Confirm training on the current project.",
    )
    db = resolve_model_git_db_path(service.workspace)
    _require(db.is_file(), "No saved milestones.")
    with ModelGitStore(db) as store:
        ckpt = store.get_checkpoint(project_id, checkpoint_id)
        branch = next(
            (
                b["branch_name"]
                for b in store.list_branches(project_id)
                if b["branch_id"] == ckpt["branch_id"]
                and b["head_checkpoint_id"] == checkpoint_id
            ),
            None,
        )
        _require(branch, "Fork this older checkpoint before continuing.")
        source_id = ckpt["environment"].get("studio_run_id")
        _require(source_id, "Capture the original local run first.")
        payload, directory, state = _snapshot(service, source_id)
        cfg = payload["config"]
        _require(
            ckpt["config"] == cfg
            and ckpt["resumable_state_ref"]["sha256"] == payload["resumable_state_ref"]["sha256"],
            "Studio checkpoint or configuration changed.",
        )
        step = state["global_step"]
        _require(
            step < state.get("max_steps", 0), "This training plan is already complete."
        )
        grant = AccessGrant(
            "local-user",
            project_id,
            frozenset({"train"}),
            allowed_branches=frozenset({branch}),
        )
        op = uuid4().hex
        with open_fork_dispatch(
            store,
            project_id=project_id,
            branch_name=branch,
            source_checkpoint_id=checkpoint_id,
            mode="resume_run",
            operation_id=op,
            output_dir=service.studio_dir / "local_work" / f"ft-{op}",
            access_grant=grant,
            expected_head_checkpoint_id=checkpoint_id,
            expected_step=step,
            expected_base_model=payload["base_model"]["model_id"],
            expected_base_model_sha256=payload["base_model"]["sha256"],
            expected_dataset_sha256=payload["dataset"]["sha256"],
            require_scheduler_state=True,
            checkpoint_dir=directory,
            required_free_bytes=sum(p.stat().st_size for p in directory.iterdir()),
        ) as session:
            with open_artifact_file(Path(payload["dataset"]["path"])) as handle:
                records = [json.loads(line) for line in handle]
            _require(
                get_fencing_token(service.workspace, project_id) == token,
                "Stale project state.",
            )
            run = service.finetune_launch(
                base_model=session.target.base_model_id,
                records=records,
                execution_mode="local",
                epochs=cfg["epochs"],
                learning_rate=cfg["learning_rate"],
                lora_r=cfg["lora_r"],
                model_revision=cfg["model_revision"],
                lisa_layers=cfg.get("lisa_layers", 0),
                pro_config=cfg.get("fork_pro_config"),
                resume_from_checkpoint=str(directory),
                _fork_operation=op,
            )["run"]
            first = next(
                (e for e in run["events"] if e["stage"] == "first_restored_step"), {}
            )
            _require(
                run["status"] == "completed"
                and first.get("restored_step") == step
                and first.get("step") == step + 1,
                "No verified first optimizer step after restoration.",
            )
            updated, _, progress = _snapshot(service, run["run_id"])
            _require(
                progress["global_step"] > step
                and updated["dataset"]["sha256"] == session.target.dataset_sha256
                and updated["base_model"] == payload["base_model"],
                "Output identity or progress mismatch.",
            )
            updated["environment"]["first_restored_step"] = step + 1
            result = session.finalize(access_grant=grant, **updated)
            return {
                "project_id": project_id,
                "checkpoint_id": result["checkpoint"]["checkpoint_id"],
                "run_id": run["run_id"],
                "first_restored_step": step + 1,
                "status": result["status"],
            }
