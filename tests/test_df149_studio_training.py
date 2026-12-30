import hashlib
import json

import pytest

from dataforge_workbench.state import create_project
from dataforge_workbench.studio import StudioService
from dataforge_workbench.studio.checkpoint_manifest import (
    build_checkpoint_manifest,
    write_checkpoint_manifest,
)
from dataforge_workbench.studio.fork_history_ops import (
    list_all_milestones,
    revert_and_fork_branch,
)
from dataforge_workbench.studio.fork_resume import ForkResumeError
from dataforge_workbench.studio.fork_training import capture_run, resume_training

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REV = "b" * 40


def runner(*, work_dir, uploads, script, **kwargs):
    resuming = "checkpoint-2" in script
    step = 3 if resuming else 2
    directory = work_dir / f"checkpoint-{step}"
    directory.mkdir(parents=True)
    for file in ("optimizer.pt", "scheduler.pt", "adapter_model.safetensors"):
        (directory / file).write_bytes(str(step).encode())
    (directory / "trainer_state.json").write_text(
        json.dumps({"global_step": step, "max_steps": 3})
    )
    digest = hashlib.sha256(uploads[0][1].read_bytes()).hexdigest()
    assert digest in script
    manifest = build_checkpoint_manifest(
        directory,
        step=step,
        recipe_id="text.causal.v1",
        base_model=MODEL,
        model_revision=REV,
        dataset_digest=f"sha256:{digest}",
    )
    write_checkpoint_manifest(directory, manifest)
    events = (
        [{"stage": "first_restored_step", "restored_step": 2, "step": 3}]
        if resuming
        else []
    )
    return {
        "events": [
            *events,
            {
                "stage": "checkpoint_flushed",
                "path": str(directory),
                "step": step,
                "checkpoint_id": manifest.checkpoint_id,
            },
        ]
    }


def test_capture_fork_resume(tmp_path, local_runner=runner):
    pid = create_project(tmp_path, display_name="Study").project_id
    service = StudioService(tmp_path, local_runner=local_runner)
    run = service.finetune_launch(
        base_model=MODEL,
        model_revision=REV,
        execution_mode="local",
        records=[{"input": "hi", "output": "hello"}],
    )["run"]
    source = capture_run(service, pid, run["run_id"], 0)["checkpoint_id"]
    branch = revert_and_fork_branch(
        tmp_path, pid, source, "exp/one", expected_fencing_token=0, create_draft=True
    )
    draft = branch["draft_checkpoint_id"]
    service = StudioService(tmp_path, local_runner=local_runner)
    with pytest.raises(ForkResumeError):
        resume_training(service, pid, draft, 0, confirmed=True)
    with pytest.raises(ForkResumeError):
        resume_training(service, pid, draft, 1)
    result = resume_training(service, pid, draft, 1, confirmed=True)
    assert result["first_restored_step"] == 3
    assert result["run_id"] != run["run_id"]
    history = list_all_milestones(tmp_path, pid)
    assert history["serving_checkpoint_id"] is None
    saved = next(
        m
        for m in history["milestones"]
        if m["checkpoint_id"] == result["checkpoint_id"]
    )
    assert saved["parent_checkpoint_id"] == draft
    assert saved["branch_name"] == "exp/one"
    with pytest.raises(ForkResumeError):
        resume_training(service, pid, draft, 1, confirmed=True)
