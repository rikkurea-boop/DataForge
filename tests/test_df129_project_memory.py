import json
from uuid import uuid4

import pytest

from dataforge_workbench.behavior.store import BehaviorStore
from dataforge_workbench.cli.main import main
from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.memory.project import project_memory
from dataforge_workbench.security.project_gate import ProjectGateError
from dataforge_workbench.state.project_identity import create_project
from dataforge_workbench.studio.models import StudioRunRecord
from dataforge_workbench.studio.service import StudioService


def make_project(root):
    root.mkdir()
    return create_project(root, initializer=lambda p: init_workspace(p, persist_identity=False)).project_id


def test_current_reviews_across_restart_and_projects(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    pid, other = make_project(a), make_project(b)
    with BehaviorStore(a) as store:
        first = store.capture("sensitive prompt", "bad")
        store.approve(first.case_id)
        hidden = store.capture("hidden", "bad", split="holdout")
        store.approve(hidden.case_id)
        store.capture("pending", "bad")
        assert project_memory(a, pid)["reviews"] == [{"case_id": first.case_id, "decision": "approved"}]
        store.approve(first.case_id, "private correction")
        store.approve(store.capture("second", "bad").case_id)
    assert main(["studio", "project-memory", "--workspace", str(a), "--project-id", pid,
                 "--limit", "1", "--json"]) == 0
    raw = capsys.readouterr().out
    assert first.case_id in raw and "user_correction" in raw and hidden.case_id not in raw
    assert "private correction" not in raw and "sensitive prompt" not in raw
    assert project_memory(a, pid, limit=1)["truncated"]
    assert not project_memory(b, other, query=first.case_id)["reviews"]
    with pytest.raises(ProjectGateError):
        project_memory(b, pid)
    with BehaviorStore(a) as store:
        store.review(first.case_id, "rejected")
    assert not project_memory(a, pid, query=first.case_id)["reviews"]


def test_only_safe_run_and_eval_references(tmp_path):
    root = tmp_path / "a"
    pid = make_project(root)
    svc = StudioService(root)
    svc.runs_dir.mkdir(parents=True, exist_ok=True)
    rid = "ft-" + uuid4().hex
    stamp = "2026-12-06T00:00:00Z"
    svc._save_run(StudioRunRecord(rid, "finetune", "completed", "local", "private model", "cpu",
                                  stamp, stamp, {"api_key": "secret marker"}))
    saved = svc.eval_run_rubric(run_id=rid, rubric={"rules": [
        {"rule_id": "word", "kind": "contains", "target": "hello"}]}, samples=[{"output": "secret marker"}])
    (svc.runs_dir / "broken.json").write_text("invalid")
    result = project_memory(root, pid, query=saved["eval_id"])
    assert result["runs"][0]["run_id"] == rid and result["skipped_runs"] == 1
    assert "private model" not in json.dumps(result) and "secret marker" not in json.dumps(result)
    assert not project_memory(root, pid, query="secret marker")["runs"]
    with pytest.raises(ValueError):
        project_memory(root, pid, limit=0)


def test_refuse_other_project_via_link(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    pid = make_project(a)
    make_project(b)
    with BehaviorStore(b) as store:
        store.approve(store.capture("private", "bad").case_id)
    try:
        (a / "behavior").symlink_to(b / "behavior", target_is_directory=True)
    except OSError:
        pytest.skip("Cannot create directory symlink")
    with pytest.raises(ValueError):
        project_memory(a, pid)
