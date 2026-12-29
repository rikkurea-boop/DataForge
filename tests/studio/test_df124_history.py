from dataforge_workbench.studio.models import StudioRunRecord
from dataforge_workbench.studio.service import StudioService


def test_history_reopen_and_missing_file(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        (root / "studio" / "runs").mkdir(parents=True)
        dataset = root / "training.jsonl"
        dataset.write_text("{}\n", encoding="utf8")
        for i in range(2 if root == a else 1):
            stamp = f"2026-01-0{i + 1}T00:00:00Z"
            StudioService(root)._save_run(StudioRunRecord(
                run_id=f"run-{i}", kind="finetune", status="completed",
                execution_mode="local", base_model=root.name, runtime_spec="cpu",
                created_at=stamp, updated_at=stamp, config_summary={"epochs": i + 1},
                artifacts={"sft_jsonl_path": str(dataset)},
            ))
    first = StudioService(a).runs_list()["runs"]
    assert [r["config_summary"]["epochs"] for r in first] == [2, 1]
    assert "unavailable_artifacts" not in first[-1]
    assert StudioService(b).runs_list()["runs"][0]["base_model"] == "b"
    (a / "training.jsonl").rename(a / "moved.jsonl")
    original = StudioService(a).runs_list()["runs"][-1]
    assert original["base_model"] == "a" and original["run_id"] == "run-0"
    assert original["unavailable_artifacts"] == ["sft_jsonl_path"]
