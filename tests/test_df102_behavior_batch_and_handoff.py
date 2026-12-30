import base64
import json
import os
from pathlib import Path

import pytest

from dataforge_workbench.behavior import BehaviorStore, build_dataset, import_transcript
from dataforge_workbench.cli import main
from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.pairs import StudioPairStore, export_unsloth_sft_jsonl
from dataforge_workbench.studio.service import StudioService
from dataforge_workbench.studio.training_handoff import (
    handoff_behavior_dataset_to_studio,
)


def test_import_preserves_context_rubric_tools_task_and_redaction(tmp_path):
    transcript = tmp_path / "batch.jsonl"
    row = {
        "task": "weather_check api_token=tasksecret",
        "model_id": "local-demo",
        "model_sha256": "b" * 64,
        "runtime_attestation": {"backend": "cpu", "secret": "attsecret"},
        "expected_rule": {"kind": "json_valid", "note": "owner@example.org"},
        "messages": [
            {"role": "system", "content": "Workspace /Users/alice/private"},
            {"role": "user", "content": "Check weather"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"api_key":"toolsecret"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "weather",
                "content": '{"temp":25,"token":"ressecret"}',
            },
            {"role": "assistant", "content": "Bad final sk-secret123"},
        ],
    }
    transcript.write_text(json.dumps(row) + "\n", encoding="utf-8")

    with BehaviorStore(tmp_path) as store:
        cases = import_transcript(store, transcript)
        assert len(cases) == 1
        case = cases[0]
        assert case.prompt == "Check weather"
        assert case.task.startswith("weather_check ")
        assert case.model_id == "local-demo"
        assert case.model_sha256 == "b" * 64
        assert case.runtime_attestation == {"backend": "cpu", "secret": "[REDACTED]"}
        assert case.expected_rule == {"kind": "json_valid", "note": "[REDACTED]"}
        assert len(case.context_messages) == 1
        assert case.context_messages[0]["role"] == "system"
        assert len(case.tool_calls) == 1
        assert len(case.tool_results) == 1
        assert case.redaction_count > 0

    disk = store.path.read_bytes()
    for secret in (b"tasksecret", b"attsecret", b"owner@example.org", b"alice", b"toolsecret", b"ressecret", b"sk-secret123"):
        assert secret not in disk


def test_import_rejects_oversized_and_symlink_transcripts(tmp_path):
    big = tmp_path / "big.jsonl"
    big.write_text(json.dumps({"prompt": "p" * 200, "output": "bad"}) + "\n", encoding="utf-8")
    link = tmp_path / "link.jsonl"
    os.symlink(big, link)

    with BehaviorStore(tmp_path) as store:
        with pytest.raises(ValueError, match="limit"):
            import_transcript(store, big, max_bytes=128)
        with pytest.raises(ValueError, match="regular non-symlink"):
            import_transcript(store, link)
        assert store.list_cases() == []


def test_import_malformed_middle_line_writes_nothing_and_retry_has_no_duplicates(tmp_path):
    path = tmp_path / "mid_bad.jsonl"
    lines = [
        json.dumps({"prompt": "turn 1", "bad_output": "wrong 1"}),
        json.dumps({"prompt": "turn 2 with sep \u2028 inside", "bad_output": "wrong 2"}),
        "{bad json on line 3",
        json.dumps({"prompt": "turn 4", "bad_output": "wrong 4"}),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with BehaviorStore(tmp_path) as store:
        with pytest.raises(ValueError, match="line 3"):
            import_transcript(store, path)
        assert store.list_cases() == []

    # Fix line 3 and retry -> exact 4 rows, zero duplicates.
    lines[2] = json.dumps({"prompt": "turn 3 fixed", "bad_output": "wrong 3"})
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with BehaviorStore(tmp_path) as store:
        imported = import_transcript(store, path)
        assert len(imported) == 4
        assert [c.prompt for c in store.list_cases()] == [
            "turn 1",
            "turn 2 with sep \u2028 inside",
            "turn 3 fixed",
            "turn 4",
        ]


def test_import_invalid_schema_in_middle_reports_exact_line_and_rolls_back(tmp_path):
    path = tmp_path / "mid_invalid.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "ok 1", "bad_output": "b1"}),
                "",
                json.dumps({"messages": [{"role": "user", "content": "unanswered"}]}),
                json.dumps({"prompt": "ok 4", "bad_output": "b4"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with BehaviorStore(tmp_path) as store:
        with pytest.raises(ValueError, match="line 3"):
            import_transcript(store, path)
        assert store.list_cases() == []


def test_import_jsonl_with_json_extension_reports_exact_line(tmp_path):
    path = tmp_path / "disguised.json"
    path.write_text(
        json.dumps({"prompt": "ok 1", "bad_output": "b1"})
        + "\n"
        + "{broken\n"
        + json.dumps({"prompt": "ok 3", "bad_output": "b3"})
        + "\n",
        encoding="utf-8",
    )
    with BehaviorStore(tmp_path) as store:
        with pytest.raises(ValueError, match="line 2"):
            import_transcript(store, path)
        assert store.list_cases() == []


def test_revoke_approval_persists_across_reload_and_excludes_from_export(tmp_path, capsys):
    init_workspace(tmp_path, persist_identity=False)
    with BehaviorStore(tmp_path) as store:
        keep = store.capture("Keep prompt", "wrong keep")
        revoke = store.capture("Revoke prompt", "wrong revoke")
        store.approve(keep.case_id, "right keep")
        store.approve(revoke.case_id, "right revoke")

    # Revoke without passing --corrected-output: keeps saved answer, reverts status to pending.
    assert main(["behavior", "edit", revoke.case_id, "--workspace", str(tmp_path), "--json"]) == 0
    revoked_payload = json.loads(capsys.readouterr().out)
    assert revoked_payload["ok"] is True
    assert revoked_payload["status"] == "pending"
    assert revoked_payload["corrected_output"] == "right revoke"

    with BehaviorStore(tmp_path) as reopened:
        assert reopened.get(revoke.case_id).status == "pending"
        exported = build_dataset(reopened, tmp_path / "out", format="sft")
        assert exported["count"] == 1
        rows = [json.loads(line) for line in Path(exported["path"]).read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1
        assert rows[0]["messages"][0]["content"] == "Keep prompt"


@pytest.mark.parametrize(
    ("fmt", "objective"),
    [("sft", "sft"), ("preference", "dpo"), ("preference", "orpo")],
)
def test_end_to_end_3_approved_plus_1_holdout_handoff_no_leakage(tmp_path, capsys, fmt, objective):
    init_workspace(tmp_path, persist_identity=False)
    holdout_prompt = "HOLDOUT_SECRET_QUESTION_NEVER_TRAIN"
    with BehaviorStore(tmp_path) as store:
        for i in range(3):
            case = store.capture(f"Train question {i}", f"Wrong answer {i}")
            store.approve(case.case_id, f"Correct answer {i}")
        # Duplicate approved case should be deduplicated cleanly.
        dup = store.capture("Train question 0", "Wrong answer 0")
        store.approve(dup.case_id, "Correct answer 0")
        # Holdout case even if approved must NEVER enter training or notebook.
        holdout = store.capture(holdout_prompt, "Holdout wrong", split="holdout")
        store.approve(holdout.case_id, "Holdout answer")

    assert (
        main(
            [
                "behavior",
                "handoff",
                "--workspace",
                str(tmp_path),
                "--format",
                fmt,
                "--objective",
                objective,
                "--json",
            ]
        )
        == 0
    )
    handoff = json.loads(capsys.readouterr().out)
    assert handoff["ok"] is True
    assert handoff["status"] == "ready"
    assert handoff["format"] == fmt
    assert handoff["objective"] == objective
    assert handoff["dataset_count"] == 3
    assert handoff["accepted_count"] == 3
    assert handoff["holdout_count"] == 1

    studio = StudioService(tmp_path)
    if fmt == "sft":
        manifest_id = handoff["manifest_artifact_id"]
        assert manifest_id
        bundle = export_unsloth_sft_jsonl(tmp_path, manifest_artifact_id=manifest_id)
        assert bundle.record_count == 3
        sft_text = Path(bundle.sft_jsonl_path).read_text(encoding="utf-8")
        assert holdout_prompt not in sft_text
        for i in range(3):
            assert f"Train question {i}" in sft_text
        notebook = studio.export_colab_notebook(
            base_model="Qwen/Qwen2.5-1.5B-Instruct",
            manifest_artifact_id=manifest_id,
            training_objective="sft",
        )
        assert notebook["cell_count"] >= 3
        assert holdout_prompt not in notebook["notebook_json"]
    else:
        trait = handoff["pair_trait_filter"]
        assert trait
        assert handoff["preference_source"] == "pairs"
        # Re-handoff is idempotent (no duplicate pairs).
        handoff_again = handoff_behavior_dataset_to_studio(
            tmp_path, format=fmt, objective=objective,
        )
        assert handoff_again["pair_trait_filter"] == trait
        stored_pairs = [p for p in StudioPairStore(tmp_path).list_pairs() if p.trait == trait]
        assert len(stored_pairs) == 3
        assert all(holdout_prompt not in p.prompt for p in stored_pairs)
        notebook = studio.export_colab_notebook(
            base_model="Qwen/Qwen2.5-1.5B-Instruct",
            training_objective=objective,
            preference_source="pairs",
            pair_trait_filter=trait,
        )
        assert notebook["dataset_inlined"] is True
        pref_text = Path(notebook["preference_dataset_path"]).read_text(encoding="utf-8")
        pref_rows = [json.loads(line) for line in pref_text.splitlines() if line.strip()]
        assert len(pref_rows) == 3
        assert holdout_prompt not in pref_text
        # Confirm notebook embeds those exact 3 rows without holdout.
        encoded_lines = [
            cell_line
            for cell in json.loads(notebook["notebook_json"])["cells"]
            for cell_line in cell.get("source", [])
            if "b64decode(" in cell_line
        ]
        assert len(encoded_lines) == 1
        b64_payload = encoded_lines[0].split("b64decode('", 1)[1].split("')", 1)[0]
        decoded = base64.b64decode(b64_payload).decode("utf-8")
        assert len([line for line in decoded.splitlines() if line.strip()]) == 3
        assert holdout_prompt not in decoded


def test_handoff_rejects_mismatched_objective_and_holdout_overlap(tmp_path):
    with BehaviorStore(tmp_path) as store:
        case = store.capture("Same prompt", "bad")
        store.approve(case.case_id, "good")
        store.capture("  SAME  prompt ", "hold bad", split="holdout")

    with pytest.raises(StudioError, match="objective"):
        handoff_behavior_dataset_to_studio(tmp_path, format="sft", objective="dpo")
    with pytest.raises(StudioError, match="objective"):
        handoff_behavior_dataset_to_studio(tmp_path, format="preference", objective="sft")
    with pytest.raises(StudioError, match="leakage"):
        handoff_behavior_dataset_to_studio(tmp_path, format="sft", objective="sft")
