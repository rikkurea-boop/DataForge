"""End-to-end CLI wiring tests for Wave 4-7 backend modules (Wave 8)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from dataforge_workbench.cli.main import main
from dataforge_workbench.memory.cross_project_transfer import grant_transfer_permission
from dataforge_workbench.memory.research_memory import (
    ExperimentConditions,
    ExperimentOutcome,
    ExperimentRecord,
    ExperimentSource,
    record_experiment,
)
from dataforge_workbench.memory.research_sharing import build_share_preview
from dataforge_workbench.research_map.skill_retrieval import (
    SKILL_INDEX_RELPATH,
    SkillIndex,
    SkillRecord,
)
from dataforge_workbench.studio.distributed_coordinator import (
    DistributedCoordinator,
    compute_payload_digest,
)

ROOT = Path(__file__).resolve().parents[1]


def _run_cli(capsys, argv: list[str]) -> tuple[int, dict]:
    rc = main(argv)
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    return rc, payload


def _init_workspace(capsys, ws: Path, name: str = "wave8") -> str:
    rc, payload = _run_cli(capsys, ["init", "--workspace", str(ws), "--name", name, "--json"])
    assert rc == 0, payload
    return payload["data"]["project_id"]


def test_surgery_merge_stack_preview_and_gate(tmp_path: Path, capsys) -> None:
    plan_path = tmp_path / "plan.json"
    tensors_path = tmp_path / "tensors.json"
    plan_path.write_text(
        json.dumps([{"step_id": "s1", "method": "dare", "drop_rate": 0.25, "seed": 7}]),
        encoding="utf-8",
    )
    tensors_path.write_text(
        json.dumps(
            {
                "model.layers.0.self_attn.q_proj.weight": [
                    [1.0, 0.2],
                    [0.3, -0.5],
                ]
            }
        ),
        encoding="utf-8",
    )

    rc, preview = _run_cli(
        capsys,
        [
            "surgery",
            "merge-stack-preview",
            "--plan",
            str(plan_path),
            "--tensors",
            str(tensors_path),
            "--family",
            "llm",
            "--json",
        ],
    )
    assert rc == 0, preview
    assert preview["schema"] == "dataforge.merge_stack.v1"
    assert preview["before_digest"]
    assert preview["after_digest"]
    assert len(preview["steps"]) == 1

    # Fail-closed gate checks: FAIL, STALE, MISSING, and mismatched digest all block.
    for verdict, eval_digest, expected_reason in (
        ("FAIL", "abc123", "IMPACT_FAIL"),
        ("STALE", "abc123", "IMPACT_STALE"),
        ("INCONCLUSIVE", "abc123", "IMPACT_INCONCLUSIVE"),
        ("MISSING", None, "IMPACT_MISSING"),
        ("PASS", "different", "DIGEST_MISMATCH"),
    ):
        argv = [
            "surgery",
            "merge-stack-gate",
            "--stack-id",
            "stack-1",
            "--current-digest",
            "abc123",
            "--verdict",
            verdict,
            "--json",
        ]
        if eval_digest is not None:
            argv.extend(["--evaluated-digest", eval_digest])
        rc, decision = _run_cli(capsys, argv)
        assert rc == 0
        assert decision["allowed"] is False
        assert decision["reason_code"] == expected_reason

    rc, allowed = _run_cli(
        capsys,
        [
            "surgery",
            "merge-stack-gate",
            "--stack-id",
            "stack-1",
            "--current-digest",
            "abc123",
            "--verdict",
            "PASS",
            "--evaluated-digest",
            "abc123",
            "--json",
        ],
    )
    assert rc == 0
    assert allowed["allowed"] is True
    assert allowed["reason_code"] == "EXPORT_ALLOWED"


def test_studio_research_memory_and_idle_status(tmp_path: Path, capsys) -> None:
    ws = tmp_path / "ws"
    project_id = _init_workspace(capsys, ws)

    record = ExperimentRecord(
        record_id="exp-001",
        project_id=project_id,
        source=ExperimentSource.STUDIO,
        hypothesis="Rank 16 improves exact match on small QA split",
        outcome=ExperimentOutcome.BETTER,
        method_tags=("lora", "r16"),
        conditions=ExperimentConditions(hardware_label="M3-Max", vram_mb=32768),
        metrics={"em": 0.72},
    )
    record_experiment(ws, project_id, record)

    rc, mem = _run_cli(
        capsys,
        ["studio", "research-memory", "--workspace", str(ws), "--project-id", project_id, "--json"],
    )
    assert rc == 0, mem
    assert mem["data"]["count"] == 1
    assert mem["data"]["experiments"][0]["record_id"] == "exp-001"
    assert mem["data"]["experiments"][0]["outcome"] == "BETTER"

    # Idle status is read-only and default OFF (enabled=False, zero jobs created).
    rc, idle = _run_cli(
        capsys,
        ["studio", "idle-status", "--workspace", str(ws), "--project-id", project_id, "--json"],
    )
    assert rc == 0, idle
    assert idle["data"]["config"]["enabled"] is False
    assert idle["data"]["state"] == "DISABLED"
    assert idle["data"]["jobs_created"] == 0
    assert not (ws / "studio" / "idle_research" / f"{project_id}.json").exists()


def test_studio_share_inspect_never_auto_executes(tmp_path: Path, capsys) -> None:
    record = ExperimentRecord(
        record_id="exp-share-1",
        project_id="proj-src",
        source=ExperimentSource.MANUAL,
        hypothesis="Lower LR avoids divergence",
        outcome=ExperimentOutcome.BETTER,
        conditions=ExperimentConditions(hardware_label="A100", vram_mb=81920),
        metrics={"loss": 1.25},
    )
    preview = build_share_preview(
        [record],
        control_summaries={"exp-share-1": "Matched seed and batch size"},
        limitations={"exp-share-1": ["Small synthetic benchmark"]},
        verification_tiers={"exp-share-1": "AUTHOR_REPORTED"},
    )
    bundle_path = tmp_path / "bundle.json"
    conds_path = tmp_path / "local_conditions.json"
    bundle_path.write_text(json.dumps(preview.to_bundle_dict()), encoding="utf-8")
    conds_path.write_text(json.dumps({"hardware_label": "M3-Max", "vram_mb": 32768}), encoding="utf-8")

    rc, inspected = _run_cli(
        capsys,
        [
            "studio",
            "share-inspect",
            "--bundle",
            str(bundle_path),
            "--local-conditions",
            str(conds_path),
            "--json",
        ],
    )
    assert rc == 0, inspected
    assert inspected["data"]["auto_execute"] is False
    assert inspected["data"]["checksum_valid"] is True
    assert inspected["data"]["valid"] is True


def test_studio_transfer_status_and_coordinator_snapshot(tmp_path: Path, capsys) -> None:
    ws = tmp_path / "ws"
    project_id = _init_workspace(capsys, ws)

    grant_transfer_permission(
        ws,
        grant_id="grant-1",
        source_project_id="other-proj",
        target_project_id=project_id,
        allowed_categories=("lesson_summary",),
        actor="human-1",
        actor_kind="human",
    )

    rc, status = _run_cli(
        capsys,
        ["studio", "transfer-status", "--workspace", str(ws), "--project-id", project_id, "--json"],
    )
    assert rc == 0, status
    assert status["data"]["project_id"] == project_id
    assert status["data"]["scanned_other_projects"] is False
    assert status["data"]["active_grants_count"] == 1
    assert status["data"]["grants"][0]["grant_id"] == "grant-1"
    assert status["data"]["proposals"] == []

    # Coordinator snapshot from a persisted ledger.
    ledger_path = tmp_path / "coord.json"
    coord = DistributedCoordinator()
    coord.register_worker("worker-a", ("gpu", "eval"), total_vram_mb=24576, max_concurrent_tasks=2, now=10.0)
    coord.submit_task("task-1", compute_payload_digest({"job": "smoke"}), required_capabilities=("gpu",), required_vram_mb=8192)
    coord.save_ledger(ledger_path)

    rc, snap = _run_cli(
        capsys,
        ["studio", "coordinator-snapshot", "--ledger", str(ledger_path), "--now", "12.0", "--json"],
    )
    assert rc == 0, snap
    assert snap["data"]["transport_mode"] == "in_process_simulation"
    assert snap["data"]["online_workers"] == 1
    assert snap["data"]["pending_tasks"] == 1


def test_impact_retrieval_gate_leak_and_moe_balance(tmp_path: Path, capsys) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    cases_path = tmp_path / "cases.json"
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"

    cases = [
        {"query_id": "q1", "group_id": "g-leak", "relevant_doc_ids": ["doc-1"], "split": "holdout"},
        {"query_id": "q2", "group_id": "g-ok", "relevant_doc_ids": ["doc-2"], "split": "holdout"},
    ]
    baseline = {
        "run_id": "base-1",
        "model_id": "bge-base",
        "rankings": {"q1": ["doc-1", "doc-3"], "q2": ["doc-2", "doc-4"]},
        "dev_group_ids": [],
    }
    candidate = {
        "run_id": "cand-1",
        "model_id": "bge-cand",
        "rankings": {"q1": ["doc-1", "doc-3"], "q2": ["doc-2", "doc-4"]},
        "dev_group_ids": ["g-leak"],
    }
    cases_path.write_text(json.dumps(cases), encoding="utf-8")
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")

    rc, gate = _run_cli(
        capsys,
        [
            "impact",
            "retrieval-gate",
            "--workspace",
            str(ws),
            "--cases",
            str(cases_path),
            "--baseline",
            str(baseline_path),
            "--candidate",
            str(candidate_path),
            "--json",
        ],
    )
    assert rc == 0, gate
    assert gate["verdict"] == "LEAK_DETECTED"
    assert gate["leak_findings"]

    profile_path = tmp_path / "moe_cand.json"
    moe_base_path = tmp_path / "moe_base.json"
    moe_base_path.write_text(
        json.dumps({"layer_index": 0, "total_experts": 4, "top_k": 2, "token_counts": [25, 25, 25, 25]}),
        encoding="utf-8",
    )
    profile_path.write_text(
        json.dumps({"layer_index": 0, "total_experts": 4, "top_k": 2, "token_counts": [90, 5, 3, 2]}),
        encoding="utf-8",
    )

    rc, solo = _run_cli(
        capsys,
        ["impact", "moe-balance", "--workspace", str(ws), "--profile", str(profile_path), "--json"],
    )
    assert rc == 0, solo
    assert "metrics" in solo
    assert "comparison" not in solo
    assert solo["metrics"]["over_concentrated_expert_ids"] == [0]

    rc, compared = _run_cli(
        capsys,
        [
            "impact",
            "moe-balance",
            "--workspace",
            str(ws),
            "--profile",
            str(profile_path),
            "--baseline",
            str(moe_base_path),
            "--json",
        ],
    )
    assert rc == 0, compared
    assert compared["comparison"]["fail_closed"] is True
    assert compared["comparison"]["delta_normalized_entropy"] < 0


def test_research_map_skill_search_missing_and_populated(tmp_path: Path, capsys) -> None:
    ws = tmp_path / "ws"
    project_id = _init_workspace(capsys, ws)

    # Missing DB returns explicit empty status and never creates the DB.
    rc, missing = _run_cli(
        capsys,
        [
            "research-map",
            "skill-search",
            "--workspace",
            str(ws),
            "--query",
            "lora",
            "--project-id",
            project_id,
            "--json",
        ],
    )
    assert rc == 0, missing
    assert missing["status"] == "index_missing"
    assert missing["index_exists"] is False
    assert missing["results"] == []
    assert not (ws / SKILL_INDEX_RELPATH).exists()

    # Populate index and search.
    with SkillIndex(workspace=ws, expected_project_id=project_id) as idx:
        idx.upsert_skill(
            SkillRecord(
                skill_id="skill-lora-1",
                name="LoRA Rank Sweep",
                summary="Choose rank and alpha for small adapters.",
                body="Full detailed body that must not be returned by search.",
                tags=("lora", "finetune"),
                scope="project",
                owner_project_id=project_id,
            )
        )

    rc, found = _run_cli(
        capsys,
        [
            "research-map",
            "skill-search",
            "--workspace",
            str(ws),
            "--query",
            "lora",
            "--project-id",
            project_id,
            "--limit",
            "5",
            "--json",
        ],
    )
    assert rc == 0, found
    assert found["status"] == "ok"
    assert found["index_exists"] is True
    assert len(found["results"]) == 1
    assert found["results"][0]["skill_id"] == "skill-lora-1"
    assert "body" not in found["results"][0]

    # Fail-closed when existing index is queried without --project-id.
    rc, err = _run_cli(
        capsys,
        [
            "research-map",
            "skill-search",
            "--workspace",
            str(ws),
            "--query",
            "lora",
            "--json",
        ],
    )
    assert rc == 2
    assert "project-id" in err["error"]


def test_subprocess_cli_entrypoint_smoke() -> None:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "dataforge_workbench.cli",
            "surgery",
            "merge-stack-gate",
            "--stack-id",
            "smoke",
            "--current-digest",
            "d1",
            "--verdict",
            "STALE",
            "--evaluated-digest",
            "d0",
            "--json",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(proc.stdout)
    assert data["allowed"] is False
    assert data["reason_code"] == "IMPACT_STALE"
