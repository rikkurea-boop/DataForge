"""Exercise the exact JSON boundary shared by Desktop and agent tools."""

import json
from hashlib import sha256
from unittest.mock import patch

import pytest

from dataforge_workbench.cli.research_tools import research_tool
from dataforge_workbench.labs.model_git import ModelGitStore
from dataforge_workbench.state import create_project
from dataforge_workbench.studio.fork_history_ops import (
    get_fencing_token,
    resolve_model_git_db_path,
)


def call(path, operation, *, review=False, **inputs):
    result = research_tool(
        path, "proj", {"operation": operation, "inputs": inputs}, review=review
    )
    return json.loads(json.dumps(result, allow_nan=False))


def test_catalog_denies_review_and_reserved_capabilities(tmp_path):
    catalog = call(tmp_path, "catalog")
    assert catalog["requires_review"]["lean-verify"]["expected_statement"] == "required"
    for operation in catalog["requires_review"]:
        with pytest.raises(ValueError, match="Unsupported"):
            call(tmp_path, operation)
    for op, key in [
        ("paper-run", "runner"),
        ("paper-run", "allow_network"),
        ("batch-plan", "conflict_ledger"),
        ("sources-search", "network_allowed"),
        ("paper-extract", "auto_execute_external_code"),
        ("experiment-propose", "project_id"),
        ("experiment-evaluate", "evaluator_fn"),
        ("paper-approve", "actor_kind"),
        ("lean-verify", "lean_executable"),
    ]:
        with pytest.raises(ValueError, match="Unsupported"):
            call(tmp_path, op, review=op in catalog["requires_review"], **{key: True})


def test_lean_review_never_accepts_skipped_proof(tmp_path):
    toolchain = "leanprover/lean4:v4.15.0"
    manifest = '{"packages":[]}'
    receipt = call(
        tmp_path,
        "lean-verify",
        review=True,
        claim_id="claim-1",
        invariant_id="inv-1",
        theorem_name="example_test",
        lean_source="theorem example_test : True := by sorry",
        lean_toolchain=toolchain,
        lake_manifest_json=manifest,
        expected_toolchain_sha256=sha256(toolchain.encode()).hexdigest(),
        expected_dependency_lock_sha256=sha256(manifest.encode()).hexdigest(),
        expected_kernel_expr_sha256="a" * 64,
        evidence_ids=["ev-1"],
        expected_statement=": True",
        expected_lean_version="4.15.0",
    )
    assert receipt["reason_code"] == "forbidden_lean_token"


def test_project_models_and_experiment(tmp_path):
    discovery = call(tmp_path, "models", candidates=[{"repo_id": "demo/model"}])
    assert (
        discovery["offline"] and discovery["recommended"][0]["repo_id"] == "demo/model"
    )
    proposal = call(
        tmp_path,
        "experiment-propose",
        statement="Frozen embeddings",
        prediction="Higher BLEU",
        falsifiable_test="Holdout",
        baseline_control="unmodified",
        stop_condition="budget",
        budget_limit={"max_runs": 1, "max_cost_usd": 5},
        hypothesis_author="alice",
        idempotency_key="exp-1",
        experiment_id="exp-a",
    )
    assert call(tmp_path, "experiment-get", experiment_id="exp-a") == proposal
    assert research_tool(tmp_path, "other", {"operation": "experiment-list"}) == []


def test_source_privacy_and_review(tmp_path):
    common = {"context_key": "private-context", "trigger_reason": "missing_evidence"}
    with patch("dataforge_workbench.cli.research_tools.HTTPSConnection") as connect:
        result = call(tmp_path, "sources-search", project_goal="private-goal", **common)
        assert result["calls_used"] == 0
        connect.assert_not_called()
        response = connect.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(
            {
                "message": {
                    "items": [
                        {
                            "DOI": "10.1234/xyz",
                            "title": ["Translation"],
                            "abstract": "Improved translation quality.",
                        }
                    ]
                }
            }
        ).encode()
        online = call(
            tmp_path,
            "sources-online",
            review=True,
            public_keywords=["translation"],
            **common,
        )
        assert online["calls_used"] == 2
        assert online["proposals"][0]["source_ref"] == "https://doi.org/10.1234/xyz"
        for req in connect.return_value.request.call_args_list:
            assert "translation" in req.args[1] and "private" not in req.args[1]
        response.status = 503
        failed = call(
            tmp_path,
            "sources-online",
            review=True,
            public_keywords=["translation"],
            **common,
        )
        assert "network_error" in failed["limits_hit"]


def test_conflict_halts(tmp_path):
    def requirement(access):
        return {
            "method_id": access,
            "requirement": access + " embeddings",
            "access": access,
            "region": "embeddings",
            "step": "step_1",
            "evidence_refs": [{"location": "p. 1", "evidence_id": "ev-" + access}],
        }

    conflict = {
        "conflict_id": "c-1",
        "group_id": "g-1",
        "plan_revision": 1,
        "methods": ["freeze", "update"],
        "requirement_a": requirement("freeze"),
        "requirement_b": requirement("update"),
        "condition": "same step",
        "change_needed": "delay update",
    }
    result = call(
        tmp_path,
        "conflict-halt",
        conflict=conflict,
        actor="agent",
        rationale="timing",
        idempotency_key="halt",
    )
    assert result["halted_groups"] == ["g-1"]


def test_batch_run_rejects_uninitialized_workspace_and_linked_db(tmp_path):
    inputs = {"orchestration_id": "orch", "bundle_id": "b", "idempotency_key": "k", "expected_revision": 1}
    with pytest.raises(ValueError, match="No initialized"):
        call(tmp_path, "batch-run", **inputs)
    create_project(tmp_path, display_name="Workspace")
    db = resolve_model_git_db_path(tmp_path)
    db.parent.mkdir(exist_ok=True)
    target = tmp_path / "outside.db"
    target.write_bytes(b"untouched")
    try:
        db.symlink_to(target)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises((ValueError, OSError), match="(?i)link"):
        call(tmp_path, "batch-run", **inputs)
    assert target.read_bytes() == b"untouched"


def test_paper_to_approved_batch(tmp_path):
    pid = create_project(tmp_path, display_name="Workspace").project_id
    model = tmp_path / "base.safetensors"
    model.write_bytes(b"base model")
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"text":"demo"}\n', encoding="utf-8")
    assert pid and pid != "proj"
    db = resolve_model_git_db_path(tmp_path)
    with ModelGitStore(db) as store:
        checkpoint = store.save_checkpoint(
            pid,
            "main",
            base_model=model,
            dataset={
                "name": "demo",
                "split": "train",
                "row_count": 1,
                "version": "v1",
                "path": str(dataset),
            },
            auto_create_branch=True,
        )
    budget = {"max_runtime_seconds": 10, "max_output_bytes": 65536, "max_cost_usd": 0}
    extracted = call(
        tmp_path,
        "paper-extract",
        pipeline_id="control",
        paper_id="p1",
        paper_title="Control experiment",
        claims=[{"id": "cl", "statement": "Metric equals 0.75"}],
        target_metric="accuracy",
        script_text='print(\'{"checks":{"golden":"passed"},"metric":0.75}\')',
        budget_limit=budget,
    )
    assert extracted["state"] == "awaiting_approval"
    digest = extracted["bundle_digest"]
    call(
        tmp_path,
        "paper-approve",
        review=True,
        pipeline_id="control",
        actor_id="alice",
        expected_bundle_digest=digest,
        budget_limit=budget,
    )
    limit = {
        "max_wall_seconds": 30,
        "max_gpu_minutes": 0,
        "max_cost_usd": 1,
        "max_calls": 5,
    }
    plan = call(
        tmp_path,
        "batch-plan",
        orchestration_id="orch-a",
        base_checkpoint_id=checkpoint["checkpoint_id"],
        held_out_eval_id="ev",
        eval_digest="a" * 64,
        model_version="base",
        scoring_version="v1",
        budget_limit=limit,
        bundles=[
            {
                "bundle_id": "control",
                "role": "control",
                "method_ids": [],
                "tier": "probe",
                "is_probe": True,
                "code_digest": digest,
                "source_scope": ["baseline"],
                "permission_scope": ["eval"],
            }
        ],
    )
    approved = call(
        tmp_path,
        "batch-approve",
        review=True,
        orchestration_id="orch-a",
        human_actor="alice",
        approved_bundle_ids=["control"],
        expected_bundles_digest=plan["bundles_digest"],
        budget_limit=limit,
    )
    result = call(
        tmp_path,
        "batch-run",
        orchestration_id="orch-a",
        bundle_id="control",
        idempotency_key="exec-1",
        expected_revision=approved["revision"],
    )
    assert result.get("error") is None, result.get("error")
    assert result["score"] == 0.75
    assert not result["paired_measurement"]
    assert result["branch_name"] == "proj/orch/orch-a/control"
    assert get_fencing_token(tmp_path, pid) == 1
    with ModelGitStore(db) as store:
        assert store.get_branch(pid, result["branch_name"])["branch_id"] == result["branch_id"]
        assert store.list_branches("proj") == []
