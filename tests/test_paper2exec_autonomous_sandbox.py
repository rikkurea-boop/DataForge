"""End-to-end tests for human-granted Paper2Exec offline sandbox autonomy."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from dataforge_workbench.research_map import (
    PaperPipelineError,
    ResearchMapStore,
    SandboxedResearchRunner,
    VerificationPlan,
    export_paper2skill,
    extract_method_stage,
    ingest_paper_source,
    load_autonomy_policy,
    load_compile_artifact,
    record_human_approval,
    run_isolated_stage,
    set_autonomy_policy,
    submit_compile_codegen,
    submit_compile_plan,
    verify_approval_active,
    verify_persisted_receipt,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _setup_v2_project_with_spec_locked_claim(tmp_path: Path, project_id: str = "proj-auto") -> str:
    draft = ingest_paper_source(
        {
            "url": "https://arxiv.org/abs/2612.99999",
            "title": "Autonomous Sandbox Paper",
            "text": "Section 2: y = 2 * x",
        },
        project_id=project_id,
    )
    store = ResearchMapStore(tmp_path)
    store.create_project(draft)
    store.upgrade_project_to_v2(project_id, "algo.deterministic")
    claim_id = "claim_scale_law"
    store.put_fidelity(
        project_id,
        claim_id,
        {
            "math_anchors": [
                {
                    "id": "eq-1",
                    "kind": "equation",
                    "raw_tex": "y = 2x",
                    "normalized_text": "y = 2 * x",
                    "math_fidelity": "tex_verbatim",
                    "evidence_ids": ["ev-1"],
                    "unparsed_manual": False,
                }
            ],
            "evidence_spans": [
                {
                    "id": "ev-1",
                    "source_id": "arXiv:2612.99999",
                    "section": "Section 2",
                    "page": 1,
                    "quote": "y = 2 * x",
                    "quote_sha256": sha256(b"y = 2 * x").hexdigest(),
                }
            ],
            "hyperparameters": {
                "entries": [
                    {
                        "name": "scale",
                        "value": 2,
                        "provenance": "paper_explicit",
                        "material": True,
                        "source_evidence_ids": ["ev-1"],
                        "notes": "exact factor",
                    }
                ]
            },
            "assumptions": {
                "entries": [
                    {
                        "id": "asm-1",
                        "statement": "x is finite",
                        "status": "supported",
                        "material": True,
                        "evidence_ids": ["ev-1"],
                    }
                ]
            },
        },
    )
    return claim_id


def _lib_script() -> str:
    return (
        "def double_val(x: float) -> float:\n"
        "    return 2.0 * x\n"
    )


def _alias_unittest_suite(module_alias: str = "scale_op") -> str:
    return (
        "import unittest\n"
        f"from {module_alias} import double_val\n\n"
        "class TestScaleOp(unittest.TestCase):\n"
        "    def test_zero(self):\n"
        "        self.assertEqual(double_val(0.0), 0.0)\n"
        "    def test_positive(self):\n"
        "        self.assertEqual(double_val(3.5), 7.0)\n\n"
        "def test_negative_top_level():\n"
        "    assert double_val(-2.0) == -4.0\n"
    )


def test_default_manual_blocks_and_policy_guards_fail_closed(tmp_path: Path) -> None:
    default_pol = load_autonomy_policy(tmp_path)
    assert default_pol["mode"] == "manual"
    assert default_pol["active"] is False
    assert "broker_signature" not in default_pol

    submit_compile_plan(tmp_path, "p1", {"artifact_id": "a1", "claim_ids": ["c1"]})
    submit_compile_codegen(
        tmp_path, "p1", "a1", {"script_text": _lib_script(), "test_text": _alias_unittest_suite()}
    )
    with pytest.raises(PermissionError, match="unapproved_bundle"):
        SandboxedResearchRunner(tmp_path).execute_verified_artifact("p1", "a1")

    with pytest.raises(PermissionError):
        set_autonomy_policy(tmp_path, "sandbox_auto", "human", via_mcp=True)
    for bad_actor in ("", "agent", "mcp", "mcp:claude", "auto", "system", "bot:x"):
        with pytest.raises(PermissionError):
            set_autonomy_policy(tmp_path, "sandbox_auto", bad_actor)
    with pytest.raises(PermissionError):
        set_autonomy_policy(tmp_path, "sandbox_auto", "human", allow_network=True)
    with pytest.raises(ValueError):
        set_autonomy_policy(tmp_path, "sandbox_auto", "human", max_timeout_s=0.1)
    with pytest.raises(ValueError):
        set_autonomy_policy(tmp_path, "sandbox_auto", "human", max_timeout_s=999.0)
    with pytest.raises(ValueError):
        set_autonomy_policy(tmp_path, "sandbox_auto", "human", max_output_bytes=128)

    # Tampered policy file on disk must fail closed to manual.
    set_autonomy_policy(tmp_path, "sandbox_auto", "desktop-user")
    pol_path = tmp_path / "research_map" / "_autonomy_policy.json"
    tampered = json.loads(pol_path.read_text(encoding="utf-8"))
    tampered["max_timeout_s"] = 120.0
    pol_path.write_text(json.dumps(tampered), encoding="utf-8")
    loaded = load_autonomy_policy(tmp_path)
    assert loaded["mode"] == "manual"
    assert loaded["active"] is False
    assert loaded["reason_code"] == "invalid_or_tampered_policy"
    with pytest.raises(PermissionError):
        SandboxedResearchRunner(tmp_path).execute_verified_artifact("p1", "a1")


def test_sandbox_auto_runs_alias_tests_signs_receipt_promotes_claim_and_overwrites_skill(
    tmp_path: Path,
) -> None:
    claim_id = _setup_v2_project_with_spec_locked_claim(tmp_path, "proj-auto")
    store = ResearchMapStore(tmp_path)
    assert store.get_fidelity("proj-auto", claim_id)["ref"]["ui_state"] == "SPEC_LOCKED"

    submit_compile_plan(
        tmp_path,
        "proj-auto",
        {
            "artifact_id": "scale-op-v2",
            "claim_ids": [claim_id],
            "contract_payload": {"claim_id": claim_id, "profile": "algo.deterministic"},
            "verification_plan_payload": {"checks": ["Verify double_val"]},
        },
    )
    submit_compile_codegen(
        tmp_path,
        "proj-auto",
        "scale-op-v2",
        {
            "script_text": _lib_script(),
            "test_text": _alias_unittest_suite("scale_op"),
            "symbol_bindings": [{"symbol": "y", "function_name": "double_val"}],
        },
    )

    pol = set_autonomy_policy(tmp_path, "sandbox_auto", "desktop-user")
    assert pol["active"] is True
    assert "broker_signature" not in pol

    res = SandboxedResearchRunner(tmp_path).execute_verified_artifact("proj-auto", "scale-op-v2")
    assert res["verified"] is True, res
    assert res["approval_mode"] == "workspace_sandbox_auto"
    assert res["sandbox_audit"]["network_allowed"] is False
    assert res["test_summary"]["tests_run"] == 3
    assert res["test_summary"]["passed"] == 3
    assert res["test_summary"]["failures"] == 0
    assert res["test_summary"]["errors"] == 0
    assert verify_persisted_receipt(tmp_path, res["receipt"]) is True
    assert res["promoted_claims"] == [claim_id]
    assert store.get_fidelity("proj-auto", claim_id)["ref"]["ui_state"] == "VERIFIED"

    # Temporary harness & module files must be cleaned up after Run 2.
    compile_dir = tmp_path / "research_map" / "proj-auto.compile"
    assert not list(compile_dir.glob("_sandbox_test_harness_*.py"))
    assert not (compile_dir / "scale_op_v2.py").exists()
    assert not (compile_dir / "test_scale_op_v2.py").exists()

    # Skill export refuses overwrite by default, succeeds with overwrite=True and shows VERIFIED.
    out_dir = tmp_path / "skill_out"
    export_paper2skill(tmp_path, "proj-auto", out_dir)
    with pytest.raises(ValueError, match="Skill files already exist"):
        export_paper2skill(tmp_path, "proj-auto", out_dir)
    export_paper2skill(tmp_path, "proj-auto", out_dir, overwrite=True)
    skill_md = (out_dir / "SKILL.md").read_text(encoding="utf-8")
    assert "VERIFIED · verified_with_broker_receipt" in skill_md
    assert "tested_against_spec" in skill_md
    assert "4/4 checks passed" in skill_md


def test_failing_unit_test_and_empty_checks_fail_closed(tmp_path: Path) -> None:
    claim_id = _setup_v2_project_with_spec_locked_claim(tmp_path, "proj-fail")
    set_autonomy_policy(tmp_path, "sandbox_auto", "desktop-user")

    submit_compile_plan(tmp_path, "proj-fail", {"artifact_id": "bad-op", "claim_ids": [claim_id]})
    submit_compile_codegen(
        tmp_path,
        "proj-fail",
        "bad-op",
        {
            "script_text": _lib_script(),
            "test_text": (
                "import unittest\n"
                "from bad_op import double_val\n"
                "class T(unittest.TestCase):\n"
                "    def test_wrong(self):\n"
                "        self.assertEqual(double_val(2), 999)\n"
            ),
        },
    )
    res_fail = SandboxedResearchRunner(tmp_path).execute_verified_artifact("proj-fail", "bad-op")
    assert res_fail["verified"] is False
    assert res_fail["receipt"] is None
    assert res_fail["test_summary"]["failures"] == 1
    assert res_fail["promoted_claims"] == []
    assert ResearchMapStore(tmp_path).get_fidelity("proj-fail", claim_id)["ref"]["ui_state"] == "SPEC_LOCKED"

    # Empty required_checks + bare `assert True` (0 discovered tests) must fail closed.
    submit_compile_plan(tmp_path, "proj-fail", {"artifact_id": "empty-op", "claim_ids": [claim_id]})
    submit_compile_codegen(
        tmp_path,
        "proj-fail",
        "empty-op",
        {"script_text": _lib_script(), "test_text": "assert True\n"},
    )
    res_empty = SandboxedResearchRunner(tmp_path).execute_verified_artifact("proj-fail", "empty-op")
    assert res_empty["verified"] is False
    assert res_empty["reason_code"] == "missing_required_checks_or_tests"
    assert res_empty["receipt"] is None


def test_revoking_policy_invalidates_policy_approval_but_keeps_human_approval(tmp_path: Path) -> None:
    plan = VerificationPlan(profile="algo.deterministic", required_checks=("golden",)).to_dict()
    script = "import json\nprint(json.dumps({'checks': {'golden': 'passed'}}))\n"
    submit_compile_plan(tmp_path, "proj-rev", {"artifact_id": "pol-art", "verification_plan_payload": plan})
    submit_compile_codegen(tmp_path, "proj-rev", "pol-art", {"script_text": script, "test_text": ""})
    submit_compile_plan(tmp_path, "proj-rev", {"artifact_id": "hum-art", "verification_plan_payload": plan})
    hum = submit_compile_codegen(tmp_path, "proj-rev", "hum-art", {"script_text": script, "test_text": ""})

    set_autonomy_policy(tmp_path, "sandbox_auto", "desktop-user")
    SandboxedResearchRunner(tmp_path).execute_verified_artifact("proj-rev", "pol-art")
    record_human_approval(tmp_path, "proj-rev", "hum-art", hum["bundle_sha256"], "desktop-user")

    # Revoke back to manual.
    set_autonomy_policy(tmp_path, "manual", "desktop-user")
    pol_art = load_compile_artifact(tmp_path, "proj-rev", "pol-art")
    hum_art = load_compile_artifact(tmp_path, "proj-rev", "hum-art")
    assert verify_approval_active(tmp_path, pol_art) == (False, "policy_revoked")
    assert verify_approval_active(tmp_path, hum_art) == (True, "ok")


def test_paper_pipeline_sandbox_auto_respects_external_and_cost_gates(tmp_path: Path) -> None:
    budget_zero = {"max_runtime_seconds": 10, "max_output_bytes": 65536, "max_cost_usd": 0}
    script = 'print(\'{"checks":{"golden":"passed"},"metric":0.8}\')'

    extract_method_stage(
        tmp_path,
        "p-pipe",
        pipeline_id="zero-cost",
        paper_id="paper-1",
        paper_title="Zero Cost Offline",
        claims=[{"id": "c1", "statement": "metric 0.8"}],
        target_metric="accuracy",
        script_text=script,
        budget_limit=budget_zero,
    )
    # Default manual mode blocks.
    with pytest.raises(PaperPipelineError) as exc_info:
        run_isolated_stage(tmp_path, "p-pipe", "zero-cost")
    assert exc_info.value.code == "stage_violation"

    # Enable sandbox_auto -> zero-cost internal script runs cleanly end-to-end.
    set_autonomy_policy(tmp_path, "sandbox_auto", "desktop-user")
    ran = run_isolated_stage(tmp_path, "p-pipe", "zero-cost")
    assert ran["state"] == "ran_isolated"
    assert ran["approval"]["approval_mode"] == "workspace_sandbox_auto"
    assert ran["isolated_run"]["verified"] is True

    # Non-zero cost budget stays blocked even under sandbox_auto.
    extract_method_stage(
        tmp_path,
        "p-pipe",
        pipeline_id="paid-op",
        paper_id="paper-2",
        paper_title="Paid Run",
        claims=[{"id": "c2", "statement": "costly"}],
        target_metric="accuracy",
        script_text=script,
        budget_limit={"max_runtime_seconds": 10, "max_output_bytes": 65536, "max_cost_usd": 5},
    )
    with pytest.raises(PaperPipelineError) as exc_paid:
        run_isolated_stage(tmp_path, "p-pipe", "paid-op")
    assert exc_paid.value.code == "stage_violation"

    # External code stays blocked even under sandbox_auto.
    extract_method_stage(
        tmp_path,
        "p-pipe",
        pipeline_id="ext-op",
        paper_id="paper-3",
        paper_title="External Code",
        claims=[{"id": "c3", "statement": "external"}],
        target_metric="accuracy",
        script_text=script,
        budget_limit=budget_zero,
        has_external_code=True,
    )
    with pytest.raises(PaperPipelineError) as exc_ext:
        run_isolated_stage(tmp_path, "p-pipe", "ext-op")
    assert exc_ext.value.code == "stage_violation"


def test_cli_autonomy_verify_and_skill_overwrite_round_trip(tmp_path: Path) -> None:
    claim_id = _setup_v2_project_with_spec_locked_claim(tmp_path, "proj-cli")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")

    def cli(*args: str) -> dict:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from dataforge_workbench.cli.main import main; raise SystemExit(main(sys.argv[1:]))",
                "research-map",
                *args,
                "--workspace",
                str(tmp_path),
                "--json",
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return json.loads(proc.stdout)

    assert cli("autonomy-get")["mode"] == "manual"
    set_res = cli("autonomy-set", "--mode", "sandbox_auto", "--actor", "lead-human", "--max-timeout-s", "40")
    assert set_res["active"] is True
    assert set_res["max_timeout_s"] == 40.0

    cli("compile-plan", "proj-cli", "--payload", json.dumps({"artifact_id": "cli-op", "claim_ids": [claim_id]}))
    cli(
        "compile-codegen",
        "proj-cli",
        "--artifact-id",
        "cli-op",
        "--payload",
        json.dumps({"script_text": _lib_script(), "test_text": _alias_unittest_suite("cli_op")}),
    )
    vr = cli("verify-run", "proj-cli", "--artifact-id", "cli-op", "--timeout-s", "20")
    assert vr["verified"] is True
    assert vr["test_summary"]["tests_run"] == 3
    assert vr["promoted_claims"] == [claim_id]

    out_dir = tmp_path / "cli-skill"
    cli("skill-export", "proj-cli", "--out-dir", str(out_dir))
    cli("skill-export", "proj-cli", "--out-dir", str(out_dir), "--overwrite")
    assert "VERIFIED · verified_with_broker_receipt" in (out_dir / "SKILL.md").read_text(encoding="utf-8")
