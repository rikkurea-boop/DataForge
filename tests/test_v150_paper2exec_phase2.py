"""Phase 2 offline contracts."""

import json
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import pytest

from dataforge_workbench import research_map as rm
from dataforge_workbench.cli.main import main
from dataforge_workbench.research_map.exact_oracle import LOSS, SOFTMAX
from dataforge_workbench.research_map.m2n2_sim import (
    DOC_CANDIDATES,
    LEGACY,
    PAPER,
    SHARED,
)

UNIT = {
    "id": "rule",
    "label": "Rule",
    "choices": ["uniform", "highest_score"],
    "default_choice": "uniform",
}
EQ = {
    "anchor": [0, 0],
    "candidates": {"B": [1, 0], "C": [1, 1]},
    "capacity": [2, 1],
    "eps": 0,
    "alpha": 1,
    "zero_weight_policy": "error",
}


@pytest.fixture
def project(tmp_path):
    return rm.ResearchMapStore(tmp_path).create_project(rm.m2n2_example())


def test_all_matrices():
    assert rm.verify_m2n2_exhaustive_3x3() == {
        "total_cases": 512,
        "defined_cases": 511,
        "legacy_vs_shared_mismatches": 360,
        "c_match_false_positives": 36,
        "property_failures": 0,
    }


def test_document_and_legacy():
    assert rm.evaluate_ir_exact(rm.ScoringIR(SHARED))["probabilities"] == {
        "B": Fraction(1, 6),
        "C": Fraction(2, 3),
        "D": Fraction(1, 6),
    }
    assert rm.evaluate_ir_exact(rm.ScoringIR(LEGACY, {"candidates": DOC_CANDIDATES}))[
        "probabilities"
    ]["C"] == Fraction(3, 5)
    assert (
        rm.evaluate_ir_float64(rm.ScoringIR(LEGACY))["probabilities"]
        == rm.simulate_m2n2()["probabilities"]
    )


def test_equation_domains_and_policy():
    def compute(**patch):
        return rm.evaluate_ir_exact(rm.ScoringIR(PAPER, EQ | patch))

    assert compute()["weights"] == {"B": 1, "C": 2}
    assert compute(alpha=2)["weights"]["B"] == Fraction(1, 2)
    assert compute(domain="continuous", anchor=[0.5, 0], eps=0.5)["weights"][
        "B"
    ] == Fraction(1, 3)
    for key in (LEGACY, SHARED, PAPER):
        with pytest.raises(ValueError):
            rm.evaluate_ir_exact(
                rm.ScoringIR(
                    key,
                    (EQ if key == PAPER else {"anchor": [0, 0]})
                    | {"candidates": {"B": [0.5, 1]}},
                )
            )
    for patch in (
        {"capacity": [1]},
        {"eps": -1},
        {"zero_weight_policy": "skip"},
        {"anchor": [1, 1]},
    ):
        with pytest.raises(ValueError):
            compute(**patch)
    assert compute(anchor=[1, 1], zero_weight_policy="uniform")[
        "probabilities"
    ] == dict.fromkeys("BC", Fraction(1, 2))
    assert (
        compute(anchor=[1, 1], zero_weight_policy="select_none")["probabilities"]
        is None
    )


def test_parity_and_metamorphic_checks():
    soft = rm.ScoringIR(
        SOFTMAX, {"logits": {"a": 10000, "b": 9999}, "temperature": 0.5}
    )
    loss = rm.ScoringIR(
        LOSS, {"losses": [0.25, 1], "group_sizes": [1, 2], "reduction": "micro"}
    )
    for ir in (
        rm.ScoringIR(LEGACY),
        rm.ScoringIR(SHARED),
        rm.ScoringIR(PAPER, EQ),
        soft,
        loss,
    ):
        report = rm.compare_exact_vs_float64(ir)
        assert (
            report["within_tolerance"]
            and report["ulp_delta"] <= 2
            and report["max_abs_error"] < 1e-12
        )
    assert rm.check_positive_scale_invariance(soft)
    assert rm.check_candidate_permutation_invariance(soft)
    assert rm.check_simplex_sum(rm.evaluate_ir_exact(soft)["probabilities"])
    assert rm.evaluate_ir_exact(loss) == {
        "macro": Fraction(5, 8),
        "micro": Fraction(3, 4),
        "loss": Fraction(3, 4),
    }
    with pytest.raises(ValueError):
        rm.evaluate_ir_exact(rm.ScoringIR(SOFTMAX, {"logits": [1], "temperature": 0}))


def test_decisions_and_budget(tmp_path, project):
    assert rm.safe_eval_constraint("not (x - 2 < 0) and x*2+1 in [5,7]", {"x": 2})
    for bad in (
        "__import__('os')",
        "x.real",
        "x[0]",
        "True or f()",
        "lambda: 1",
        "[i for i in x]",
        "unknown",
        "'x'*100000000",
    ):
        with pytest.raises(ValueError):
            rm.safe_eval_constraint(bad, {"x": 1})
    unit = rm.DecisionUnit(**UNIT, constraints=["rule != 'highest_score'"])
    with pytest.raises(ValueError):
        rm.validate_decision_selection([unit], {"rule": "highest_score"})
    rm.upsert_decision(tmp_path, project["id"], UNIT)
    for name in ("first", "second"):
        if name == "first":
            saved = rm.create_lazy_branch(
                tmp_path, project["id"], {}, branch_id=name, max_materialized_branches=1
            )
            assert saved["branches"][name]["parameters"]["rule"] == "uniform"
        else:
            with pytest.raises(ValueError, match="budget"):
                rm.create_lazy_branch(
                    tmp_path,
                    project["id"],
                    {},
                    branch_id=name,
                    max_materialized_branches=1,
                )


def test_skill(tmp_path, project):
    project["map"]["sources"][0].update(
        notes=".secrets", url=".secrets", title=".secrets"
    )
    bundle = rm.build_paper2skill_bundle(project)
    assert ".secrets" not in "".join(bundle.values())
    assert "dforge mcp --profile paper2exec" in bundle["SKILL.md"]
    assert json.loads(bundle["paper2skill.manifest.json"])["broker_receipt_required"]
    out = tmp_path / "export"
    rm.export_paper2skill(tmp_path, project["id"], out)
    rm.export_paper2skill(tmp_path, project["id"], tmp_path / "again")
    for name in bundle:
        assert (out / name).read_bytes() == (tmp_path / "again" / name).read_bytes()
    link = tmp_path / "link"
    link.symlink_to(out, target_is_directory=True)
    for path in (
        out,
        link / "child",
        tmp_path / ".." / "escape",
        tmp_path / ".secrets",
    ):
        with pytest.raises(ValueError):
            rm.export_paper2skill(tmp_path, project["id"], path)


def test_sessions_and_proposals(tmp_path, project):
    pid = project["id"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        sessions = list(
            pool.map(
                lambda name: rm.register_session(tmp_path, name, "cli", pid), "abcd"
            )
        )
    sid = sessions[0]["session_id"]
    assert len(rm.list_sessions(tmp_path)) == 4
    assert (
        rm.heartbeat_session(tmp_path, sid, current_action="review")["current_action"]
        == "review"
    )
    assert all(s["stale"] for s in rm.list_sessions(tmp_path, 0))
    assert not any(s["stale"] for s in rm.list_sessions(tmp_path))
    # Default idle threshold is 30 minutes (1800s): 10m old is active, 31m old is stale.
    sessions_path = rm.ResearchMapStore(tmp_path)._path("_sessions")
    raw_sessions = json.loads(sessions_path.read_text(encoding="utf-8"))
    import time
    now = time.time()
    raw_sessions[sid]["last_heartbeat"] = now - 600
    sessions_path.write_text(json.dumps(raw_sessions), encoding="utf-8")
    listed = {s["session_id"]: s for s in rm.list_sessions(tmp_path)}
    assert listed[sid]["stale"] is False
    raw_sessions[sid]["last_heartbeat"] = now - 1860
    sessions_path.write_text(json.dumps(raw_sessions), encoding="utf-8")
    listed = {s["session_id"]: s for s in rm.list_sessions(tmp_path)}
    assert listed[sid]["stale"] is True
    with pytest.raises(ValueError):
        rm.validate_independent_audit("worker", "Worker")
    assert rm.validate_independent_audit("worker", "worker", True)["warning"]
    assert not rm.validate_independent_audit("worker", "auditor")["warning"]
    payload = {"target": "mate-selection", "note": "Check assumptions"}
    first = rm.propose_revision(tmp_path, pid, 1, payload)
    with pytest.raises(rm.RevisionConflictError):
        rm.propose_revision(tmp_path, pid, 1, payload)
    second = rm.propose_revision(tmp_path, pid, 2, payload)
    assert rm.ResearchMapStore(tmp_path).load_project(pid)["revision_log"] == [
        first,
        second,
    ]


def test_declarative():
    for widget in (
        {"type": "iframe"},
        {"type": "table", "options": [{"onclick": "x"}]},
        {"type": "table", "html": "x"},
        {"type": "table", "label": "<script>"},
        {"type": "table", "code": "x"},
    ):
        with pytest.raises(ValueError):
            rm.SimulationSpec(SHARED, widgets=[widget])
    with pytest.raises(ValueError):
        rm.run_declarative_simulation({"algorithm_id": "unregistered"}, {})
    spec = rm.SimulationSpec(
        SHARED,
        widgets=["table"],
        prediction_prompt="Most likely?",
        symbol_code_map={"s": "scores"},
    )
    result = rm.run_declarative_simulation(spec, {"prediction": "C"})
    assert (
        result["tables"] and result["chart_series"] and result["prediction"]["matches"]
    )
    assert result["symbol_code_map"] == spec.symbol_code_map
    assert rm.run_declarative_simulation(spec, {})["prediction"]["matches"] is None


def test_cli(tmp_path, capsys):
    def cli(*args, error=False):
        rc = main(["research-map", *args, "--workspace", str(tmp_path), "--json"])
        result = json.loads(capsys.readouterr().out)
        assert rc == (2 if error else 0), result
        return result

    pid = cli("init", "m2n2")["id"]
    assert cli("skill-export", pid, "--out-dir", str(tmp_path / "skill"))["files"]
    sid = cli("session-register", "--agent-name", "worker", "--project-id", pid)[
        "session_id"
    ]
    cli("session-heartbeat", sid, "--action", "reading")
    assert cli("session-list")["sessions"][0]["current_action"] == "reading"
    path = tmp_path / "unit.json"
    path.write_text(json.dumps(UNIT), encoding="utf-8")
    assert cli("decision-upsert", pid, "--payload", str(path))["revision"] == 2
    assert cli("simulate", pid, "--algorithm-id", SHARED, "--params", "{}")[
        "probabilities"
    ]["C"] == pytest.approx(2 / 3)
    assert cli("simulate", pid, "--algorithm-id", PAPER, "--params", "{}", error=True)[
        "error"
    ]
    report = cli("oracle-verify", "--suite", "all")
    assert (
        report["m2n2_3x3"]["defined_cases"] == 511
        and report["non_m2n2"][LOSS]["diverges"]
    )
    args = (
        "revision-propose",
        pid,
        "--expected-revision",
        "2",
        "--payload",
        '{"target":"mate-selection"}',
    )
    assert cli(*args)["revision"] == 3
    assert "revision" in cli(*args, error=True)["error"]


def test_v2_export_skips_receipt_checks(tmp_path, project, monkeypatch):
    store = rm.ResearchMapStore(tmp_path)
    store.upgrade_project_to_v2(project["id"], "eval.benchmark")

    def forbidden(*args, **kwargs):
        pytest.fail("Export attempted a full project load")

    monkeypatch.setattr(rm.ResearchMapStore, "load_project", forbidden)
    out = tmp_path / "passive"
    rm.export_paper2skill(tmp_path, project["id"], out)
    manifest = json.loads(
        (out / "paper2skill.manifest.json").read_text(encoding="utf-8")
    )
    assert "## Mathematical Verification & Invariants" in (out / "SKILL.md").read_text()
    assert manifest["math_verification"]["status"] == "not_recorded"
    assert manifest["profile"] == "eval.benchmark"
    assert manifest["citations"][0]["section"] == "3.3"
    assert manifest["auto_execute"] is False


def test_v2_export_includes_equations_decisions_and_reference_code(tmp_path, project, monkeypatch):
    store = rm.ResearchMapStore(tmp_path)
    pid = project["id"]
    store.upgrade_project_to_v2(pid, "algo.deterministic")
    rm.upsert_decision(
        tmp_path,
        pid,
        {
            "id": "fusion_strategy",
            "label": "Fusion Strategy",
            "choices": ["weighted_ensemble", "rrf"],
            "default_choice": "weighted_ensemble",
            "rationale": "Aggregate multi-branch scores.",
        },
    )
    fid_dir = store._path(pid, ".fidelity")
    fid_dir.mkdir(parents=True, exist_ok=True)
    (fid_dir / "claim-eq.json").write_text(
        json.dumps(
            {
                "claim_id": "claim-eq",
                "math_anchors": [
                    {
                        "id": "eq-1",
                        "raw_tex": "\\lambda = \\frac{e^{s}}{\\sum e^{s}}",
                        "normalized_text": "lambda = exp(s) / sum exp(s)",
                        "evidence_ids": ["ev-1"],
                    }
                ],
                "evidence_spans": [
                    {"id": "ev-1", "source_id": "arxiv-demo", "section": "4.2", "page": 9}
                ],
                "hyperparameters": {
                    "entries": [
                        {
                            "name": "a",
                            "value": 0.5,
                            "provenance": "inferred_default",
                            "material": True,
                            "notes": "Not fixed in paper; .secrets should be stripped",
                        }
                    ]
                },
                "assumptions": {
                    "entries": [{"statement": "Finite scores", "status": "supported"}]
                },
                "discrepancies": {
                    "entries": [
                        {
                            "topic": "Symbol typo",
                            "paper_claim": "Uses alpha",
                            "repo_behavior": "Uses a",
                            "resolution": "unresolved",
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    comp_dir = store._path(pid, ".compile")
    comp_dir.mkdir(parents=True, exist_ok=True)
    (comp_dir / "router.json").write_text(
        json.dumps(
            {
                "artifact_id": "router",
                "state": "verified",
                "bundle_sha256": "abc123",
                "verification_receipt_id": "vr-router-r1",
                "plan": {"summary": "Pure-stdlib router operator."},
                "analysis": {"mappings": {"lambda": "softmax_weights"}},
                "contract_payload": {"invariants": ["sum(weights) == 1.0"]},
                "verification_plan_payload": {"required_checks": ["unit_assertions"]},
                "script_text": "def softmax_weights(xs):\n    return xs\n",
                "test_text": "def test_ok():\n    assert True\n",
            }
        ),
        encoding="utf-8",
    )

    from dataforge_workbench.research_map import formal_gate as gate

    monkeypatch.setattr(gate, "detect_formal_runtimes", lambda: {"sympy": {"available": True}})
    verifier = gate.verify_sympy_obligation

    def simulated_solver(*args, **kwargs):
        assert kwargs["opt_in"] is True
        return verifier(*args, **kwargs, worker_runner=lambda _: {"status": "proved"})

    monkeypatch.setattr(gate, "verify_sympy_obligation", simulated_solver)
    audit = gate.run_background_math_audit(
        tmp_path, pid,
        artifact={"formal_obligations": [{
            "engine": "sympy", "claim_id": "c1", "invariant_id": "identity",
            "theorem_name": "commute", "evidence_ids": ["e1"],
            "lhs_expr": "x+1", "rhs_expr": "1+x",
        }]},
        parsed_output={"math_checks": [{"math_ir": {
            "algorithm_id": "weighted_loss_aggregation.v1",
            "params": {"losses": [1, 2], "group_sizes": [2, 3]},
        }}]},
    )
    assert audit["tier"] == "formal_proved"
    assert audit["formal_receipts_count"] == 1
    proof, = gate.list_proof_receipts(tmp_path, pid)
    assert gate.verify_proof_receipt_integrity(tmp_path, proof)["broker_signature_valid"]
    receipts = store._path(pid, ".fidelity") / "receipts"
    receipts.mkdir(exist_ok=True)
    (receipts / "vr-router-r1.json").write_text(json.dumps({
        "id": "vr-router-r1", "math_verification": audit,
    }))

    def forbidden(*args, **kwargs):
        pytest.fail("Export attempted a full project load")

    monkeypatch.setattr(rm.ResearchMapStore, "load_project", forbidden)
    monkeypatch.setattr(gate, "detect_formal_runtimes", forbidden)
    out = tmp_path / "rich_skill"
    result = rm.export_paper2skill(tmp_path, pid, out)
    skill_md = (out / "SKILL.md").read_text(encoding="utf-8")
    assert "Mathematical Principles & Equations" in skill_md
    assert "\\lambda = \\frac{e^{s}}{\\sum e^{s}}" in skill_md
    assert "inferred_default" in skill_md
    assert "Symbol typo" in skill_md
    assert "Fusion Strategy" in skill_md
    assert "`lambda` → `softmax_weights`" in skill_md
    assert "sum(weights) == 1.0" in skill_md
    assert "Agent Application Playbook" in skill_md
    assert ".secrets" not in skill_md
    assert (out / "references" / "router.py").is_file()
    assert (out / "references" / "test_router.py").is_file()
    assert "vr-router-r1" in (out / "references" / "router.py").read_text(encoding="utf-8")
    assert "references/router.py" in result["files"]
    manifest = json.loads((out / "paper2skill.manifest.json").read_text(encoding="utf-8"))
    math = manifest["math_verification"]
    assert math["tier"] == "formal_proved"
    assert math["exact_oracle_checks"][0]["within_tolerance"]
    assert math["formal_receipts_count"] == 1
    assert proof["broker_signature"]["key_id"] in skill_md
    assert "EXACT_RATIONAL" in skill_md
    assert manifest["claims_count"] == 2
    assert manifest["decisions_count"] == 1
    assert manifest["artifacts"][0]["reference_file"] == "references/router.py"


def test_fractional_competition_and_generic_routing():
    params = EQ | {"alpha": 0.5}
    assert rm.compare_exact_vs_float64(rm.ScoringIR(PAPER, params))["within_tolerance"]
    assert (
        rm.run_declarative_simulation(
            rm.SimulationSpec(PAPER, origin="paper_method"), params
        )["origin"]
        == "user_variant"
    )
    ir = rm.ScoringIR(SOFTMAX, {"logits": [-9999, 10000, 10000], "temperature": 1})
    assert rm.check_candidate_permutation_invariance(ir)
    assert rm.check_positive_scale_invariance(ir)
    assert rm.check_dominance(ir)
    assert rm.evaluate_ir_float64(ir)["probabilities"] == {"0": 0, "1": 0.5, "2": 0.5}
    result = rm.run_declarative_simulation(
        {"algorithm_id": LOSS},
        {"losses": [1, 3], "group_sizes": [1, 3], "reduction": "micro"},
    )
    assert result["symbol_code_map"]["n_i"] == "group_sizes"
    assert result["loss"] == 2.5 and result["macro"] == 2


def test_store_and_cli_branch_enforce_decision_constraints(tmp_path, capsys):
    store = rm.ResearchMapStore(tmp_path)
    proj = store.create_project(rm.no_code_example())
    pid = proj["id"]
    rm.upsert_decision(
        tmp_path,
        pid,
        {
            "id": "loop_count",
            "label": "Loop count",
            "choices": [1, 2, 4],
            "default_choice": 2,
        },
    )
    rm.upsert_decision(
        tmp_path,
        pid,
        {
            "id": "kv_cache_policy",
            "label": "KV cache policy",
            "choices": ["last_loop", "per_loop"],
            "default_choice": "last_loop",
        },
    )
    rm.upsert_decision(
        tmp_path,
        pid,
        {
            "id": "self_speculative",
            "label": "Self-speculative decoding",
            "choices": [False, True],
            "default_choice": False,
            "constraints": [
                "(not self_speculative) or (loop_count == 4 and kv_cache_policy == 'per_loop')"
            ],
        },
    )

    with pytest.raises(ValueError, match="Invalid selection for self_speculative"):
        store.create_branch(
            pid,
            "main",
            "invalid-spec-k2",
            "Invalid",
            {"loop_count": 2, "kv_cache_policy": "last_loop", "self_speculative": True},
        )
    assert "invalid-spec-k2" not in store.load_project(pid)["branches"]

    rc = main(
        [
            "research-map",
            "branch",
            pid,
            "--workspace",
            str(tmp_path),
            "--parent",
            "main",
            "--branch-id",
            "cli-invalid",
            "--name",
            "Invalid CLI",
            "--params",
            json.dumps(
                {"loop_count": 2, "kv_cache_policy": "last_loop", "self_speculative": True}
            ),
            "--json",
        ]
    )
    err_payload = json.loads(capsys.readouterr().out)
    assert rc == 2
    assert "Invalid selection for self_speculative" in err_payload["error"]
    assert "cli-invalid" not in store.load_project(pid)["branches"]

    valid = store.create_branch(
        pid,
        "main",
        "valid-spec-k4",
        "Valid k4",
        {"loop_count": 4, "kv_cache_policy": "per_loop", "self_speculative": True},
    )
    assert "valid-spec-k4" in valid["branches"]

    # Inherited constraint check: overriding only loop_count from valid-spec-k4 must fail.
    with pytest.raises(ValueError, match="Invalid selection for self_speculative"):
        store.create_branch(
            pid,
            "valid-spec-k4",
            "inherited-invalid",
            "Inherited invalid",
            {"loop_count": 2},
        )
    assert "inherited-invalid" not in store.load_project(pid)["branches"]


def test_paper2skill_reference_test_imports_run_standalone(tmp_path, project):
    import subprocess
    import sys

    store = rm.ResearchMapStore(tmp_path)
    pid = project["id"]
    store.upgrade_project_to_v2(pid, "algo.deterministic")

    comp_dir = store._path(pid, ".compile")
    comp_dir.mkdir(parents=True, exist_ok=True)
    (comp_dir / "dory2-multisource-deploy-v2.json").write_text(
        json.dumps(
            {
                "artifact_id": "dory2-multisource-deploy-v2",
                "state": "awaiting_approval",
                "bundle_sha256": "deadbeef",
                "plan": {"goal": "Combine arXiv math."},
                "script_text": (
                    "def effective_depth(k: int) -> int:\n"
                    "    return 28 + 24 * k\n"
                ),
                "test_text": (
                    '"""Aliased import test."""\n'
                    "from __future__ import annotations\n\n"
                    "from dory2_multisource_deploy import effective_depth\n\n"
                    "def test_depth():\n"
                    "    assert effective_depth(2) == 76\n"
                ),
            }
        ),
        encoding="utf-8",
    )
    (comp_dir / "modular-rag-router.json").write_text(
        json.dumps(
            {
                "artifact_id": "modular-rag-router",
                "state": "verified",
                "bundle_sha256": "cafebabe",
                "plan": {"summary": "Hybrid router."},
                "script_text": (
                    "def rrf_score(rank: int) -> float:\n"
                    "    return 1.0 / (60 + rank)\n"
                ),
                "test_text": (
                    "from modular_rag_router import rrf_score\n\n"
                    "def test_rrf():\n"
                    "    assert rrf_score(0) > 0\n"
                ),
            }
        ),
        encoding="utf-8",
    )

    out = tmp_path / "exported_skill"
    result = rm.export_paper2skill(tmp_path, pid, out)
    assert "references/dory2_multisource_deploy_v2.py" in result["files"]
    assert "references/test_dory2_multisource_deploy_v2.py" in result["files"]
    assert "references/modular_rag_router.py" in result["files"]
    assert "references/test_modular_rag_router.py" in result["files"]

    for test_name in (
        "test_dory2_multisource_deploy_v2.py",
        "test_modular_rag_router.py",
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(out / "references" / test_name)],
            cwd=tmp_path,
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{test_name} failed:\n{proc.stdout}\n{proc.stderr}"


def test_paper2skill_scalar_decisions_and_goal_and_description(tmp_path, project):
    long_title = (
        "Dory2.0 4B: A Looped Language Model That Teaches Itself "
        "With Multi-Source Evidence Contracts and Benchmarks (arXiv:2612.47240)"
    )
    project["map"]["title"] = long_title
    project["decisions"] = {
        "loop_count": {
            "id": "loop_count",
            "label": "Inference loop count (k) per token",
            "default_choice": 2,
            "choices": [1, 2, 3, 4],
            "rationale": "Sweet spot.",
        },
        "self_speculative": {
            "id": "self_speculative",
            "label": "Enable self-speculative decoding",
            "default_choice": False,
            "choices": [False, True],
            "rationale": "Requires vLLM.",
        },
    }
    bundle = rm.build_paper2skill_bundle(
        project,
        compile_artifacts=[
            {
                "artifact_id": "dory2-multisource-deploy-v2",
                "state": "awaiting_approval",
                "bundle_sha256": "abc",
                "plan": {"goal": "Combine arXiv math."},
                "script_text": "def f(): return 1\n",
            }
        ],
    )
    skill_md = bundle["SKILL.md"]
    assert "| `2` | `1`, `2`, `3`, `4` |" in skill_md
    assert "| `False` | `False`, `True` |" in skill_md
    assert "| `` |" not in skill_md
    assert "- **Summary:** Combine arXiv math." in skill_md
    desc_line = next(
        line for line in skill_md.splitlines() if line.startswith("description:")
    )
    assert desc_line.endswith('verified reference operators."')


def test_paper2skill_citations_sections_source_ids_and_redaction(tmp_path, project):
    project["map"]["sources"] = [
        {
            "id": "ref-1",
            "title": "Dory2.0 Paper",
            "url": "https://github.com/NVIDIA-NeMo/RL}}",
        },
        {
            "id": "ref-2",
            "title": "Dory2.0 Paper",
            "url": "https://huggingface.co/Qwen/Qwen3.5-4B}",
        },
        {
            "id": "ref-3",
            "title": "Dory2.0 Paper",
            "url": "",
        },
        {
            "id": "ref-4",
            "title": "Dory2.0 Paper",
            "url": "not-a-url",
        },
        {
            "id": "ref-5",
            "title": "Empty Stub",
            "url": "",
        },
        {
            "id": "ref-6",
            "title": "Empty Stub",
            "url": "",
        },
        {
            "id": "ref-7",
            "title": "Secret Leak",
            "url": "https://github.com/org/.secrets/repo",
            "notes": ".secrets",
        },
        {
            "id": "ref-8",
            "title": "Path /Users/alice/secret Leak",
            "url": "https://github.com/org/repo",
        },
    ]
    bundle = rm.build_paper2skill_bundle(
        project,
        fidelity_records=[
            {
                "claim_id": "claim_arch",
                "math_anchors": [
                    {
                        "id": "eq-gdp",
                        "raw_tex": "o_t = S^T q_t",
                        "normalized_text": "o_t = S^T q_t",
                        "evidence_ids": ["ev-1", "ev-2", "ev-3"],
                    }
                ],
                "evidence_spans": [
                    {
                        "id": "ev-1",
                        "source_id": "arXiv:2612.47240v1",
                        "section": "Section 2.1 & Figure 2(b)",
                        "page": 4,
                    },
                    {
                        "id": "ev-2",
                        "source_id": "research.nvidia.com/labs/nemotron/dory2.0/",
                        "section": "Long-context & RLVR",
                    },
                    {
                        "id": "ev-3",
                        "source_id": "hf:nvidia/Dory2/config.json",
                        "section": "Model Configuration",
                    },
                ],
            }
        ],
    )
    skill_md = bundle["SKILL.md"]
    manifest = json.loads(bundle["paper2skill.manifest.json"])
    cites = manifest["citations"]
    urls = {c.get("url") for c in cites if c.get("url")}
    ids = {c.get("id") for c in cites}

    assert "Section 2.1 & Figure 2(b)" in skill_md
    assert "arXiv:2612.47240v1" in ids
    assert "research.nvidia.com/labs/nemotron/dory2.0/" in ids
    assert "hf:nvidia/Dory2/config.json" in ids
    assert "https://github.com/NVIDIA-NeMo/RL" in urls
    assert "https://huggingface.co/Qwen/Qwen3.5-4B" in urls
    # Duplicate empty stubs collapsed to at most 1 for "Empty Stub" and 0 for "Dory2.0 Paper" (has richer rows).
    assert sum(1 for c in cites if c.get("title") == "Empty Stub") == 1
    assert sum(1 for c in cites if c.get("title") == "Dory2.0 Paper" and not c.get("url")) == 0
    assert ".secrets" not in skill_md
    assert "/Users/alice/secret" not in skill_md
    assert ".secrets" not in bundle["paper2skill.manifest.json"]
    assert "/Users/alice/secret" not in bundle["paper2skill.manifest.json"]
