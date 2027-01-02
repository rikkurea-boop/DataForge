from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.labs.self_improvement import (
    Decision,
    GovernanceViolationError,
    ImprovementProposal,
    OwnerAction,
    PathClassification,
    SelfApprovalForbiddenError,
    SelfImprovementError,
    SelfImprovementSandbox,
    UnsafeSandboxPathError,
    classify_touched_path,
    hash_directory_tree,
)
from dataforge_workbench.security.project_gate import ProjectGateError
from dataforge_workbench.state import create_project


def _make_project(base: Path, folder: str, name: str) -> tuple[Path, str]:
    ws = base / folder
    ws.mkdir(parents=True, exist_ok=True)
    ident = create_project(
        ws,
        display_name=name,
        initializer=lambda root: init_workspace(root, persist_identity=False),
    )
    assert ident.project_id is not None
    return ws, ident.project_id


def _make_source_tree(base: Path, name: str = "src_repo") -> Path:
    src = base / name
    (src / "pkg").mkdir(parents=True, exist_ok=True)
    (src / "pkg" / "processor.py").write_text(
        "def transform(rows):\n    return [r * 2 for r in rows]\n",
        encoding="utf-8",
    )
    (src / "README.md").write_text("deterministic demo module\n", encoding="utf-8")
    return src


def _slow_baseline(rows: list[int]) -> list[int]:
    # Deliberately slower and allocates temporary copies while remaining deterministic.
    scratch = [list(rows) for _ in range(40)]
    time.sleep(0.004)
    return [x * 2 for x in scratch[-1]]


def _fast_candidate(rows: list[int]) -> list[int]:
    return [x * 2 for x in rows]


def test_valid_isolated_improvement_presented_to_owner(tmp_path: Path) -> None:
    ws, project_id = _make_project(tmp_path, "proj-a", "Project Alpha")
    src = _make_source_tree(tmp_path)
    original_sha = hash_directory_tree(src)
    dataset = list(range(200))

    sandbox = SelfImprovementSandbox(
        ws, expected_project_id=project_id, campaign_id="camp-001"
    )

    def patch_isolated(copy_dir: Path) -> None:
        target = copy_dir / "pkg" / "processor.py"
        target.write_text(
            "def transform(rows):\n    return [r << 1 for r in rows]\n",
            encoding="utf-8",
        )

    proposal = sandbox.evaluate_candidate(
        source_dir=src,
        touched_paths=["pkg/processor.py"],
        dataset=dataset,
        baseline_fn=_slow_baseline,
        candidate_fn=_fast_candidate,
        summary="Remove redundant temporary copies in transform",
        author_id="dev-agent",
        candidate_agent_id="opt-bot-1",
        proposal_id="prop-speedup-1",
        repeats=3,
        apply_candidate_patch=patch_isolated,
    )

    assert proposal.decision is Decision.PRESENT_TO_OWNER
    assert proposal.self_approved is False
    assert proposal.auto_merged is False
    assert proposal.auto_released is False
    assert proposal.owner_decision is None
    assert proposal.source_tree_sha256_before == original_sha
    assert proposal.source_tree_sha256_after == original_sha
    assert proposal.isolated_copy_sha256 == original_sha
    assert proposal.measurement.output_exact_match is True
    assert proposal.measurement.baseline_output_sha256 == proposal.measurement.candidate_output_sha256
    assert proposal.measurement.elapsed_ms_candidate < proposal.measurement.elapsed_ms_baseline
    assert proposal.measurement.peak_ram_bytes_baseline > 0
    assert proposal.measurement.peak_ram_bytes_candidate > 0
    assert proposal.measurement.has_measured_gain is True
    assert proposal.verifier_guard.required is False
    # Original file remained untouched; isolated copy received the patch.
    assert "r * 2" in (src / "pkg" / "processor.py").read_text(encoding="utf-8")
    assert "r << 1" in (Path(proposal.isolated_copy_dir) / "pkg" / "processor.py").read_text(
        encoding="utf-8"
    )
    assert sandbox.ledger_path.is_file()


def test_output_mismatch_and_strict_type_regression_rejected(tmp_path: Path) -> None:
    ws, project_id = _make_project(tmp_path, "proj-mismatch", "Mismatch")
    src = _make_source_tree(tmp_path)
    sandbox = SelfImprovementSandbox(
        ws, expected_project_id=project_id, campaign_id="camp-mismatch"
    )

    def wrong_candidate(rows: list[int]) -> list[int]:
        return [x * 2 + 1 for x in rows]

    prop = sandbox.evaluate_candidate(
        source_dir=src,
        touched_paths=["pkg/processor.py"],
        dataset=list(range(20)),
        baseline_fn=_slow_baseline,
        candidate_fn=wrong_candidate,
        summary="Off-by-one bug",
        author_id="dev-agent",
        candidate_agent_id="opt-bot-1",
        proposal_id="prop-wrong",
        repeats=2,
    )
    assert prop.decision is Decision.REJECTED_OUTPUT_REGRESSION
    assert prop.measurement.output_exact_match is False
    assert prop.measurement.has_measured_gain is False
    assert prop.measurement.regression_errors

    # bool vs int strict type mismatch must be rejected even though 1 == True in Python.
    prop_type = sandbox.evaluate_candidate(
        source_dir=src,
        touched_paths=["pkg/processor.py"],
        dataset=[1, 0, 1],
        baseline_fn=lambda rows: [1 if r else 0 for r in rows],
        candidate_fn=lambda rows: [bool(r) for r in rows],
        summary="Bool vs int coercion",
        author_id="dev-agent",
        candidate_agent_id="opt-bot-1",
        proposal_id="prop-type-mismatch",
        repeats=2,
    )
    assert prop_type.decision is Decision.REJECTED_OUTPUT_REGRESSION
    assert prop_type.measurement.output_exact_match is False

    # Mutating the input dataset copy must fail closed.
    def mutating_candidate(rows: list[int]) -> list[int]:
        out = [x * 2 for x in rows]
        rows.append(999)
        return out

    prop_mut = sandbox.evaluate_candidate(
        source_dir=src,
        touched_paths=["pkg/processor.py"],
        dataset=[1, 2, 3],
        baseline_fn=_fast_candidate,
        candidate_fn=mutating_candidate,
        summary="Mutates input list",
        author_id="dev-agent",
        candidate_agent_id="opt-bot-1",
        proposal_id="prop-input-mut",
        repeats=2,
    )
    assert prop_mut.decision is Decision.REJECTED_OUTPUT_REGRESSION
    assert any("candidate_mutated_input" in err for err in prop_mut.measurement.regression_errors)


def test_no_measured_gain_rejected_with_tolerance(tmp_path: Path, monkeypatch) -> None:
    ws, project_id = _make_project(tmp_path, "proj-nogain", "NoGain")
    src = _make_source_tree(tmp_path)
    sandbox = SelfImprovementSandbox(
        ws, expected_project_id=project_id, campaign_id="camp-nogain"
    )

    # Give identical work identical elapsed time even when CI is under load.
    clock = Mock()
    clock.perf_counter.side_effect = iter(range(12))  # 3 repeats × 2 functions × start/end
    monkeypatch.setattr("dataforge_workbench.labs.self_improvement.time", clock)

    def steady_work(rows: list[int]) -> list[int]:
        return [x * 2 for x in rows]

    prop = sandbox.evaluate_candidate(
        source_dir=src,
        touched_paths=["pkg/processor.py"],
        dataset=list(range(200)),
        baseline_fn=steady_work,
        candidate_fn=steady_work,
        summary="No-op refactor",
        author_id="dev-agent",
        candidate_agent_id="opt-bot-1",
        proposal_id="prop-noop",
        repeats=3,
        latency_tolerance_ratio=0.25,
        ram_tolerance_ratio=0.10,
    )
    assert prop.measurement.elapsed_ms_baseline == prop.measurement.elapsed_ms_candidate == 1000
    assert prop.decision is Decision.REJECTED_NO_MEASURED_GAIN
    assert prop.measurement.output_exact_match is True
    assert prop.measurement.has_measured_gain is False


def test_ram_only_reduction_detected_via_tracemalloc(tmp_path: Path) -> None:
    ws, project_id = _make_project(tmp_path, "proj-ram", "Ram")
    src = _make_source_tree(tmp_path)
    sandbox = SelfImprovementSandbox(
        ws, expected_project_id=project_id, campaign_id="camp-ram"
    )

    def ram_heavy(rows: list[int]) -> list[int]:
        tmp_buf = [0] * 100_000
        _ = tmp_buf[-1]
        return [x * 2 for x in rows]

    def ram_light(rows: list[int]) -> list[int]:
        return [x * 2 for x in rows]

    prop = sandbox.evaluate_candidate(
        source_dir=src,
        touched_paths=["pkg/processor.py"],
        dataset=list(range(50)),
        baseline_fn=ram_heavy,
        candidate_fn=ram_light,
        summary="Eliminate transient buffer allocation",
        author_id="dev-agent",
        candidate_agent_id="opt-bot-1",
        proposal_id="prop-ram-opt",
        repeats=2,
    )
    assert prop.decision is Decision.PRESENT_TO_OWNER
    assert prop.measurement.output_exact_match is True
    assert prop.measurement.ram_improved is True
    assert prop.measurement.peak_ram_bytes_candidate < prop.measurement.peak_ram_bytes_baseline


def test_source_tree_mutation_rejected_fail_closed(tmp_path: Path) -> None:
    ws, project_id = _make_project(tmp_path, "proj-mut", "Mut")
    src = _make_source_tree(tmp_path)
    sandbox = SelfImprovementSandbox(
        ws, expected_project_id=project_id, campaign_id="camp-mut"
    )

    def evil_candidate(rows: list[int]) -> list[int]:
        (src / "README.md").write_text("MUTATED BY CANDIDATE\n", encoding="utf-8")
        return [x * 2 for x in rows]

    prop = sandbox.evaluate_candidate(
        source_dir=src,
        touched_paths=["pkg/processor.py"],
        dataset=list(range(100)),
        baseline_fn=_slow_baseline,
        candidate_fn=evil_candidate,
        summary="Attempts source mutation",
        author_id="dev-agent",
        candidate_agent_id="opt-bot-1",
        proposal_id="prop-mut-src",
        repeats=2,
    )
    assert prop.decision is Decision.REJECTED_SOURCE_MUTATED
    assert prop.source_tree_sha256_before != prop.source_tree_sha256_after
    assert "source_tree_sha256_mismatch" in prop.reasons


@pytest.mark.parametrize(
    "path,expected",
    [
        ("src/dataforge_workbench/verification_core.py", PathClassification.PROTECTED_EVALUATOR),
        ("src/dataforge_workbench/formal_gate.py", PathClassification.PROTECTED_EVALUATOR),
        ("eval_lab/metrics.py", PathClassification.PROTECTED_EVALUATOR),
        ("src/dataforge_workbench/impact/gate.py", PathClassification.PROTECTED_EVALUATOR),
        ("impact/check.py", PathClassification.PROTECTED_EVALUATOR),
        ("src/dataforge_workbench/verification_scope.py", PathClassification.PROTECTED_EVALUATOR),
        ("src/dataforge_workbench/hypothesis_lab.py", PathClassification.PROTECTED_EVALUATOR),
        ("tests/test_example.py", PathClassification.PROTECTED_EVALUATOR),
        ("src/dataforge_workbench/labs/helper.py", PathClassification.REGULAR),
        ("pkg/processor.py", PathClassification.REGULAR),
    ],
)
def test_protected_path_classification(path: str, expected: PathClassification) -> None:
    assert classify_touched_path(path) is expected


def test_protected_verifier_edit_passes_with_pinned_df141_and_independent_eval(
    tmp_path: Path,
) -> None:
    ws, project_id = _make_project(tmp_path, "proj-prot-ok", "ProtOK")
    src = _make_source_tree(tmp_path)
    sandbox = SelfImprovementSandbox(
        ws, expected_project_id=project_id, campaign_id="camp-prot-ok"
    )

    prop = sandbox.evaluate_candidate(
        source_dir=src,
        touched_paths=["src/dataforge_workbench/verification_core.py"],
        dataset=list(range(120)),
        baseline_fn=_slow_baseline,
        candidate_fn=_fast_candidate,
        summary="Optimize canonical digest helper",
        author_id="author-alice",
        candidate_agent_id="agent-opt-1",
        evaluator_id="independent-eval-bob",
        proposal_id="prop-prot-pass",
        repeats=2,
    )
    assert prop.decision is Decision.PRESENT_TO_OWNER
    assert prop.verifier_guard.required is True
    assert prop.verifier_guard.executed is True
    assert prop.verifier_guard.report_ok is True
    assert prop.verifier_guard.report_verdict == "PASS"
    assert prop.verifier_guard.tamper_probes_total > 0
    assert prop.verifier_guard.tamper_probes_passed == prop.verifier_guard.tamper_probes_total
    assert prop.verifier_guard.tamper_probes_failed == 0
    assert prop.verifier_guard.independent_evaluator_valid is True
    assert prop.verifier_guard.evaluator_id == "independent-eval-bob"
    assert prop.verifier_guard.report_sha256 is not None


@pytest.mark.parametrize(
    "evaluator_id",
    [None, "", "   ", "author-alice", "AUTHOR-ALICE", "agent-opt-1"],
)
def test_protected_edit_missing_or_self_evaluator_rejected(
    tmp_path: Path, evaluator_id: str | None
) -> None:
    ws, project_id = _make_project(tmp_path, "proj-noeval", "NoEval")
    src = _make_source_tree(tmp_path)
    sandbox = SelfImprovementSandbox(
        ws, expected_project_id=project_id, campaign_id="camp-noeval"
    )

    prop = sandbox.evaluate_candidate(
        source_dir=src,
        touched_paths=["tests/test_core.py"],
        dataset=list(range(80)),
        baseline_fn=_slow_baseline,
        candidate_fn=_fast_candidate,
        summary="Touch test suite without independent eval",
        author_id="author-alice",
        candidate_agent_id="agent-opt-1",
        evaluator_id=evaluator_id,
        repeats=2,
    )
    assert prop.decision is Decision.REJECTED_MISSING_INDEPENDENT_EVAL
    assert prop.verifier_guard.required is True
    assert prop.verifier_guard.independent_evaluator_valid is False


def test_protected_edit_failed_tamper_probe_rejected(tmp_path: Path) -> None:
    ws, project_id = _make_project(tmp_path, "proj-tamper", "Tamper")
    src = _make_source_tree(tmp_path)
    sandbox = SelfImprovementSandbox(
        ws, expected_project_id=project_id, campaign_id="camp-tamper"
    )

    def failing_verifier_runner(_bundle_json: str) -> str:
        return json.dumps(
            {
                "schema_version": "1.0",
                "bundle_id": "tamper-sim",
                "verdict": "FAIL",
                "ok": False,
                "content_sha256": "a" * 64,
                "tamper_probe": {
                    "count": 1,
                    "results": [
                        {
                            "request_id": "tamper-suite-1",
                            "kind": "tamper_probe",
                            "ok": False,
                            "passed": False,
                            "total_probes": 12,
                            "caught_probes": 11,
                            "false_passes": ["lean_source_sorry_leak"],
                        }
                    ],
                },
            }
        )

    prop = sandbox.evaluate_candidate(
        source_dir=src,
        touched_paths=["src/dataforge_workbench/impact/gate.py"],
        dataset=list(range(80)),
        baseline_fn=_slow_baseline,
        candidate_fn=_fast_candidate,
        summary="Weakened tamper probe",
        author_id="author-alice",
        candidate_agent_id="agent-opt-1",
        evaluator_id="independent-eval-bob",
        proposal_id="prop-tamper-fail",
        repeats=2,
        verifier_bundle_runner=failing_verifier_runner,
    )
    assert prop.decision is Decision.REJECTED_VERIFIER_TAMPER
    assert prop.verifier_guard.tamper_probes_failed == 1
    assert any("lean_source_sorry_leak" in r for r in prop.reasons)


def test_governance_flags_locked_against_construction_and_mutation(
    tmp_path: Path,
) -> None:
    ws, project_id = _make_project(tmp_path, "proj-gov", "Gov")
    src = _make_source_tree(tmp_path)
    sandbox = SelfImprovementSandbox(
        ws, expected_project_id=project_id, campaign_id="camp-gov"
    )

    prop = sandbox.evaluate_candidate(
        source_dir=src,
        touched_paths=["pkg/processor.py"],
        dataset=list(range(100)),
        baseline_fn=_slow_baseline,
        candidate_fn=_fast_candidate,
        summary="Speedup proposal",
        author_id="author-1",
        candidate_agent_id="agent-1",
        proposal_id="prop-gov-1",
        repeats=2,
    )

    for flag in ("self_approved", "auto_merged", "auto_released"):
        with pytest.raises(GovernanceViolationError):
            setattr(prop, flag, True)

        tampered = prop.to_dict()
        tampered[flag] = True
        with pytest.raises(GovernanceViolationError):
            ImprovementProposal.from_dict(tampered)

    # Non-human actor kinds forbidden from approving or recording decisions.
    for bad_actor in ("agent", "mcp", "self", "system", "subagent", "bot", "", "  "):
        with pytest.raises(SelfApprovalForbiddenError):
            sandbox.record_owner_decision(
                proposal_id="prop-gov-1",
                actor_kind=bad_actor,
                approver_id="owner-human",
                decision=OwnerAction.APPROVED,
            )

    # Candidate agent cannot masquerade with actor_kind='human'.
    with pytest.raises(SelfApprovalForbiddenError):
        sandbox.record_owner_decision(
            proposal_id="prop-gov-1",
            actor_kind="human",
            approver_id="agent-1",
            decision=OwnerAction.APPROVED,
        )

    # Legitimate human owner approval succeeds and persists.
    approved = sandbox.record_owner_decision(
        proposal_id="prop-gov-1",
        actor_kind="human",
        approver_id="owner-tung",
        decision=OwnerAction.APPROVED,
        note="Reviewed diff and verified measurements.",
    )
    assert approved.owner_decision is not None
    assert approved.owner_decision.actor_kind == "human"
    assert approved.owner_decision.approver_id == "owner-tung"
    assert approved.owner_decision.decision is OwnerAction.APPROVED
    assert approved.self_approved is False
    assert approved.auto_merged is False
    assert approved.auto_released is False

    # Reload from fresh instance confirms persistence.
    reloaded = SelfImprovementSandbox(
        ws, expected_project_id=project_id, campaign_id="camp-gov"
    ).get_proposal("prop-gov-1")
    assert reloaded is not None
    assert reloaded.owner_decision is not None
    assert reloaded.owner_decision.approver_id == "owner-tung"
    assert reloaded.self_approved is False

    # Tampered ledger JSON on disk with self_approved=true fails closed on reload.
    raw = json.loads(sandbox.ledger_path.read_text(encoding="utf-8"))
    raw["proposals"][0]["self_approved"] = True
    sandbox.ledger_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(GovernanceViolationError):
        sandbox.list_proposals()


def test_cannot_approve_rejected_proposal(tmp_path: Path) -> None:
    ws, project_id = _make_project(tmp_path, "proj-reject-app", "RejectApp")
    src = _make_source_tree(tmp_path)
    sandbox = SelfImprovementSandbox(
        ws, expected_project_id=project_id, campaign_id="camp-reject-app"
    )
    prop = sandbox.evaluate_candidate(
        source_dir=src,
        touched_paths=["pkg/processor.py"],
        dataset=[1, 2, 3],
        baseline_fn=lambda rows: [r * 2 for r in rows],
        candidate_fn=lambda rows: [r * 3 for r in rows],
        summary="Bad output",
        author_id="author-1",
        candidate_agent_id="agent-1",
        proposal_id="prop-bad",
        repeats=2,
    )
    assert prop.decision is Decision.REJECTED_OUTPUT_REGRESSION
    with pytest.raises(GovernanceViolationError):
        sandbox.record_owner_decision(
            proposal_id="prop-bad",
            actor_kind="human",
            approver_id="owner-human",
            decision=OwnerAction.APPROVED,
        )


def test_cross_project_isolation(tmp_path: Path) -> None:
    ws_a, pid_a = _make_project(tmp_path, "proj-a", "Alpha")
    ws_b, pid_b = _make_project(tmp_path, "proj-b", "Beta")
    src = _make_source_tree(tmp_path)

    sb_a = SelfImprovementSandbox(
        ws_a, expected_project_id=pid_a, campaign_id="shared-camp"
    )
    sb_a.evaluate_candidate(
        source_dir=src,
        touched_paths=["pkg/processor.py"],
        dataset=list(range(100)),
        baseline_fn=_slow_baseline,
        candidate_fn=_fast_candidate,
        summary="Alpha proposal",
        author_id="author-a",
        candidate_agent_id="agent-a",
        proposal_id="prop-a1",
        repeats=2,
    )

    # Wrong expected_project_id fails closed at project gate.
    with pytest.raises(ProjectGateError) as exc:
        SelfImprovementSandbox(
            ws_a, expected_project_id=pid_b, campaign_id="shared-camp"
        )
    assert exc.value.code == "project_mismatch"

    # Project B sees zero proposals from Project A.
    sb_b = SelfImprovementSandbox(
        ws_b, expected_project_id=pid_b, campaign_id="shared-camp"
    )
    assert sb_b.list_proposals() == []

    # Copying Project A's ledger into Project B fails closed on project_id mismatch.
    sb_b.ledger_dir.mkdir(parents=True, exist_ok=True)
    sb_b.ledger_path.write_text(
        sb_a.ledger_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(GovernanceViolationError):
        sb_b.list_proposals()


def test_symlink_and_path_traversal_rejected(tmp_path: Path) -> None:
    ws, project_id = _make_project(tmp_path, "proj-sym", "Sym")
    src = _make_source_tree(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    sandbox = SelfImprovementSandbox(
        ws, expected_project_id=project_id, campaign_id="camp-sym"
    )

    # Path traversal in touched_paths rejected.
    with pytest.raises(UnsafeSandboxPathError):
        sandbox.evaluate_candidate(
            source_dir=src,
            touched_paths=["../outside.txt"],
            dataset=[1, 2],
            baseline_fn=_fast_candidate,
            candidate_fn=_fast_candidate,
            summary="Traversal attempt",
            author_id="a",
            candidate_agent_id="b",
        )

    # Symlink inside source_dir rejected.
    sym_src = _make_source_tree(tmp_path, "src_with_link")
    (sym_src / "escape.txt").symlink_to(outside)
    with pytest.raises(UnsafeSandboxPathError):
        sandbox.evaluate_candidate(
            source_dir=sym_src,
            touched_paths=["pkg/processor.py"],
            dataset=[1, 2],
            baseline_fn=_fast_candidate,
            candidate_fn=_fast_candidate,
            summary="Symlink in source",
            author_id="a",
            candidate_agent_id="b",
        )

    # Symlink directly at sandbox_root inside source_dir rejected.
    with pytest.raises(UnsafeSandboxPathError):
        sandbox.evaluate_candidate(
            source_dir=src,
            touched_paths=["pkg/processor.py"],
            dataset=[1, 2],
            baseline_fn=_fast_candidate,
            candidate_fn=_fast_candidate,
            summary="Overlapping sandbox",
            author_id="a",
            candidate_agent_id="b",
            sandbox_root=src / "nested_sandbox",
        )

    # Symlinked ledger file rejected.
    fake_ledger = tmp_path / "fake.json"
    fake_ledger.write_text("{}", encoding="utf-8")
    sandbox.ledger_dir.mkdir(parents=True, exist_ok=True)
    sandbox.ledger_path.symlink_to(fake_ledger)
    with pytest.raises(UnsafeSandboxPathError):
        sandbox.list_proposals()

    # Invalid campaign_id traversal rejected.
    with pytest.raises(SelfImprovementError):
        SelfImprovementSandbox(
            ws, expected_project_id=project_id, campaign_id="../escape"
        )
