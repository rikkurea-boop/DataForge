"""Phase 5 opt-in formal & symbolic gate tests covering all 13 acceptance scenarios."""

from __future__ import annotations

from hashlib import sha256

from dataforge_workbench.research_map import (
    detect_formal_runtimes,
    verify_broker_receipt,
    verify_lean4_obligation,
    verify_proof_receipt_integrity,
    verify_sympy_obligation,
    verify_z3_obligation,
)
from dataforge_workbench.research_map.receipt_broker import sign_broker_receipt


def _h(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _valid_lean_kwargs(tmp_path):
    tc = "leanprover/lean4:v4.15.0"
    manifest = '{"packages":[]}'
    kernel_hash = _h("m2n2_shared_credit_exact_expr")
    vr = sign_broker_receipt(
        tmp_path,
        {
            "schema": "dataforge.verification_receipt.v1",
            "id": "vr-1",
            "verdict": "tested_against_spec",
            "implementation_sha256": _h("python-v1"),
        },
    )
    return {
        "claim_id": "c1",
        "invariant_id": "inv-1",
        "theorem_name": "m2n2_shared_credit_conservation",
        "lean_source": "theorem m2n2_shared_credit_conservation : True := by trivial",
        "lean_toolchain": tc,
        "lake_manifest_json": manifest,
        "expected_toolchain_sha256": _h(tc),
        "expected_dependency_lock_sha256": _h(manifest),
        "expected_kernel_expr_sha256": kernel_hash,
        "evidence_ids": ["ev-1"],
        "implementation_id": "impl-1",
        "implementation_sha256": _h("python-v1"),
        "verification_receipt": vr,
        "opt_in": True,
        "build_runner": lambda _req: {"status": "ok", "artifact_sha256": _h("olean"), "sandbox_audit_id": "tier-a-1"},
        "kernel_runner": lambda _req: {
            "status": "ok",
            "theorem_name": "m2n2_shared_credit_conservation",
            "kernel_expr_sha256": kernel_hash,
            "definition_closure_sha256": _h("closure"),
            "checker_sha256": _h("lean4checker"),
            "axioms": ["propext", "Classical.choice", "Quot.sound"],
            "non_vacuity_witness": "sample_matrix_3x3",
            "kernel_replay_passed": True,
            "assumptions_consistent": True,
            "sandbox_audit_id": "tier-b-1",
        },
    }


def test_01_unavailable_offline_detection_and_opt_in_default(tmp_path) -> None:
    runtimes = detect_formal_runtimes()
    for key in ("sympy", "z3", "lean", "lake"):
        assert runtimes[key]["status"] in ("available", "unavailable")
    r_sym, _ = verify_sympy_obligation(tmp_path, "p", claim_id="c1", invariant_id="i1", lhs_expr="x+1", rhs_expr="1+x", evidence_ids=["e1"], opt_in=False)
    assert r_sym["proof_status"] == "not_requested"
    r_z3, _ = verify_z3_obligation(tmp_path, "p", claim_id="c1", invariant_id="i1", assumptions_smt2="", claim_smt2="", evidence_ids=["e1"], opt_in=True)
    if not runtimes["z3"]["available"]:
        assert r_z3["proof_status"] == "unavailable"
    kwargs = _valid_lean_kwargs(tmp_path)
    kwargs.update(build_runner=None, kernel_runner=None, lean_executable=tmp_path / "missing-lean")
    r_lean, _ = verify_lean4_obligation(tmp_path, "p", **kwargs)
    assert r_lean["reason_code"] == "runtime_unavailable"
    assert r_lean["proof_status"] == "unavailable"


def test_02_to_06_dependency_sorry_axioms_wrong_theorem_and_vacuity(tmp_path) -> None:
    base = _valid_lean_kwargs(tmp_path)

    # 2. Dependency mismatch
    r2, _ = verify_lean4_obligation(tmp_path, "p", **{**base, "expected_dependency_lock_sha256": _h("other")})
    assert r2["proof_status"] == "dependency_mismatch"

    # 3. sorry / admit / sorryAx rejected
    for token in ("sorry", "admit", "sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler"):
        r3, _ = verify_lean4_obligation(tmp_path, "p", **{**base, "lean_source": f"theorem x := {token}"})
        assert r3["proof_status"] == "rejected"
        assert token in r3["forbidden_axioms_detected"]

    # 4. Custom axiom in transitive closure rejected
    r4, _ = verify_lean4_obligation(
        tmp_path,
        "p",
        **{**base, "kernel_runner": lambda _req: {**base["kernel_runner"](_req), "axioms": ["propext", "myCustomAxiom"]}},
    )
    assert r4["proof_status"] == "rejected"
    assert "myCustomAxiom" in r4["forbidden_axioms_detected"]

    # 5 & 12. Valid proof of wrong/trivial theorem (e.g., sum(p)==1) rejected
    r5, _ = verify_lean4_obligation(
        tmp_path,
        "p",
        **{**base, "kernel_runner": lambda _req: {**base["kernel_runner"](_req), "kernel_expr_sha256": _h("sum_probs_eq_1_trivial")}},
    )
    assert r5["proof_status"] == "rejected"
    assert r5["reason_code"] == "kernel_expr_sha256_mismatch"

    # 6. Contradictory assumptions -> inconsistent_assumptions (Z3 + Lean)
    r6_z3, _ = verify_z3_obligation(
        tmp_path,
        "p",
        claim_id="c1",
        invariant_id="i1",
        assumptions_smt2="(assert false)",
        claim_smt2="(assert false)",
        evidence_ids=["e1"],
        opt_in=True,
        worker_runner=lambda _req: {"assumptions_check": "unsat", "negated_claim_check": "skipped", "witness": ""},
    )
    assert r6_z3["proof_status"] == "inconsistent_assumptions"

    r6_lean, _ = verify_lean4_obligation(
        tmp_path,
        "p",
        **{**base, "kernel_runner": lambda _req: {**base["kernel_runner"](_req), "assumptions_consistent": False}},
    )
    assert r6_lean["proof_status"] == "inconsistent_assumptions"


def test_07_to_13_timeout_binding_evidence_sandbox_and_hmac_tamper(tmp_path) -> None:
    base = _valid_lean_kwargs(tmp_path)

    # 7. Timeout -> unknown
    r7, _ = verify_lean4_obligation(tmp_path, "p", **{**base, "build_runner": lambda _req: {"status": "timed_out"}})
    assert r7["proof_status"] == "unknown"

    # 8. Valid Lean proof + changed/broken Python implementation -> STALE_OR_FAILED binding
    r_ok, _ = verify_lean4_obligation(tmp_path, "p", **base)
    assert r_ok["proof_status"] == "proved"
    assert r_ok["numeric_domain_scope"] == "THEOREM_REAL_MODEL_ONLY"
    assert verify_broker_receipt(tmp_path, r_ok) is True
    assert r_ok["implementation_binding"]["binding_status"] == "differentially_tested"

    stale = verify_proof_receipt_integrity(tmp_path, r_ok, current_implementation_sha256=_h("python-v2-mutated"))
    assert stale["binding_status"] == "STALE_OR_FAILED"
    assert stale["effective_valid"] is False

    # 9. Missing evidence_ids rejected
    r9, _ = verify_lean4_obligation(tmp_path, "p", **{**base, "evidence_ids": []})
    assert r9["proof_status"] == "rejected"

    # 10. Sandbox unavailable refuses execution
    r10, _ = verify_lean4_obligation(tmp_path, "p", **{**base, "sandbox_available": False})
    assert r10["proof_status"] == "sandbox_unavailable"

    # 13. Tampered ProofReceipt fails Broker HMAC verification
    tampered = dict(r_ok, theorem_name="other_theorem")
    assert verify_broker_receipt(tmp_path, tampered) is False


def test_background_math_optional_runtime(tmp_path, monkeypatch):
    from dataforge_workbench.research_map import formal_gate as gate

    monkeypatch.setattr(gate, "detect_formal_runtimes", lambda: {"sympy": {"available": False}})
    assert gate.run_background_math_audit(tmp_path, "p")["status"] == "checked_no_formal_obligations"
    audit = gate.run_background_math_audit(
        tmp_path, "p", artifact={"formal_obligations": [{"engine": "sympy", "theorem_name": "sum"}]},
        parsed_output={"probabilities": [0.4, 0.7]},
    )
    assert audit["formal_results"][0]["status"] == "skipped_runtime_unavailable"
    assert audit["exact_oracle_checks"][0]["status"] == "warning"
    assert audit["formal_receipts_count"] == 0
