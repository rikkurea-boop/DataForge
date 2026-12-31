"""DF-138 (R16 · A4) tests for hardened Lean 4 CLI verifier and ProofReceipt integrity."""

from __future__ import annotations

import json
import os
import stat
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from dataforge_workbench.cli.main import main
from dataforge_workbench.impact.verification_scope import validate_verification_scope
from dataforge_workbench.research_map import (
    ALLOWED_LEAN_AXIOMS,
    FORBIDDEN_LEAN_TOKENS,
    verify_broker_receipt,
    verify_lean4_obligation,
    verify_proof_receipt_integrity,
)
from dataforge_workbench.research_map import formal_gate as gate


def _h(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _write_fake_lean(
    tmp_path: Path,
    *,
    name: str = "lean",
    version_output: str = "Lean (version 4.15.0, arm64-apple-darwin23.6.0, Release)",
    version_exit_code: int = 0,
    check_exit_code: int = 0,
    check_stdout: str = "'add_zero_id' depends on axioms: [propext, Classical.choice, Quot.sound]\n",
    check_stderr: str = "",
    sleep_s: float = 0.0,
    record_file: Path | None = None,
    require_trusted_wrapper: bool = False,
) -> Path:
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / name
    rec_path = repr(str(record_file)) if record_file is not None else "None"
    version_line = version_output + "\n"
    body = f"""#!{sys.executable}
import json, sys, time
from pathlib import Path

args = sys.argv[1:]
rec = {rec_path}
if rec is not None:
    log_p = Path(rec)
    prev = json.loads(log_p.read_text(encoding="utf-8")) if log_p.exists() else []
    entry = {{"args": args}}
    if args and args[0] != "--version" and Path(args[0]).is_file():
        entry["wrapper_text"] = Path(args[0]).read_text(encoding="utf-8")
    prev.append(entry)
    log_p.write_text(json.dumps(prev), encoding="utf-8")

if {sleep_s!r} > 0:
    time.sleep({sleep_s!r})

if args == ["--version"]:
    sys.stdout.write({version_line!r})
    sys.exit({version_exit_code!r})

if {require_trusted_wrapper!r} and args:
    txt = Path(args[0]).read_text(encoding="utf-8")
    if "DATAFORGE_TRUSTED_STATEMENT_CHECK" not in txt or "#print axioms " not in txt:
        sys.stderr.write("missing trusted wrapper\\n")
        sys.exit(2)

sys.stdout.write({check_stdout!r})
sys.stderr.write({check_stderr!r})
sys.exit({check_exit_code!r})
"""
    script.write_text(body, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IRUSR)
    return script


def _base_kwargs(
    *,
    theorem_name: str = "add_zero_id",
    lean_source: str = "theorem add_zero_id (n : Nat) : n + 0 = n := by rfl",
    expected_statement: str | None = "(n : Nat) : n + 0 = n",
    lean_toolchain: str = "leanprover/lean4:v4.15.0",
    manifest: str = '{"packages":[]}',
    expected_lean_version: str | None = "4.15.0",
    lean_executable: Path | None = None,
    timeout_s: float = 10.0,
) -> dict:
    return {
        "claim_id": "claim-df138",
        "invariant_id": "inv-df138",
        "theorem_name": theorem_name,
        "lean_source": lean_source,
        "lean_toolchain": lean_toolchain,
        "lake_manifest_json": manifest,
        "expected_toolchain_sha256": _h(lean_toolchain),
        "expected_dependency_lock_sha256": _h(manifest),
        "expected_kernel_expr_sha256": _h(f"{theorem_name}:{expected_statement}"),
        "evidence_ids": ["ev-1"],
        "expected_statement": expected_statement,
        "expected_lean_version": expected_lean_version,
        "lean_executable": lean_executable,
        "timeout_s": timeout_s,
        "opt_in": True,
    }


def test_public_constants_backward_compatible() -> None:
    assert ALLOWED_LEAN_AXIOMS == frozenset({"propext", "Classical.choice", "Quot.sound"})
    for tok in (
        "sorry",
        "admit",
        "sorryAx",
        "Lean.ofReduceBool",
        "Lean.trustCompiler",
        "axiom",
        "unsafe",
        "implemented_by",
        "extern",
        "partial",
    ):
        assert tok in FORBIDDEN_LEAN_TOKENS


def test_missing_lean_binary_fails_closed_unverified(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(gate.shutil, "which", lambda _name: None)
    receipt, path = verify_lean4_obligation(tmp_path, "proj", **_base_kwargs())
    assert path is None
    assert receipt["proof_status"] == "unavailable"
    assert receipt["reason_code"] == "runtime_unavailable"
    assert receipt["statement_matches"] is False
    assert receipt["kernel_replay_passed"] is False
    assert receipt["lean_version"] == ""
    assert verify_broker_receipt(tmp_path, receipt) is True

    scope = validate_verification_scope(receipt["verification_scope"], verify_digest=True)
    assert scope["verdict"] == "UNVERIFIED"
    assert "lean_runtime_unavailable" in scope["not_checked"]
    assert "gpu_behavior" in scope["not_checked"]
    assert "empirical_data_performance" in scope["not_checked"]

    integrity = verify_proof_receipt_integrity(tmp_path, receipt)
    assert integrity["broker_signature_valid"] is True
    assert integrity["scope_valid"] is True
    assert integrity["effective_valid"] is False

    # Explicit non-existent lean_executable path also fails closed honestly.
    missing_path = tmp_path / "does_not_exist" / "lean"
    r2, p2 = verify_lean4_obligation(
        tmp_path, "proj", **_base_kwargs(lean_executable=missing_path)
    )
    assert p2 is None
    assert r2["proof_status"] == "unavailable"
    assert r2["reason_code"] == "runtime_unavailable"


@pytest.mark.skipif(os.name == "nt", reason="executable fake Lean fixture needs POSIX shebang")
def test_real_cli_contract_success_via_fake_lean(tmp_path: Path, monkeypatch) -> None:
    captured_calls: list[dict] = []
    real_worker = gate._run_sandboxed_worker

    def _spy_worker(workspace_root, tool_name, argv, *, read_roots=(), timeout_s=15.0):
        entry = {
            "tool_name": tool_name,
            "argv": argv,
            "read_roots": read_roots,
            "timeout_s": timeout_s,
        }
        if tool_name == "formal_lean4_check" and len(argv) >= 2:
            entry["wrapper_text"] = Path(argv[1]).read_text(encoding="utf-8")
        captured_calls.append(entry)
        return real_worker(
            workspace_root, tool_name, argv, read_roots=read_roots, timeout_s=timeout_s
        )

    monkeypatch.setattr(gate, "_run_sandboxed_worker", _spy_worker)
    fake_lean_ro = _write_fake_lean(
        tmp_path,
        name="lean_ro",
        version_output="Lean (version 4.15.0, arm64-apple-darwin23.6.0, commit abc123, Release)",
        check_stdout="'add_zero_id' depends on axioms: [propext, Classical.choice, Quot.sound]\n",
        record_file=None,
        require_trusted_wrapper=True,
    )
    receipt, path = verify_lean4_obligation(
        tmp_path,
        "proj",
        **_base_kwargs(lean_executable=fake_lean_ro),
        assumptions=["nat_model_exact"],
    )
    assert path is not None and path.is_file()
    assert receipt["proof_status"] == "proved"
    assert receipt["reason_code"] == "kernel_verified"
    assert receipt["statement_matches"] is True
    assert receipt["kernel_replay_passed"] is True
    assert receipt["lean_version"].startswith("Lean (version 4.15.0")
    assert receipt["axioms"] == ["propext", "Classical.choice", "Quot.sound"]
    assert receipt["forbidden_axioms_detected"] == []
    assert receipt["checker_sha256"] == _h(fake_lean_ro.read_text(encoding="utf-8"))

    # Verify exact subprocess CLI invocation contract (version check + wrapper check).
    assert len(captured_calls) == 2
    assert captured_calls[0]["tool_name"] == "formal_lean4_version"
    assert captured_calls[0]["argv"] == (str(fake_lean_ro.resolve()), "--version")
    assert captured_calls[1]["tool_name"] == "formal_lean4_check"
    assert captured_calls[1]["argv"][0] == str(fake_lean_ro.resolve())
    assert captured_calls[1]["argv"][1].endswith(".lean")
    assert "DATAFORGE_TRUSTED_STATEMENT_CHECK" in captured_calls[1]["wrapper_text"]
    assert "∀ (n : Nat), n + 0 = n := @add_zero_id" in captured_calls[1]["wrapper_text"]
    assert "#print axioms add_zero_id" in captured_calls[1]["wrapper_text"]

    # Verify DF-126 scope metadata attached and valid.
    scope = validate_verification_scope(receipt["verification_scope"], verify_digest=True)
    assert scope["method"] == "lean4_kernel"
    assert scope["verdict"] == "PASS"
    assert scope["versions"]["runtime_id"].startswith("Lean (version 4.15.0")
    assert "nat_model_exact" in scope["assumptions"]
    assert "axiom:propext" in scope["assumptions"]
    assert "runtime_implementation_equivalence" in scope["not_checked"]
    assert "gpu_behavior" in scope["not_checked"]
    assert "empirical_data_performance" in scope["not_checked"]
    roles = {item["role"] for item in scope["inputs"]}
    assert {"lean_source", "lean_toolchain", "lake_manifest", "expected_statement"} <= roles

    integrity = verify_proof_receipt_integrity(tmp_path, receipt)
    assert integrity["broker_signature_valid"] is True
    assert integrity["scope_valid"] is True
    assert integrity["lean_version"].startswith("Lean (version 4.15.0")
    assert integrity["effective_valid"] is True


def test_real_cli_rejects_missing_expected_statement(tmp_path: Path) -> None:
    fake_lean = _write_fake_lean(tmp_path)
    receipt, path = verify_lean4_obligation(
        tmp_path,
        "proj",
        **_base_kwargs(expected_statement=None, lean_executable=fake_lean),
    )
    assert path is None
    assert receipt["proof_status"] == "rejected"
    assert receipt["reason_code"] == "missing_expected_statement"


@pytest.mark.skipif(os.name == "nt", reason="executable fake Lean fixture needs POSIX shebang")
def test_real_cli_timeout_exit_code_and_missing_axiom_report(tmp_path: Path) -> None:
    # Timeout during check -> unknown / lean_timeout
    slow_lean = _write_fake_lean(tmp_path, name="lean_slow", sleep_s=1.5)
    r_timeout, p_timeout = verify_lean4_obligation(
        tmp_path,
        "proj",
        **_base_kwargs(lean_executable=slow_lean, timeout_s=0.4),
    )
    assert p_timeout is None
    assert r_timeout["proof_status"] == "unknown"
    assert r_timeout["reason_code"] in ("lean_version_timeout", "lean_timeout")

    # Non-zero exit code -> rejected / lean_check_failed
    fail_lean = _write_fake_lean(
        tmp_path,
        name="lean_fail",
        check_exit_code=1,
        check_stdout="",
        check_stderr="error: type mismatch\n",
    )
    r_fail, _ = verify_lean4_obligation(
        tmp_path, "proj", **_base_kwargs(lean_executable=fail_lean)
    )
    assert r_fail["proof_status"] == "rejected"
    assert r_fail["reason_code"] == "lean_check_failed"
    assert r_fail["lean_version"].startswith("Lean (version 4.15.0")

    # Zero exit code without `#print axioms` output -> fail closed!
    no_ax_lean = _write_fake_lean(
        tmp_path, name="lean_no_ax", check_exit_code=0, check_stdout="all good\n"
    )
    r_no_ax, _ = verify_lean4_obligation(
        tmp_path, "proj", **_base_kwargs(lean_executable=no_ax_lean)
    )
    assert r_no_ax["proof_status"] == "rejected"
    assert r_no_ax["reason_code"] == "missing_axiom_report"

    # Zero axioms ("does not depend on any axioms") is accepted!
    pure_lean = _write_fake_lean(
        tmp_path,
        name="lean_pure",
        check_exit_code=0,
        check_stdout="'add_zero_id' does not depend on any axioms\n",
    )
    r_pure, _ = verify_lean4_obligation(
        tmp_path, "proj", **_base_kwargs(lean_executable=pure_lean)
    )
    assert r_pure["proof_status"] == "proved"
    assert r_pure["axioms"] == []


@pytest.mark.skipif(os.name == "nt", reason="executable fake Lean fixture needs POSIX shebang")
def test_real_cli_wrapper_statement_mismatch_error(tmp_path: Path) -> None:
    nonce = _h(
        "proof-lean4:add_zero_id:"
        + _h("add_zero_id\ntheorem add_zero_id (n : Nat) : n + 0 = n := by rfl")
    )[:12]
    mismatch_lean = _write_fake_lean(
        tmp_path,
        name="lean_mismatch",
        check_exit_code=1,
        check_stdout="",
        check_stderr=f"error: _df_stmt_check_{nonce}: type mismatch\n",
    )
    r, _ = verify_lean4_obligation(
        tmp_path, "proj", **_base_kwargs(lean_executable=mismatch_lean)
    )
    assert r["proof_status"] == "rejected"
    assert r["reason_code"] == "statement_mismatch"
    assert r["statement_matches"] is False


@pytest.mark.parametrize(
    "bad_source",
    [
        "theorem add_zero_id : True := by trivial",
        "theorem renamed_thm (n : Nat) : n + 0 = n := by rfl",
        "theorem add_zero_id (n : Nat) (h : False) : n + 0 = n := by cases h",
        "theorem add_zero_id (n : Nat) : n + 0 = n ∨ True := by right; trivial",
        "theorem add_zero_id (n : Int) : n + 0 = n := by rfl",
        (
            "theorem add_zero_id (n : Nat) : n + 0 = n := by rfl\n"
            "theorem add_zero_id : True := by trivial"
        ),
        "/- theorem add_zero_id (n : Nat) : n + 0 = n := by rfl -/\ntheorem other : True := by trivial",
    ],
)
def test_wrong_or_weakened_statement_rejected(tmp_path: Path, bad_source: str) -> None:
    fake_lean = _write_fake_lean(tmp_path)
    receipt, path = verify_lean4_obligation(
        tmp_path,
        "proj",
        **_base_kwargs(
            lean_source=bad_source,
            expected_statement="(n : Nat) : n + 0 = n",
            lean_executable=fake_lean,
        ),
    )
    assert path is None
    assert receipt["proof_status"] == "rejected"
    assert receipt["reason_code"] == "statement_mismatch"
    assert receipt["statement_matches"] is False
    assert receipt["verification_scope"]["verdict"] == "FAIL"


@pytest.mark.skipif(os.name == "nt", reason="executable fake Lean fixture needs POSIX shebang")
def test_toolchain_version_mismatch_rejected(tmp_path: Path) -> None:
    wrong_ver_lean = _write_fake_lean(
        tmp_path,
        name="lean_old",
        version_output="Lean (version 4.14.0, arm64-apple-darwin23.6.0, Release)",
    )
    r1, p1 = verify_lean4_obligation(
        tmp_path,
        "proj",
        **_base_kwargs(expected_lean_version="4.15.0", lean_executable=wrong_ver_lean),
    )
    assert p1 is None
    assert r1["proof_status"] == "dependency_mismatch"
    assert r1["reason_code"] == "toolchain_version_mismatch"
    assert "4.14.0" in r1["lean_version"]

    # Even without explicit expected_lean_version, mismatch vs lean_toolchain is rejected.
    r2, _ = verify_lean4_obligation(
        tmp_path,
        "proj",
        **_base_kwargs(expected_lean_version=None, lean_executable=wrong_ver_lean),
    )
    assert r2["proof_status"] == "dependency_mismatch"
    assert r2["reason_code"] == "toolchain_version_mismatch"


@pytest.mark.parametrize(
    ("source", "expected_token"),
    [
        ("theorem add_zero_id (n : Nat) : n + 0 = n := by sorry", "sorry"),
        ("theorem add_zero_id (n : Nat) : n + 0 = n := by admit", "admit"),
        ("axiom cheat : False\ntheorem add_zero_id (n : Nat) : n + 0 = n := by cases cheat", "axiom"),
        ("unsafe def bad : Nat := 0\ntheorem add_zero_id (n : Nat) : n + 0 = n := by rfl", "unsafe"),
        ("@[implemented_by foo] def f : Nat := 0\ntheorem add_zero_id (n : Nat) : n + 0 = n := by rfl", "implemented_by"),
        ("@[extern \"c_fn\"] def f : Nat := 0\ntheorem add_zero_id (n : Nat) : n + 0 = n := by rfl", "extern"),
        ("partial def loop : Nat := loop\ntheorem add_zero_id (n : Nat) : n + 0 = n := by rfl", "partial"),
        ("theorem add_zero_id (n : Nat) : n + 0 = n := by native_decide", "native_decide"),
        # Comment-hidden bypass attempts
        ("theorem add_zero_id (n : Nat) : n + 0 = n := by /- c1 -/ sorry /- c2 -/", "sorry"),
        ("theorem add_zero_id (n : Nat) : n + 0 = n := by /- outer /- inner -/ -/ sorry", "sorry"),
        ('def s := "/-"\ntheorem add_zero_id (n : Nat) : n + 0 = n := by sorry\ndef e := "-/"', "sorry"),
        ("theorem add_zero_id (n : Nat) : n + 0 = n := by so/- -/rry", "sorry"),
        ("theorem add_zero_id (n : Nat) : n + 0 = n := by rfl -- sorry", "sorry"),
    ],
)
def test_incomplete_proof_and_forbidden_tokens_rejected(
    tmp_path: Path, source: str, expected_token: str
) -> None:
    fake_lean = _write_fake_lean(tmp_path)
    receipt, path = verify_lean4_obligation(
        tmp_path,
        "proj",
        **_base_kwargs(lean_source=source, lean_executable=fake_lean),
    )
    assert path is None
    assert receipt["proof_status"] == "rejected"
    assert receipt["reason_code"] == "forbidden_lean_token"
    assert expected_token in receipt["forbidden_axioms_detected"]


@pytest.mark.skipif(os.name == "nt", reason="executable fake Lean fixture needs POSIX shebang")
def test_unbalanced_comment_and_unexpected_axioms_rejected(tmp_path: Path) -> None:
    fake_lean = _write_fake_lean(tmp_path)
    r_unbal, _ = verify_lean4_obligation(
        tmp_path,
        "proj",
        **_base_kwargs(
            lean_source="/- unclosed\ntheorem add_zero_id (n : Nat) : n + 0 = n := by rfl",
            lean_executable=fake_lean,
        ),
    )
    assert r_unbal["proof_status"] == "rejected"
    assert r_unbal["reason_code"] == "malformed_lean_source"

    # CLI outputs non-standard axiom
    bad_ax_lean = _write_fake_lean(
        tmp_path,
        name="lean_bad_ax",
        check_stdout="'add_zero_id' depends on axioms: [propext, customEvilAxiom]\n",
    )
    r_ax, _ = verify_lean4_obligation(
        tmp_path, "proj", **_base_kwargs(lean_executable=bad_ax_lean)
    )
    assert r_ax["proof_status"] == "rejected"
    assert r_ax["reason_code"] == "forbidden_or_custom_axiom"
    assert "customEvilAxiom" in r_ax["forbidden_axioms_detected"]

    # CLI emits `declaration uses 'sorry'` even with exit code 0
    sorry_warn_lean = _write_fake_lean(
        tmp_path,
        name="lean_sorry_warn",
        check_stdout="'add_zero_id' depends on axioms: [propext]\n",
        check_stderr="warning: declaration uses 'sorry'\n",
    )
    r_warn, _ = verify_lean4_obligation(
        tmp_path, "proj", **_base_kwargs(lean_executable=sorry_warn_lean)
    )
    assert r_warn["proof_status"] == "rejected"
    assert r_warn["reason_code"] == "forbidden_lean_token"
    assert "sorry" in r_warn["forbidden_axioms_detected"]


@pytest.mark.skipif(os.name == "nt", reason="executable fake Lean fixture needs POSIX shebang")
def test_tampered_receipt_rejected_by_integrity_check(tmp_path: Path) -> None:
    fake_lean = _write_fake_lean(tmp_path)
    receipt, _ = verify_lean4_obligation(
        tmp_path, "proj", **_base_kwargs(lean_executable=fake_lean)
    )
    assert verify_proof_receipt_integrity(tmp_path, receipt)["effective_valid"] is True

    # 1. Tamper theorem_name -> HMAC fails
    t1 = {**receipt, "theorem_name": "other_theorem"}
    i1 = verify_proof_receipt_integrity(tmp_path, t1)
    assert i1["broker_signature_valid"] is False
    assert i1["effective_valid"] is False

    # 2. Tamper lean_version -> HMAC fails
    t2 = {**receipt, "lean_version": "Lean (version 9.9.9)"}
    i2 = verify_proof_receipt_integrity(tmp_path, t2)
    assert i2["broker_signature_valid"] is False
    assert i2["effective_valid"] is False

    # 3. Tamper verification_scope content without updating content_sha256 -> scope_valid False
    tampered_scope = dict(receipt["verification_scope"], verdict="FAIL")
    t3 = {**receipt, "verification_scope": tampered_scope}
    i3 = verify_proof_receipt_integrity(tmp_path, t3)
    assert i3["scope_valid"] is False
    assert i3["broker_signature_valid"] is False
    assert i3["effective_valid"] is False

    # 4. Re-signed receipt with mismatched scope verdict (FAIL while proof_status=proved) -> rejected
    from dataforge_workbench.research_map.receipt_broker import sign_broker_receipt

    resigned_bad = sign_broker_receipt(tmp_path, t3)
    i4 = verify_proof_receipt_integrity(tmp_path, resigned_bad)
    assert i4["broker_signature_valid"] is True
    assert i4["scope_valid"] is False
    assert i4["effective_valid"] is False

    # 5. Re-signed receipt with custom axiom while proof_status=proved -> rejected
    resigned_ax = sign_broker_receipt(
        tmp_path, {**receipt, "axioms": ["propext", "badAxiom"]}
    )
    i5 = verify_proof_receipt_integrity(tmp_path, resigned_ax)
    assert i5["effective_valid"] is False
    assert os.path.exists(tmp_path / ".secrets" / "paper2exec_broker.key")

@pytest.mark.skipif(os.name == "nt", reason="executable fake Lean fixture needs POSIX shebang")
@pytest.mark.parametrize(
    ("toolchain", "version", "reason"),
    [
        ("4.15.0", "4.15.0", "kernel_verified"),
        ("4.15.0", "4.16.0", "toolchain_version_mismatch"),
        ("4.16.0", "4.15.0", "toolchain_version_mismatch"),
    ],
)
def test_formal_verify_cli_statement_and_version(tmp_path, monkeypatch, capsys, toolchain, version, reason):
    executable = _write_fake_lean(tmp_path, require_trusted_wrapper=True)
    monkeypatch.setenv("PATH", str(executable.parent), prepend=os.pathsep)
    payload = _base_kwargs(lean_toolchain=f"leanprover/lean4:v{toolchain}", expected_lean_version=version)
    for private in ("lean_executable", "timeout_s", "opt_in"):
        del payload[private]
    assert main([
        "research-map", "formal-verify", "proj", "--engine", "lean4", "--opt-in",
        "--workspace", str(tmp_path), "--json", "--payload", json.dumps(payload),
    ]) == 0
    assert json.loads(capsys.readouterr().out)["reason_code"] == reason
    monkeypatch.setattr(gate, "detect_formal_runtimes", lambda: {"lean": {"available": True}})
    audit = gate.run_background_math_audit(
        tmp_path, "proj", artifact={"formal_obligations": [{"engine": "lean4", **payload}]},
    )
    assert audit["formal_results"][0]["reason_code"] == reason
