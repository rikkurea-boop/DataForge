"""DF-141 (R18 · A8) tests for standalone pure-stdlib verification_core engine."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from dataforge_workbench import verification_core as core
from dataforge_workbench.impact import verification_scope as df126_vs
from dataforge_workbench.research_map import formal_gate as df138_gate
from dataforge_workbench.research_map import receipt_broker as df138_broker

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
CORE_MODULE_PATH = SRC_ROOT / "dataforge_workbench" / "verification_core.py"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _scope_kwargs(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "method": "paired_eval",
        "inputs": [
            {"role": "baseline", "path_or_id": "base-model", "sha256": _sha("base"), "bytes": 4},
            {"role": "candidate", "path_or_id": "cand-model", "sha256": _sha("cand"), "bytes": 4},
        ],
        "versions": {
            "app_version": "1.4.1",
            "model_id": "test/model",
            "model_sha256": _sha("weights"),
            "dataset_version": "held_out-2026-12",
            "evaluator_version": "paired-eval-1.0",
            "runtime_id": "cpu-stdlib",
        },
        "assumptions": ["same_prompt_template", "deterministic_eval"],
        "sample_count": 20,
        "split": "held_out",
        "holdout_isolated": True,
        "not_checked": ["real_gpu_run"],
        "verdict": "PASS",
        "evidence_refs": [
            {"id": "eval_summary", "kind": "json_report", "sha256": _sha("eval-json")},
        ],
    }
    base.update(overrides)
    return base


def _write_fake_lean(
    tmp_path: Path,
    *,
    name: str = "lean",
    version_output: str = "Lean (version 4.15.0, arm64-apple-darwin23.6.0, Release)",
    check_exit_code: int = 0,
    check_stdout: str = "'add_zero_id' depends on axioms: [propext, Classical.choice, Quot.sound]\n",
    check_stderr: str = "",
) -> Path:
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / name
    body = f"""#!{sys.executable}
import sys
args = sys.argv[1:]
if args == ["--version"]:
    sys.stdout.write({(version_output + chr(10))!r})
    sys.exit(0)
sys.stdout.write({check_stdout!r})
sys.stderr.write({check_stderr!r})
sys.exit({check_exit_code!r})
"""
    script.write_text(body, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IRUSR)
    return script


def _lean_obligation_spec(**overrides: object) -> dict[str, object]:
    theorem_name = str(overrides.get("theorem_name") or "add_zero_id")
    lean_source = str(
        overrides.get("lean_source") or "theorem add_zero_id (n : Nat) : n + 0 = n := by rfl"
    )
    expected_statement = overrides.get("expected_statement", "(n : Nat) : n + 0 = n")
    lean_toolchain = str(overrides.get("lean_toolchain") or "leanprover/lean4:v4.15.0")
    manifest = str(overrides.get("lake_manifest_json") or '{"packages":[]}')
    spec: dict[str, object] = {
        "engine": "lean4",
        "proof_id": "proof-df141",
        "claim_id": "claim-df141",
        "invariant_id": "inv-df141",
        "theorem_name": theorem_name,
        "lean_source": lean_source,
        "lean_toolchain": lean_toolchain,
        "lake_manifest_json": manifest,
        "expected_toolchain_sha256": _sha(lean_toolchain),
        "expected_dependency_lock_sha256": _sha(manifest),
        "expected_kernel_expr_sha256": _sha(f"{theorem_name}:{expected_statement}"),
        "evidence_ids": ["ev-1"],
        "expected_statement": expected_statement,
        "expected_lean_version": "4.15.0",
        "opt_in": True,
    }
    spec.update(overrides)
    return spec


def test_subprocess_import_isolation_zero_forbidden_modules() -> None:
    forbidden = (
        "desktop",
        "studio",
        "cli",
        "labs",
        "torch",
        "transformers",
        "gradio",
        "fastapi",
        "requests",
        "httpx",
    )
    probe = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "import dataforge_workbench.verification_core as vc\n"
        "loaded = sorted(sys.modules)\n"
        f"forbidden = {forbidden!r}\n"
        "bad = []\n"
        "for mod in loaded:\n"
        "    parts = mod.split('.')\n"
        "    if any(p in forbidden for p in parts):\n"
        "        bad.append(mod)\n"
        "df_mods = sorted(m for m in loaded if m.startswith('dataforge_workbench'))\n"
        "print(json.dumps({'bad': bad, 'df_mods': df_mods, 'ver': vc.CORE_VERIFIER_SCHEMA_VERSION}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    info = json.loads(proc.stdout)
    assert info["ver"] == "1.0"
    assert info["bad"] == []
    assert info["df_mods"] == ["dataforge_workbench", "dataforge_workbench.verification_core"]

    # Direct file load via spec_from_file_location also works with zero dataforge imports.
    file_probe = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('vc_solo', {str(CORE_MODULE_PATH)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['vc_solo'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "bad = [m for m in sys.modules if m.startswith('dataforge_workbench')]\n"
        "assert not bad, bad\n"
        "assert mod.run_tamper_suite()['passed'] is True\n"
        "print('OK')\n"
    )
    proc2 = subprocess.run(
        [sys.executable, "-I", "-c", file_probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stdout + proc2.stderr
    assert proc2.stdout.strip() == "OK"

    audit = core.audit_core_imports(module_path=CORE_MODULE_PATH, run_subprocess=True)
    assert audit["clean"] is True
    assert audit["non_stdlib_imports"] == []
    assert audit["relative_imports"] == []
    assert audit["subprocess_forbidden"] == []


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"verdict": "UNVERIFIED", "evidence_refs": [], "sample_count": 0, "holdout_isolated": False},
        {"verdict": "INCONCLUSIVE", "evidence_refs": [], "sample_count": 3},
        {"verdict": "FAIL", "evidence_refs": []},
    ],
)
def test_df126_scope_verdict_and_digest_parity(overrides: dict[str, object]) -> None:
    kwargs = _scope_kwargs(**overrides)
    df_scope = df126_vs.build_verification_scope(**kwargs)  # type: ignore[arg-type]
    core_scope = core.build_verification_scope(**kwargs)  # type: ignore[arg-type]

    assert core_scope == df_scope
    assert core_scope["verdict"] == df_scope["verdict"]
    assert core_scope["content_sha256"] == df_scope["content_sha256"]
    assert core.compute_scope_digest(df_scope) == df126_vs.compute_scope_digest(core_scope)
    assert core.validate_verification_scope(df_scope) == df126_vs.validate_verification_scope(core_scope)

    # Artifact check parity
    art_hashes = {"base-model": _sha("base"), "cand-model": _sha("cand")}
    ev_hashes = {"eval_summary": _sha("eval-json")}
    assert core.verify_scope_against_artifacts(
        df_scope, artifact_hashes=art_hashes, evidence_hashes=ev_hashes
    ) == df126_vs.verify_scope_against_artifacts(
        core_scope, artifact_hashes=art_hashes, evidence_hashes=ev_hashes
    )


def test_df126_invalid_and_legacy_samples_parity() -> None:
    valid = core.build_verification_scope(**_scope_kwargs())  # type: ignore[arg-type]
    bad_cases = [
        {**valid, "content_sha256": "0" * 64},
        {**valid, "verdict": "FAIL"},
        {**valid, "injected": True},
        {k: v for k, v in valid.items() if k != "not_checked"},
        {"schema_version": "99.0", "verdict": "PASS"},
    ]
    for bad in bad_cases:
        with pytest.raises(core.VerificationCoreError) as core_exc:
            core.validate_verification_scope(bad, verify_digest=True)
        with pytest.raises(df126_vs.VerificationScopeError) as df_exc:
            df126_vs.validate_verification_scope(bad, verify_digest=True)
        assert core_exc.value.code == df_exc.value.code

    legacy = {"verdict": "PASS", "n_paired": 12, "split": "held_out"}
    assert core.load_verification_conclusion(legacy) == df126_vs.load_verification_conclusion(legacy)
    assert core.load_verification_conclusion(legacy)["verdict"] == "UNVERIFIED"


@pytest.mark.skipif(os.name == "nt", reason="executable fake Lean fixture needs POSIX shebang")
def test_df138_receipt_integrity_parity_valid_and_tampered(tmp_path: Path) -> None:
    fake_lean = _write_fake_lean(tmp_path)
    spec = _lean_obligation_spec(lean_executable=fake_lean)
    receipt, _ = df138_gate.verify_lean4_obligation(
        tmp_path,
        "proj",
        proof_id=spec["proof_id"],
        claim_id=spec["claim_id"],
        invariant_id=spec["invariant_id"],
        theorem_name=spec["theorem_name"],
        lean_source=spec["lean_source"],
        lean_toolchain=spec["lean_toolchain"],
        lake_manifest_json=spec["lake_manifest_json"],
        expected_toolchain_sha256=spec["expected_toolchain_sha256"],
        expected_dependency_lock_sha256=spec["expected_dependency_lock_sha256"],
        expected_kernel_expr_sha256=spec["expected_kernel_expr_sha256"],
        evidence_ids=spec["evidence_ids"],
        expected_statement=spec["expected_statement"],
        expected_lean_version=spec["expected_lean_version"],
        lean_executable=fake_lean,
        opt_in=True,
    )

    mismatched_scope = dict(receipt["verification_scope"], verdict="FAIL")
    mismatched_scope["content_sha256"] = core.compute_scope_digest(mismatched_scope)

    cases = [
        ("valid", receipt, None),
        ("tampered_digest_field", {**receipt, "theorem_name": "other"}, None),
        (
            "resigned_custom_axiom",
            df138_broker.sign_broker_receipt(tmp_path, {**receipt, "axioms": ["propext", "evilAxiom"]}),
            None,
        ),
        (
            "resigned_mismatched_scope_verdict",
            df138_broker.sign_broker_receipt(tmp_path, {**receipt, "verification_scope": mismatched_scope}),
            None,
        ),
        (
            "tampered_scope_no_resign",
            {**receipt, "verification_scope": {**receipt["verification_scope"], "verdict": "FAIL"}},
            None,
        ),
        (
            "resigned_missing_statement_matches",
            df138_broker.sign_broker_receipt(tmp_path, {**receipt, "statement_matches": False}),
            None,
        ),
        (
            "resigned_kernel_replay_false",
            df138_broker.sign_broker_receipt(tmp_path, {**receipt, "kernel_replay_passed": False}),
            None,
        ),
        (
            "stale_implementation_hash",
            receipt,
            _sha("different-impl"),
        ),
    ]
    for name, candidate, impl_sha in cases:
        df_res = df138_gate.verify_proof_receipt_integrity(
            tmp_path, candidate, current_implementation_sha256=impl_sha
        )
        core_res = core.verify_proof_receipt_integrity(
            tmp_path, candidate, current_implementation_sha256=impl_sha
        )
        assert core_res == df_res, f"Mismatch on case {name}: core={core_res} df={df_res}"
        if name == "valid":
            assert core_res["effective_valid"] is True
        else:
            assert core_res["effective_valid"] is False

    # Also verify cross-signing parity: core-signed receipt validates identically under DF-138.
    core_signed = core.sign_broker_receipt(tmp_path, {k: v for k, v in receipt.items() if k != "broker_signature"})
    assert df138_broker.verify_broker_receipt(tmp_path, core_signed) is True
    assert df138_gate.verify_proof_receipt_integrity(tmp_path, core_signed)["effective_valid"] is True


def test_run_tamper_suite_catches_all_corrupted_samples() -> None:
    report = core.run_tamper_suite()
    assert report["passed"] is True
    assert report["false_passes"] == []
    assert report["total_probes"] >= 10
    assert report["caught_probes"] == report["total_probes"]
    ids = {p["probe_id"] for p in report["probes"]}
    assert {
        "scope_mutated_digest",
        "scope_flipped_verdict",
        "scope_swapped_input_digest",
        "scope_missing_not_checked",
        "scope_legacy_pass_record",
        "receipt_resigned_unauthorized_lean_axiom",
        "receipt_resigned_mismatched_scope_verdict",
        "receipt_resigned_missing_statement_matches",
        "lean_source_sorry_leak",
        "lean_source_comment_split_sorry",
    } <= ids


def test_check_bidirectional_parity_clean_and_synthetic_mismatches() -> None:
    clean = core.check_bidirectional_parity(repo_src=SRC_ROOT, run_subprocess_audit=True)
    assert clean["extraction_ready"] is True, clean
    assert clean["blocking_reasons"] == []
    assert clean["forward_parity"]["ok"] is True
    assert clean["reverse_parity"]["ok"] is True
    assert clean["import_audit"]["clean"] is True
    assert clean["tamper_suite"]["passed"] is True
    assert clean["checked_fixtures"] >= 10

    # Synthetic DF-126 mismatch -> extraction_ready must flip to False.
    class _MutatedDF126:
        @staticmethod
        def build_verification_scope(**kwargs):
            built = df126_vs.build_verification_scope(**kwargs)
            return {**built, "verdict": "FAIL" if built["verdict"] == "PASS" else "PASS"}

        @staticmethod
        def validate_verification_scope(record, *, verify_digest=True):
            return df126_vs.validate_verification_scope(record, verify_digest=verify_digest)

    bad_scope = core.check_bidirectional_parity(
        repo_src=SRC_ROOT, df126_module=_MutatedDF126(), run_subprocess_audit=False
    )
    assert bad_scope["extraction_ready"] is False
    assert bad_scope["forward_parity"]["ok"] is False
    assert bad_scope["blocking_reasons"]

    # Synthetic DF-138 mismatch -> extraction_ready must flip to False.
    bad_receipt = core.check_bidirectional_parity(
        repo_src=SRC_ROOT,
        df138_verifier=lambda _ws, _r, _h: {"effective_valid": "synthetic_mismatch"},
        run_subprocess_audit=False,
    )
    assert bad_receipt["extraction_ready"] is False
    assert any("forward_parity_mismatches" in r for r in bad_receipt["blocking_reasons"])

    # Synthetic forbidden import violation -> extraction_ready must flip to False.
    bad_import = core.check_bidirectional_parity(
        repo_src=SRC_ROOT,
        extra_import_violations=["dataforge_workbench.studio.models"],
        run_subprocess_audit=False,
    )
    assert bad_import["extraction_ready"] is False
    assert "forbidden_imports_detected" in bad_import["blocking_reasons"]


def test_evaluate_bundle_json_valid_and_fail_closed_rejections() -> None:
    scope = core.build_verification_scope(**_scope_kwargs())  # type: ignore[arg-type]
    bundle = {
        "schema_version": "1.0",
        "bundle_id": "bundle-df141",
        "requests": [
            {
                "request_id": "req-scope",
                "kind": "scope",
                "payload": scope,
                "artifact_hashes": {"base-model": _sha("base"), "cand-model": _sha("cand")},
                "evidence_hashes": {"eval_summary": _sha("eval-json")},
            },
            {"request_id": "req-tamper", "kind": "tamper_probe", "payload": {}},
        ],
    }
    raw_out = core.evaluate_bundle_json(json.dumps(bundle))
    report = json.loads(raw_out)
    assert report["schema_version"] == "1.0"
    assert report["bundle_id"] == "bundle-df141"
    assert report["verdict"] == "PASS"
    assert report["ok"] is True
    assert report["scope_check"]["count"] == 1
    assert report["tamper_probe"]["count"] == 1
    assert len(report["content_sha256"]) == 64

    # Fail-closed rejections:
    with pytest.raises(core.VerificationCoreError) as exc_bad_json:
        core.evaluate_bundle_json("{not json")
    assert exc_bad_json.value.code == "invalid_json"

    with pytest.raises(core.VerificationCoreError) as exc_nan:
        core.evaluate_bundle_json('{"schema_version":"1.0","bundle_id":"b","requests":[],"x":NaN}')
    assert exc_nan.value.code == "invalid_json"

    with pytest.raises(core.VerificationCoreError) as exc_inf:
        core.evaluate_bundle_json('{"schema_version":"1.0","bundle_id":"b","requests":[],"x":Infinity}')
    assert exc_inf.value.code == "invalid_json"

    with pytest.raises(core.VerificationCoreError) as exc_dup:
        core.evaluate_bundle_json('{"schema_version":"1.0","schema_version":"1.0"}')
    assert exc_dup.value.code == "invalid_json"

    with pytest.raises(core.VerificationCoreError) as exc_big:
        oversized = json.dumps({"schema_version": "1.0", "bundle_id": "x" * 2000, "requests": []})
        core.evaluate_bundle_json(oversized, max_bytes=256)
    assert exc_big.value.code == "payload_too_large"

    with pytest.raises(core.VerificationCoreError) as exc_ver:
        core.evaluate_bundle_json('{"schema_version":"9.9","bundle_id":"b","requests":[]}')
    assert exc_ver.value.code == "unsupported_schema_version"

    with pytest.raises(core.VerificationCoreError) as exc_root:
        core.evaluate_bundle_json("[1,2,3]")
    assert exc_root.value.code == "invalid_bundle"


def test_optional_runtime_absence_returns_honest_unverified(tmp_path: Path) -> None:
    def absent(_name: str) -> bool:
        return False

    sympy_res = core.verify_obligation(
        {
            "engine": "sympy",
            "claim_id": "c",
            "invariant_id": "i",
            "lhs_expr": "x + 0",
            "rhs_expr": "x",
            "evidence_ids": ["ev-1"],
            "opt_in": True,
        },
        workspace_root=tmp_path,
        runtime_probe=absent,
    )
    assert sympy_res["status"] == "unavailable"
    assert sympy_res["verdict"] == "UNVERIFIED"
    assert sympy_res["runtime_available"] is False
    assert sympy_res["reason_code"] == "sympy_not_installed"
    assert core.verify_proof_receipt_integrity(tmp_path, sympy_res["receipt"])["effective_valid"] is False

    z3_res = core.verify_obligation(
        {
            "engine": "z3",
            "claim_id": "c",
            "invariant_id": "i",
            "assumptions_smt2": "(declare-const x Int)",
            "claim_smt2": "(assert (not (= x x)))",
            "evidence_ids": ["ev-1"],
            "opt_in": True,
        },
        workspace_root=tmp_path,
        runtime_probe=absent,
    )
    assert z3_res["status"] == "unavailable"
    assert z3_res["verdict"] == "UNVERIFIED"
    assert z3_res["runtime_available"] is False
    assert z3_res["reason_code"] == "z3_not_installed"

    lean_res = core.verify_obligation(
        _lean_obligation_spec(),
        workspace_root=tmp_path,
        runtime_probe=absent,
        lean_executable=tmp_path / "missing" / "lean",
    )
    assert lean_res["status"] == "unavailable"
    assert lean_res["verdict"] == "UNVERIFIED"
    assert lean_res["runtime_available"] is False
    assert lean_res["reason_code"] == "runtime_unavailable"
    assert "lean_runtime_unavailable" in lean_res["receipt"]["verification_scope"]["not_checked"]

    # Fake Lean CLI success path returns proved & PASS with valid DF-126 scope and HMAC.
    if os.name == "nt":
        pytest.skip("executable fake Lean fixture needs POSIX shebang")
    fake_lean = _write_fake_lean(tmp_path)
    ok_lean = core.verify_obligation(
        _lean_obligation_spec(),
        workspace_root=tmp_path,
        lean_executable=fake_lean,
    )
    mismatch = core.verify_obligation(
        _lean_obligation_spec(lean_toolchain="leanprover/lean4:v4.16.0"),
        workspace_root=tmp_path,
        lean_executable=fake_lean,
    )
    assert mismatch["receipt"]["reason_code"] == "toolchain_version_mismatch"
    assert ok_lean["status"] == "proved"
    assert ok_lean["verdict"] == "PASS"
    assert ok_lean["runtime_available"] is True
    assert df138_gate.verify_proof_receipt_integrity(tmp_path, ok_lean["receipt"])["effective_valid"] is True

    # Ensure core-generated Lean 4 scope digest matches DF-126 validator cleanly.
    validated_by_df126 = df126_vs.validate_verification_scope(
        ok_lean["receipt"]["verification_scope"], verify_digest=True
    )
    assert validated_by_df126["verdict"] == "PASS"

    # Confirm spec_from_file_location check in case tests are moved standalone.
    assert importlib.util.spec_from_file_location("vc_check", CORE_MODULE_PATH) is not None
