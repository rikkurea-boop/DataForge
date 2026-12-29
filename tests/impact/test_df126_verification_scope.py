"""Unit tests for DF-126 pure-stdlib tamper-evident verification scope records."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from dataforge_workbench.impact import (
    VERIFICATION_SCOPE_SCHEMA_VERSION,
    ImpactGatePolicy,
    VerificationScopeError,
    attach_verification_scope,
    build_verification_scope,
    compute_scope_digest,
    compute_sha256_file,
    evaluate_impact_gate,
    load_verification_conclusion,
    validate_verification_scope,
    verify_scope_against_artifacts,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "src" / "dataforge_workbench" / "impact" / "verification_scope.py"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _valid_versions(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "app_version": "1.4.1",
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "model_sha256": _sha(b"model-weights"),
        "dataset_version": "held_out-2026-12",
        "evaluator_version": "paired-eval-1.0",
        "runtime_id": "mlx-metal-local",
    }
    base.update(overrides)
    return base


def _valid_scope(**overrides: object) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "method": "paired_eval",
        "inputs": [
            {"role": "baseline", "path_or_id": "base-model", "sha256": _sha(b"base"), "bytes": 4},
            {"role": "candidate", "path_or_id": "cand-model", "sha256": _sha(b"cand"), "bytes": 4},
        ],
        "versions": _valid_versions(),
        "assumptions": ["same_prompt_template", "deterministic_temperature_zero"],
        "sample_count": 24,
        "split": "held_out",
        "holdout_isolated": True,
        "not_checked": ["real_gpu_run", "vietnamese_ood"],
        "verdict": "PASS",
        "evidence_refs": [
            {"id": "eval_summary", "kind": "json_report", "sha256": _sha(b"eval-json")},
        ],
    }
    kwargs.update(overrides)
    return build_verification_scope(**kwargs)  # type: ignore[arg-type]


def _comparable_metrics() -> dict[str, object]:
    return {
        "status": "COMPARABLE",
        "n_paired": 24,
        "regression_rate": 0.0,
        "matrix": {"pass_to_pass": 17, "fail_to_pass": 6, "pass_to_fail": 0, "fail_to_fail": 1},
        "candidate_pass_rate": 23 / 24,
        "pass_rate_delta": 0.25,
        "mcnemar": {"p_value": 0.03125},
        "bootstrap_pass_rate": {"ci_low": 0.10, "ci_high": 0.42},
    }


def test_build_valid_scope_is_deterministic_and_roundtrips():
    s1 = _valid_scope()
    s2 = _valid_scope(
        inputs=[
            {"role": "candidate", "path_or_id": "cand-model", "sha256": _sha(b"cand"), "bytes": 4},
            {"role": "baseline", "path_or_id": "base-model", "sha256": _sha(b"base"), "bytes": 4},
        ],
        assumptions=["deterministic_temperature_zero", "same_prompt_template", "same_prompt_template"],
        not_checked=["vietnamese_ood", "real_gpu_run"],
    )

    assert s1["schema_version"] == VERIFICATION_SCOPE_SCHEMA_VERSION == "1.0"
    assert s1["legacy_format"] is False
    assert s1["content_sha256"] == s2["content_sha256"]
    assert len(s1["content_sha256"]) == 64
    assert s1 == s2
    assert s1["content_sha256"] == compute_scope_digest(s1)

    encoded = json.dumps(s1)
    decoded = json.loads(encoded)
    assert validate_verification_scope(decoded) == s1


def test_zero_assumptions_and_non_pass_without_evidence_allowed():
    scope = _valid_scope(
        assumptions=[],
        verdict="INCONCLUSIVE",
        evidence_refs=[],
        sample_count=0,
        holdout_isolated=False,
    )
    assert scope["assumptions"] == []
    assert scope["evidence_refs"] == []
    assert validate_verification_scope(scope)["verdict"] == "INCONCLUSIVE"


@pytest.mark.parametrize(
    ("overrides", "expected_code"),
    [
        ({"verdict": "PASS", "evidence_refs": []}, "evidence_missing"),
        ({"verdict": "MAYBE"}, "invalid_scope"),
        ({"method": ""}, "invalid_scope"),
        ({"method": "   "}, "invalid_scope"),
        ({"sample_count": -1}, "invalid_scope"),
        ({"sample_count": True}, "invalid_scope"),
        ({"sample_count": 3.5}, "invalid_scope"),
        ({"holdout_isolated": "yes"}, "invalid_scope"),
        ({"not_checked": "real_gpu_run"}, "invalid_scope"),
        ({"not_checked": [123]}, "invalid_scope"),
        ({"not_checked": ["ok", ""]}, "invalid_scope"),
        ({"assumptions": "only_one"}, "invalid_scope"),
        ({"versions": _valid_versions(model_sha256="A" * 64)}, "invalid_scope"),
        ({"versions": _valid_versions(model_sha256="deadbeef")}, "invalid_scope"),
        (
            {"versions": {k: v for k, v in _valid_versions().items() if k != "evaluator_version"}},
            "invalid_scope",
        ),
        (
            {"inputs": [{"role": "model", "path_or_id": "m", "sha256": "0" * 63}]},
            "invalid_scope",
        ),
        (
            {"inputs": [{"role": "model", "path_or_id": "m", "sha256": "0" * 64, "bytes": -5}]},
            "invalid_scope",
        ),
        (
            {"inputs": [{"role": "model", "path_or_id": "m", "sha256": "0" * 64, "extra": 1}]},
            "invalid_scope",
        ),
        (
            {"evidence_refs": [{"id": "e1", "kind": "log", "sha256": "Z" * 64}]},
            "invalid_scope",
        ),
        (
            {"evidence_refs": [{"id": "e1", "kind": "log", "sha256": "0" * 64, "extra": "x"}]},
            "invalid_scope",
        ),
    ],
)
def test_build_verification_scope_rejects_invalid_inputs(overrides, expected_code):
    with pytest.raises(VerificationScopeError) as exc_info:
        _valid_scope(**overrides)
    assert exc_info.value.code == expected_code


def test_tampered_record_rejected_by_digest_check():
    scope = _valid_scope()
    tampered = dict(scope)
    tampered["sample_count"] = 999

    with pytest.raises(VerificationScopeError) as exc_info:
        validate_verification_scope(tampered)
    assert exc_info.value.code == "digest_mismatch"

    with pytest.raises(VerificationScopeError) as load_exc:
        load_verification_conclusion(tampered)
    assert load_exc.value.code == "digest_mismatch"

    check = verify_scope_against_artifacts(tampered)
    assert check["ok"] is False
    assert check["reason"] == "digest_mismatch"
    assert check["content_sha256_valid"] is False

    bad_hex_digest = {**scope, "content_sha256": "not-a-sha"}
    check_bad = verify_scope_against_artifacts(bad_hex_digest)
    assert check_bad["ok"] is False
    assert check_bad["reason"] == "digest_mismatch"

    extra_key = {**scope, "injected": True}
    with pytest.raises(VerificationScopeError) as extra_exc:
        validate_verification_scope(extra_key)
    assert extra_exc.value.code == "invalid_scope"


def test_verify_scope_detects_modified_and_missing_temp_files(tmp_path):
    model_file = tmp_path / "candidate.bin"
    evidence_file = tmp_path / "eval_log.jsonl"
    model_file.write_bytes(b"weights-v1")
    evidence_file.write_text('{"id":0,"passed":true}\n', encoding="utf-8")

    model_sha, model_bytes = compute_sha256_file(model_file)
    ev_sha, _ = compute_sha256_file(evidence_file)

    scope = _valid_scope(
        inputs=[
            {
                "role": "candidate",
                "path_or_id": str(model_file),
                "sha256": model_sha,
                "bytes": model_bytes,
            }
        ],
        evidence_refs=[
            {
                "id": "eval_log",
                "kind": "jsonl",
                "sha256": ev_sha,
                "path": str(evidence_file),
            }
        ],
    )

    ok_result = verify_scope_against_artifacts(scope)
    assert ok_result["ok"] is True
    assert ok_result["reason"] == "ok"
    assert ok_result["checked_inputs"] == 1
    assert ok_result["checked_evidence"] == 1
    assert ok_result["content_sha256_valid"] is True

    # Modify actual input file bytes after signing (same length!).
    model_file.write_bytes(b"weights-v2")
    mod_result = verify_scope_against_artifacts(scope)
    assert mod_result["ok"] is False
    assert mod_result["reason"] == "artifact_modified"
    assert "artifact_modified" in mod_result["reasons"]

    # Explicit artifact_paths mapping catches modification too.
    mod_explicit = verify_scope_against_artifacts(
        scope,
        artifact_paths={str(model_file): model_file},
        evidence_paths={"eval_log": evidence_file},
    )
    assert mod_explicit["ok"] is False
    assert mod_explicit["reason"] == "artifact_modified"

    # Restore input file, delete evidence file -> evidence_missing.
    model_file.write_bytes(b"weights-v1")
    evidence_file.unlink()
    ev_missing = verify_scope_against_artifacts(scope)
    assert ev_missing["ok"] is False
    assert ev_missing["reason"] == "evidence_missing"

    # Delete input file -> artifact_missing.
    model_file.unlink()
    art_missing = verify_scope_against_artifacts(scope)
    assert art_missing["ok"] is False
    assert art_missing["reason"] == "artifact_missing"
    assert "evidence_missing" in art_missing["reasons"]


def test_verify_scope_with_hash_mappings():
    base_sha = _sha(b"base")
    cand_sha = _sha(b"cand")
    ev_sha = _sha(b"eval-json")
    scope = _valid_scope()

    ok = verify_scope_against_artifacts(
        scope,
        artifact_hashes={"base-model": base_sha, "cand-model": cand_sha},
        evidence_hashes={"eval_summary": ev_sha},
    )
    assert ok["ok"] is True

    missing_input = verify_scope_against_artifacts(
        scope,
        artifact_hashes={"base-model": base_sha},
        evidence_hashes={"eval_summary": ev_sha},
    )
    assert missing_input["ok"] is False
    assert missing_input["reason"] == "artifact_missing"

    missing_ev = verify_scope_against_artifacts(
        scope,
        artifact_hashes={"base-model": base_sha, "cand-model": cand_sha},
        evidence_hashes={},
    )
    assert missing_ev["ok"] is False
    assert missing_ev["reason"] == "evidence_missing"

    changed_ev = verify_scope_against_artifacts(
        scope,
        artifact_hashes={"base-model": base_sha, "cand-model": cand_sha},
        evidence_hashes={"eval_summary": _sha(b"tampered-eval")},
    )
    assert changed_ev["ok"] is False
    assert changed_ev["reason"] == "artifact_modified"


def test_load_legacy_conclusion_never_silently_promotes_pass():
    legacy_pass = {"verdict": "PASS", "n_paired": 40, "split": "held_out"}
    loaded = load_verification_conclusion(legacy_pass)

    assert loaded["legacy_format"] is True
    assert loaded["scope_complete"] is False
    assert loaded["eligible_for_auto_promotion"] is False
    assert loaded["legacy_verdict"] == "PASS"
    assert loaded["verdict"] == "UNVERIFIED"
    assert loaded["sample_count"] == 40
    assert loaded["split"] == "held_out"
    assert loaded["holdout_isolated"] is False
    assert loaded["content_sha256"] == ""
    assert "legacy_missing_scope" in loaded["not_checked"]
    assert "legacy_missing_evidence_hashes" in loaded["not_checked"]

    # Legacy records cannot pass artifact verification.
    ver = verify_scope_against_artifacts(loaded)
    assert ver["ok"] is False
    assert ver["reason"] == "legacy_format"

    # Legacy FAIL keeps FAIL but remains untrusted/incomplete.
    legacy_fail = {"gate_verdict": "FAIL"}
    loaded_fail = load_verification_conclusion(legacy_fail)
    assert loaded_fail["legacy_format"] is True
    assert loaded_fail["verdict"] == "FAIL"
    assert loaded_fail["scope_complete"] is False
    assert loaded_fail["eligible_for_auto_promotion"] is False
    assert "legacy_missing_sample_count" in loaded_fail["not_checked"]

    # Wrapped v1.0 record round-trips with full trust flags.
    scope = _valid_scope()
    wrapped = attach_verification_scope({"verdict": "PASS", "note": "ok"}, scope)
    assert wrapped["note"] == "ok"
    loaded_v1 = load_verification_conclusion(wrapped)
    assert loaded_v1["legacy_format"] is False
    assert loaded_v1["scope_complete"] is True
    assert loaded_v1["eligible_for_auto_promotion"] is True
    assert loaded_v1["verdict"] == "PASS"
    assert loaded_v1["content_sha256"] == scope["content_sha256"]

    # Malformed wrapped scope fails closed instead of falling back to legacy.
    with pytest.raises(VerificationScopeError):
        load_verification_conclusion({"verdict": "PASS", "verification_scope": {"verdict": "PASS"}})

    # Unsupported future schema_version fails closed.
    with pytest.raises(VerificationScopeError):
        load_verification_conclusion({"schema_version": "99.0", "verdict": "PASS"})


def test_evaluate_impact_gate_additive_verification_scope_hook():
    policy = ImpactGatePolicy(require_exact_release_artifact=False)

    # Without verification_scope, return shape stays strictly backward-compatible.
    baseline_gate = evaluate_impact_gate(_comparable_metrics(), policy=policy)
    assert baseline_gate["verdict"] == "PASS"
    assert "verification_scope" not in baseline_gate

    # Valid v1.0 scope attaches cleanly and keeps PASS.
    scope = _valid_scope()
    scoped_gate = evaluate_impact_gate(
        _comparable_metrics(), policy=policy, verification_scope=scope
    )
    assert scoped_gate["verdict"] == "PASS"
    assert scoped_gate["verification_scope"]["content_sha256"] == scope["content_sha256"]

    # Legacy scope downgrades PASS -> INCONCLUSIVE.
    legacy_gate = evaluate_impact_gate(
        _comparable_metrics(), policy=policy, verification_scope={"verdict": "PASS"}
    )
    assert legacy_gate["verdict"] == "INCONCLUSIVE"
    assert legacy_gate["exit_code"] == 2
    assert any("verification_scope_incomplete" in r for r in legacy_gate["reasons"])

    # Tampered scope downgrades PASS -> INCONCLUSIVE.
    tampered = {**scope, "sample_count": 1}
    tampered_gate = evaluate_impact_gate(
        _comparable_metrics(), policy=policy, verification_scope=tampered
    )
    assert tampered_gate["verdict"] == "INCONCLUSIVE"
    assert tampered_gate["exit_code"] == 2
    assert any("verification_scope_digest_mismatch" in r for r in tampered_gate["reasons"])


def test_verification_scope_module_is_pure_stdlib_and_studio_free():
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODULE_PATH))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports disallowed in pure-stdlib module"
            if node.module:
                imported_roots.add(node.module.split(".", 1)[0])

    assert imported_roots <= sys.stdlib_module_names
    assert "dataforge_workbench" not in imported_roots
    assert "apps" not in imported_roots

    probe = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('vs_standalone', {str(MODULE_PATH)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "bad = [m for m in sys.modules if m.startswith('dataforge_workbench') or m.startswith('apps')]\n"
        "assert not bad, bad\n"
        "print(mod.VERIFICATION_SCOPE_SCHEMA_VERSION)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip() == "1.0"
