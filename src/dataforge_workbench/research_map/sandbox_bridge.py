"""Tier 3 OS-contained sandbox bridge enforcing human/policy approval & Broker receipt signing."""

from __future__ import annotations

import hashlib
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..agent_sandbox.policy import AgentTokenScope, ToolCapabilityRule
from ..agent_sandbox.runner import SandboxedToolRunner as CoreSandboxedToolRunner
from ..agent_sandbox.runner import parse_strict_json_stdout
from .autonomy import verify_sandbox_auto_policy
from .compiler import (
    load_compile_artifact,
    mark_artifact_verified,
    record_policy_approval,
    verify_approval_active,
)
from .contracts import compute_spec_hash, evaluate_claim_ui_state
from .formal_gate import run_background_math_audit
from .receipt_broker import sign_broker_receipt
from .schema_v2 import canonical_bytes, valid_hash
from .skill_bundle import _prepare_exported_test_text, _safe_module_stem
from .store import ResearchMapStore
from .verification import (
    VerificationReceipt,
    digest_payload,
    required_checks_passed,
    sign_and_persist_verification_receipt,
)

DETERMINISM_CLASSES = (
    "exact_deterministic",
    "seed_controlled_cpu",
    "gpu_nondeterministic",
)

_TEST_HARNESS_TEMPLATE = """import contextlib
import importlib.util
import inspect
import io
import json
import pathlib
import re
import sys
import traceback
import unittest

sys.dont_write_bytecode = True

_TEST_PATH = pathlib.Path({test_path!r})
_COMPILE_DIR = str(_TEST_PATH.parent)
if _COMPILE_DIR not in sys.path:
    sys.path.insert(0, _COMPILE_DIR)


def _safe_key(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).strip("_")
    return cleaned[:96] or "test_case"


class _RecordingResult(unittest.TestResult):
    def __init__(self) -> None:
        super().__init__()
        self.outcomes: dict[str, str] = {{}}
        self.failed_cases: list[str] = []

    def addSuccess(self, test) -> None:
        super().addSuccess(test)
        self.outcomes[_safe_key(test.id())] = "passed"

    def addFailure(self, test, err) -> None:
        super().addFailure(test, err)
        key = _safe_key(test.id())
        self.outcomes[key] = "failed"
        self.failed_cases.append(f"{{key}}: {{err[0].__name__}}: {{err[1]}}")

    def addError(self, test, err) -> None:
        super().addError(test, err)
        key = _safe_key(test.id())
        self.outcomes[key] = "failed"
        self.failed_cases.append(f"{{key}}: {{err[0].__name__}}: {{err[1]}}")

    def addSkip(self, test, reason) -> None:
        super().addSkip(test, reason)
        self.outcomes[_safe_key(test.id())] = "skipped"


def _main() -> int:
    real_stdout = sys.stdout
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    outcomes: dict[str, str] = {{}}
    failed_cases: list[str] = []
    tests_run = 0
    failures = 0
    errors = 0
    import_failed = False

    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        try:
            spec = importlib.util.spec_from_file_location({mod_name!r}, _TEST_PATH)
            if spec is None or spec.loader is None:
                raise ImportError("Unable to load test module spec")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[{mod_name!r}] = mod
            spec.loader.exec_module(mod)
        except BaseException as exc:  # noqa: BLE001
            import_failed = True
            errors += 1
            tb = traceback.format_exception_only(type(exc), exc)[-1].strip()
            failed_cases.append(f"module_import: {{tb}}")
        else:
            suite = unittest.defaultTestLoader.loadTestsFromModule(mod)
            result = _RecordingResult()
            suite.run(result)
            outcomes.update(result.outcomes)
            failed_cases.extend(result.failed_cases)
            tests_run += result.testsRun
            failures += len(result.failures)
            errors += len(result.errors)

            for name, obj in list(vars(mod).items()):
                if not name.startswith("test_") or not inspect.isfunction(obj):
                    continue
                if getattr(obj, "__module__", None) != mod.__name__:
                    continue
                sig = inspect.signature(obj)
                required = [
                    p
                    for p in sig.parameters.values()
                    if p.default is inspect.Parameter.empty
                    and p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                ]
                if required:
                    continue
                key = _safe_key(name)
                tests_run += 1
                try:
                    obj()
                except AssertionError as exc:
                    failures += 1
                    outcomes[key] = "failed"
                    failed_cases.append(f"{{key}}: AssertionError: {{exc}}")
                except BaseException as exc:  # noqa: BLE001
                    errors += 1
                    outcomes[key] = "failed"
                    failed_cases.append(f"{{key}}: {{type(exc).__name__}}: {{exc}}")
                else:
                    outcomes[key] = "passed"

    top_level_only = (not import_failed) and tests_run == 0
    passed = sum(1 for status in outcomes.values() if status == "passed")
    checks: dict[str, str] = dict(outcomes)
    if import_failed or failures > 0 or errors > 0:
        checks["unit_tests"] = "failed"
    elif tests_run > 0:
        checks["unit_tests"] = "passed" if passed == tests_run else "failed"

    payload = {{
        "checks": checks,
        "test_summary": {{
            "tests_run": tests_run,
            "passed": passed,
            "failures": failures,
            "errors": errors,
            "top_level_assertions_only": top_level_only,
            "failed_cases": failed_cases[:20],
        }},
    }}
    real_stdout.write(json.dumps(payload, allow_nan=False))
    real_stdout.flush()
    return 0 if (not import_failed and failures == 0 and errors == 0) else 1


if __name__ == "__main__":
    raise SystemExit(_main())
"""


def build_env_fingerprint(determinism_class: str = "exact_deterministic") -> dict[str, Any]:
    if determinism_class not in DETERMINISM_CLASSES:
        raise ValueError(f"Unsupported determinism_class: {determinism_class}")
    payload = {
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "platform": sys.platform,
        "system": platform.system(),
        "machine": platform.machine(),
        "determinism_class": determinism_class,
    }
    return {
        **payload,
        "runtime_sha256": hashlib.sha256(canonical_bytes(payload)).hexdigest(),
    }


def _compute_artifact_code_hash(artifact: dict[str, Any], implementation_sha256: str) -> str:
    ast_hashes = sorted(
        {
            str(b.get("function_ast_hash"))
            for b in (artifact.get("symbol_bindings") or [])
            if isinstance(b, dict) and valid_hash(b.get("function_ast_hash"))
        }
    )
    if len(ast_hashes) == 1:
        return ast_hashes[0]
    if len(ast_hashes) > 1:
        return hashlib.sha256(canonical_bytes(ast_hashes)).hexdigest()
    return implementation_sha256


def _promote_verified_claims(
    workspace_root: Path,
    project_id: str,
    *,
    artifact: dict[str, Any],
    receipt: dict[str, Any],
) -> list[str]:
    """Sign claim broker receipts and promote eligible SPEC_LOCKED v2 claims to VERIFIED."""
    claim_ids = [
        str(cid) for cid in (artifact.get("claim_ids") or []) if isinstance(cid, str) and cid.strip()
    ]
    if not claim_ids:
        return []
    project_file = workspace_root / "research_map" / f"{project_id}.json"
    if not project_file.is_file() or project_file.is_symlink():
        return []
    store = ResearchMapStore(workspace_root)
    try:
        snapshot = store._read_snapshot(project_id)
    except (OSError, ValueError):
        return []
    if snapshot.get("store_version") != "2.0":
        return []

    code_hash = _compute_artifact_code_hash(artifact, str(receipt["implementation_sha256"]))
    with store._edit(project_id) as project:
        refs_by_id = {
            r["claim_id"]: r
            for r in (project.get("map", {}).get("fidelity_refs") or [])
            if isinstance(r, dict) and r.get("claim_id")
        }
        project_source_hash = str(
            project.get("map", {}).get("invalidation", {}).get("source_hash") or ""
        )
        promoted: list[str] = []
        for cid in dict.fromkeys(claim_ids):
            ref = refs_by_id.get(cid)
            if ref is None:
                continue
            try:
                record = store._claim(project, ref)
            except (OSError, ValueError):
                continue
            if not record.invalidation.source_hash and project_source_hash:
                record.invalidation.source_hash = project_source_hash
            record.invalidation.spec_hash = compute_spec_hash(record)
            expected_code = record.expected_hashes.function_ast_hash
            if expected_code and expected_code != code_hash:
                continue
            record.invalidation.function_ast_hash = code_hash
            inv_dict = asdict(record.invalidation)
            if not all(inv_dict.values()):
                continue
            ui_state, _reason = evaluate_claim_ui_state(record, receipt_verified=True)
            if ui_state != "VERIFIED":
                continue
            record.broker_receipt = sign_broker_receipt(
                workspace_root,
                {
                    "schema": "dataforge.claim_broker_receipt.v1",
                    "project_id": project_id,
                    "claim_id": record.claim_id,
                    "profile": record.profile,
                    "invalidation": inv_dict,
                    "verification_receipt_id": receipt["id"],
                    "artifact_id": artifact["artifact_id"],
                    "implementation_sha256": receipt["implementation_sha256"],
                    "stdout_sha256": receipt["stdout_sha256"],
                },
            )
            record.implementation_status = "verified"
            record.execution_status = "verified"
            saved_ref = store._save_claim(project, record)
            if saved_ref.get("ui_state") == "VERIFIED":
                promoted.append(record.claim_id)
        return promoted


class SandboxedResearchRunner:
    """Runs approved Paper2Exec verification scripts strictly offline via OS sandbox."""

    def __init__(self, workspace_root: Path | str, *, python_executable: str | None = None):
        self.workspace_root = Path(workspace_root).resolve()
        self.is_frozen_sidecar = (python_executable is None) and bool(getattr(sys, "frozen", False))
        self.python_executable = str(Path(python_executable or sys.executable).resolve())

    def execute_verified_artifact(
        self,
        project_id: str,
        artifact_id: str,
        *,
        timeout_s: float = 15.0,
        max_output_bytes: int = 131_072,
        determinism_class: str = "exact_deterministic",
    ) -> dict[str, Any]:
        artifact = load_compile_artifact(self.workspace_root, project_id, artifact_id)
        approved_ok, approval_reason = verify_approval_active(self.workspace_root, artifact)
        if not approved_ok:
            policy_ok, _policy_reason, active_policy = verify_sandbox_auto_policy(
                self.workspace_root,
                project_id,
                timeout_s=timeout_s,
                max_output_bytes=max_output_bytes,
            )
            if policy_ok and active_policy is not None and str(artifact.get("script_text") or "").strip():
                artifact = record_policy_approval(
                    self.workspace_root, project_id, artifact_id, policy=active_policy
                )
                approved_ok, approval_reason = verify_approval_active(self.workspace_root, artifact)
            if not approved_ok:
                raise PermissionError(f"Execution blocked: {approval_reason}")

        approval_obj = artifact.get("approval") or {}
        approval_mode = str(approval_obj.get("approval_mode") or "human")
        env_fp = build_env_fingerprint(determinism_class)
        raw_compile_dir = self.workspace_root / "research_map" / f"{project_id}.compile"
        if raw_compile_dir.is_symlink():
            raise ValueError("Unsafe compile directory")
        raw_compile_dir.mkdir(parents=True, exist_ok=True)
        compile_dir = raw_compile_dir.resolve()

        script_text = str(artifact.get("script_text") or "")
        test_text = str(artifact.get("test_text") or "")
        script_path = compile_dir / f"{artifact_id}.exec.py"
        if script_path.is_symlink():
            raise ValueError("Unsafe execution script path")
        script_path.write_text(script_text, encoding="utf-8")

        exec_flag = "--exec-sandbox-script" if self.is_frozen_sidecar else "-I"
        rule = ToolCapabilityRule(
            tool_name="paper2exec_verify",
            command_allowlist=((self.python_executable, exec_flag, "{read_path}"),),
            read_roots=(compile_dir,),
            write_roots=(),
            allow_network=False,
            timeout_s=timeout_s,
            max_output_bytes=max_output_bytes,
            allowed_env_keys=(),
        )
        token = AgentTokenScope(
            scope="tool_enabled",
            token_id=f"p2e-{artifact_id}",
            allowed_tools=("paper2exec_verify",),
        )
        result = CoreSandboxedToolRunner(self.workspace_root, (rule,)).run(
            "paper2exec_verify",
            token,
            (exec_flag, str(script_path)),
            timeout_s=timeout_s,
            network=False,
        )
        audit = result.get("audit") or {}
        if result.get("exit_code") is None:
            return {
                "verified": False,
                "approval_mode": approval_mode,
                "reason_code": audit.get("reason") or "sandbox_launch_failed",
                "sandbox_result": result,
                "env_fingerprint": env_fp,
                "receipt": None,
                "test_summary": None,
                "promoted_claims": [],
            }

        strict_output: dict[str, Any] | None = None
        parse_error: str | None = None
        if result["exit_code"] == 0 and not result.get("truncated"):
            if result["stdout"].strip() == "" and test_text.strip():
                strict_output = None
            else:
                try:
                    parsed = parse_strict_json_stdout(result["stdout"].encode("utf-8", errors="strict"))
                except (UnicodeEncodeError, ValueError) as exc:
                    parse_error = str(exc)
                else:
                    if isinstance(parsed, dict):
                        strict_output = parsed
                    else:
                        parse_error = "Expected JSON object stdout"

        test_result: dict[str, Any] | None = None
        test_checks: dict[str, str] = {}
        test_summary: dict[str, Any] | None = None
        test_parse_error: str | None = None
        tests_ran = False
        tests_passed = True

        if test_text.strip() and result["exit_code"] == 0 and not result.get("truncated") and parse_error is None:
            tests_ran = True
            mod_stem = _safe_module_stem(artifact_id, "operator")
            module_path = compile_dir / f"{mod_stem}.py"
            test_script_path = compile_dir / f"test_{mod_stem}.py"
            harness_path = compile_dir / f"_sandbox_test_harness_{mod_stem}.py"
            for candidate in (module_path, test_script_path, harness_path):
                if candidate.is_symlink():
                    raise ValueError("Unsafe test execution path")
            try:
                module_path.write_text(script_text, encoding="utf-8")
                prepared_test = _prepare_exported_test_text(test_text, mod_stem, script_text)
                test_script_path.write_text(prepared_test, encoding="utf-8")
                harness_code = _TEST_HARNESS_TEMPLATE.format(
                    test_path=str(test_script_path),
                    mod_name=f"p2e_test_{mod_stem}",
                )
                harness_path.write_text(harness_code, encoding="utf-8")
                test_result = CoreSandboxedToolRunner(self.workspace_root, (rule,)).run(
                    "paper2exec_verify",
                    token,
                    (exec_flag, str(harness_path)),
                    timeout_s=timeout_s,
                    network=False,
                )
            finally:
                for candidate in (harness_path, test_script_path, module_path):
                    candidate.unlink(missing_ok=True)

            if test_result.get("exit_code") is None:
                tests_passed = False
                test_parse_error = (test_result.get("audit") or {}).get("reason") or "sandbox_test_launch_failed"
            elif test_result.get("truncated"):
                tests_passed = False
                test_parse_error = "sandbox_test_output_truncated"
            else:
                try:
                    parsed_test = parse_strict_json_stdout(
                        test_result["stdout"].encode("utf-8", errors="strict")
                    )
                except (UnicodeEncodeError, ValueError) as exc:
                    tests_passed = False
                    test_parse_error = str(exc)
                else:
                    if isinstance(parsed_test, dict):
                        if isinstance(parsed_test.get("checks"), dict):
                            test_checks = {
                                str(k): str(v) for k, v in parsed_test["checks"].items()
                            }
                        if isinstance(parsed_test.get("test_summary"), dict):
                            test_summary = parsed_test["test_summary"]
                        tests_passed = (
                            test_result["exit_code"] == 0
                            and isinstance(test_summary, dict)
                            and int(test_summary.get("failures", 1)) == 0
                            and int(test_summary.get("errors", 1)) == 0
                        )
                    else:
                        tests_passed = False
                        test_parse_error = "Expected JSON object stdout from test harness"

        plan = artifact.get("verification_plan_payload") or {}
        explicit_required = tuple(plan.get("required_checks") or ())
        script_check_results: dict[str, str] = {}
        if isinstance(strict_output, dict) and isinstance(strict_output.get("checks"), dict):
            script_check_results = {
                str(k): str(v) for k, v in strict_output["checks"].items()
            }
        merged_checks = {**test_checks, **script_check_results}
        tests_count = int((test_summary or {}).get("tests_run") or 0)

        failure_reason: str | None = None
        if result["exit_code"] != 0 or result.get("truncated") or parse_error is not None:
            all_passed = False
            failure_reason = parse_error or "verification_checks_failed"
        elif explicit_required:
            checks_ok = required_checks_passed(explicit_required, merged_checks)
            all_passed = checks_ok and tests_passed
            effective_required = explicit_required
            if not all_passed:
                failure_reason = test_parse_error or (
                    "unit_tests_failed" if (checks_ok and not tests_passed) else "verification_checks_failed"
                )
        elif tests_ran and tests_count > 0:
            effective_required = tuple(sorted(test_checks.keys())) or ("unit_tests",)
            all_passed = tests_passed and required_checks_passed(effective_required, merged_checks)
            if not all_passed:
                failure_reason = test_parse_error or "unit_tests_failed"
        else:
            effective_required = ()
            all_passed = False
            failure_reason = test_parse_error or (
                "unit_tests_failed" if (tests_ran and not tests_passed) else "missing_required_checks_or_tests"
            )

        receipt_checks_source = effective_required if (explicit_required or (tests_ran and tests_count > 0)) else ()
        checks_list = [
            {"kind": name, "status": merged_checks.get(name, "missing")}
            for name in receipt_checks_source
        ]
        if not checks_list:
            checks_list = [
                {
                    "kind": "unit_tests" if tests_ran else "required_checks",
                    "status": test_checks.get("unit_tests", "unavailable"),
                }
            ]

        evidence_source = (
            test_result
            if (test_result is not None and result["stdout"].strip() == "" and test_result.get("exit_code") is not None)
            else result
        )
        receipt_id = f"vr-{artifact_id}-r{artifact['revision']}"
        receipt = VerificationReceipt(
            id=receipt_id,
            claim_ids=tuple(artifact.get("claim_ids") or ()),
            contract_sha256=digest_payload(artifact.get("contract_payload") or {}),
            evidence_manifest_sha256=digest_payload(artifact.get("symbol_bindings") or []),
            implementation_sha256=hashlib.sha256(script_text.encode("utf-8")).hexdigest(),
            verification_plan_sha256=digest_payload(plan),
            oracle_manifest_sha256=digest_payload(plan.get("oracle_ids") or []),
            runtime_sha256=env_fp["runtime_sha256"],
            stdout_sha256=evidence_source["stdout_sha256"],
            checks=checks_list,
            audit_receipt_ids=(str(audit.get("token_id") or token.token_id),),
            verdict="tested_against_spec" if all_passed else "failed",
        )
        signed_receipt = None
        promoted_claims: list[str] = []
        if all_passed:
            receipt.math_verification = run_background_math_audit(
                self.workspace_root, project_id, artifact=artifact, parsed_output=strict_output
            )
            signed_receipt, _ = sign_and_persist_verification_receipt(
                self.workspace_root, project_id, receipt
            )
            mark_artifact_verified(self.workspace_root, project_id, artifact_id, receipt_id)
            promoted_claims = _promote_verified_claims(
                self.workspace_root, project_id, artifact=artifact, receipt=signed_receipt
            )

        out_parsed = strict_output if strict_output is not None else (
            {"checks": merged_checks, "test_summary": test_summary} if test_summary is not None else None
        )
        return {
            "verified": all_passed,
            "approval_mode": approval_mode,
            "exit_code": evidence_source["exit_code"],
            "reason_code": "verified_with_broker_receipt" if all_passed else (failure_reason or "verification_checks_failed"),
            "stdout_sha256": evidence_source["stdout_sha256"],
            "stderr_sha256": evidence_source["stderr_sha256"],
            "stdout_byte_len": evidence_source["stdout_byte_len"],
            "stderr_byte_len": evidence_source["stderr_byte_len"],
            "parsed_output": out_parsed,
            "test_summary": test_summary,
            "promoted_claims": promoted_claims,
            "env_fingerprint": env_fp,
            "sandbox_audit": audit,
            "receipt": signed_receipt,
            "math_verification": receipt.math_verification,
        }
