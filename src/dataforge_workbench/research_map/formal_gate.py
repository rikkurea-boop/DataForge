"""Automatic math audit and explicit formal verification gates (P5.1 SymPy, P5.2 Z3, P5.3 Lean 4).

Pure-stdlib host controller: probes external tools offline only via importlib.util.find_spec
and shutil.which, NEVER auto-downloads or auto-installs dependencies, and executes external
solvers/checkers exclusively inside isolated subprocess sandboxes with allow_network=False.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..agent_sandbox.policy import AgentTokenScope, ToolCapabilityRule
from ..agent_sandbox.runner import SandboxedToolRunner as CoreSandboxedToolRunner
from ..agent_sandbox.runner import parse_strict_json_stdout
from ..impact.verification_scope import (
    VerificationScopeError,
    build_verification_scope,
    validate_verification_scope,
)
from ..studio.models import atomic_write_text
from .receipt_broker import sign_broker_receipt, verify_broker_receipt
from .schema import workspace_path
from .schema_v2 import canonical_bytes, check_id, valid_hash

ALLOWED_LEAN_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
FORBIDDEN_LEAN_TOKENS = (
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
    "native_decide",
    "csimp",
    "unsafeCast",
)
NUMERIC_DOMAIN_SCOPES = (
    "THEOREM_REAL_MODEL_ONLY",
    "IEEE754_BOUNDED",
    "EXACT_RATIONAL",
)
FORMAL_ENGINES = ("sympy", "z3", "lean4")

_ALLOWED_MATH_FUNCS = frozenset({"abs", "min", "max", "sqrt", "exp", "log", "sin", "cos"})
_FORBIDDEN_TOKEN_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in FORBIDDEN_LEAN_TOKENS) + r")\b"
)
_DANGEROUS_LEAN_DIRECTIVE_RE = re.compile(
    r"(?:^|[\s;])(?P<tok>#eval|#exec|run_meta|set_option)\b"
)
_LEAN_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*$")
_LEAN_VERSION_SEMVER_RE = re.compile(
    r"\bversion\s+([0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z._-]+)?)\b", re.IGNORECASE
)
_LEAN_TOOLCHAIN_SEMVER_RE = re.compile(
    r"(?:^|[:/])v?([0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z._-]+)?)$"
)
_LEAN_DECL_HEAD_RE = re.compile(
    r"(?:^|[\s;])(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*)"
)
_LEAN_SIG_TOKEN_RE = re.compile(
    r":=|->|<->|!=|<=|>=|[→↔∧∨¬∀∃≤≥≠(){}\[\]:=,;+\-*/<>^]|[^\s(){}\[\]:=,;+\-*/<>^→↔∧∨¬∀∃≤≥≠]+"
)
_LEAN_SORRY_WARNING_RE = re.compile(r"declaration\s+uses\s+['\"]?sorry['\"]?", re.IGNORECASE)
_LEAN_AXIOMS_LINE_RE = re.compile(
    r"^(?:(['\"])(?P<qname>[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*)\1"
    r"|(?P<name>[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*))\s+"
    r"(?P<clause>depends on axioms:\s*\[(?P<axioms>[^\]]*)\]|does not depend on any axioms)\s*$"
)
_LEAN_EXPECTED_STMT_HEADER_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*)\s*"
)


@dataclass
class ProofReceipt:
    id: str
    claim_id: str
    invariant_id: str
    engine: str
    evidence_ids: tuple[str, ...]
    evidence_manifest_sha256: str
    statement_sha256: str
    kernel_expr_sha256: str
    definition_closure_sha256: str
    proof_sha256: str
    toolchain: str
    toolchain_sha256: str
    dependency_lock_sha256: str
    mathlib_revision: str | None
    checker_sha256: str
    theorem_name: str
    axioms: tuple[str, ...]
    forbidden_axioms_detected: tuple[str, ...]
    non_vacuity_witness: str
    numeric_domain_scope: str
    implementation_binding: dict[str, Any] = field(default_factory=dict)
    sandbox_audit_id: str = ""
    statement_matches: bool = False
    kernel_replay_passed: bool = False
    proof_status: str = "unavailable"
    reason_code: str = ""
    lean_version: str = ""
    verification_scope: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("evidence_ids", "axioms", "forbidden_axioms_detected"):
            data[key] = list(data[key])
        return data


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def _validate_expr_ast(expr: str) -> None:
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("Expression must be a non-empty string")
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if isinstance(
            node,
            (
                ast.Expression,
                ast.BinOp,
                ast.UnaryOp,
                ast.BoolOp,
                ast.Compare,
                ast.Constant,
                ast.Name,
                ast.Load,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.Pow,
                ast.Mod,
                ast.USub,
                ast.UAdd,
                ast.And,
                ast.Or,
                ast.Not,
                ast.Eq,
                ast.NotEq,
                ast.Lt,
                ast.LtE,
                ast.Gt,
                ast.GtE,
            ),
        ):
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_MATH_FUNCS and not node.keywords:
            continue
        raise ValueError(f"Disallowed AST node in symbolic expression: {type(node).__name__}")


def _probe_binary(name: str) -> dict[str, Any]:
    path = shutil.which(name)
    if not path:
        return {"available": False, "status": "unavailable", "path_or_spec": None, "version": None}
    version = None
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=3, check=False)
        if out.returncode == 0:
            version = (out.stdout or out.stderr).strip().splitlines()[0][:120]
    except (OSError, subprocess.SubprocessError, IndexError, UnicodeError):
        version = None
    return {"available": True, "status": "available", "path_or_spec": name, "version": version}


def _probe_python_module(mod_name: str) -> dict[str, Any]:
    spec = importlib.util.find_spec(mod_name)
    if spec is None:
        return {"available": False, "status": "unavailable", "path_or_spec": None, "version": None}
    return {"available": True, "status": "available", "path_or_spec": mod_name, "version": "installed"}


def detect_formal_runtimes() -> dict[str, dict[str, Any]]:
    """Offline-only runtime detection; never downloads or installs packages."""
    return {
        "sympy": _probe_python_module("sympy"),
        "z3": _probe_python_module("z3"),
        "lean": _probe_binary("lean"),
        "lake": _probe_binary("lake"),
        "lean4checker": _probe_binary("lean4checker"),
        "comparator": _probe_binary("comparator"),
    }


def _proof_path(workspace_root: Path | str, project_id: str, proof_id: str) -> Path:
    pid = check_id(project_id)
    rid = check_id(proof_id)
    root = Path(workspace_root).resolve()
    directory = workspace_path(Path("research_map") / f"{pid}.fidelity" / "proofs", root)
    path = workspace_path(directory / f"{rid}.json", root)
    if directory.is_symlink() or path.is_symlink():
        raise ValueError("Unsafe proof receipt path")
    return path


def persist_proof_receipt(
    workspace_root: Path | str, project_id: str, receipt: ProofReceipt
) -> tuple[dict[str, Any], Path]:
    signed = sign_broker_receipt(workspace_root, receipt.to_dict())
    return signed, _write_signed_proof(workspace_root, project_id, signed)


def _write_signed_proof(workspace_root, project_id, signed):
    path = _proof_path(workspace_root, project_id, signed["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path,
        json.dumps(signed, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True),
    )
    return path


def list_proof_receipts(workspace_root: Path | str, project_id: str) -> list[dict[str, Any]]:
    pid = check_id(project_id)
    root = Path(workspace_root).resolve()
    directory = workspace_path(Path("research_map") / f"{pid}.fidelity" / "proofs", root)
    if directory.is_symlink() or not directory.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for entry in sorted(directory.glob("*.json")):
        if entry.is_symlink() or not entry.is_file():
            continue
        try:
            data = json.loads(entry.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            out.append(data)
    return out


def verify_proof_receipt_integrity(
    workspace_root: Path | str,
    receipt_dict: dict[str, Any],
    *,
    current_implementation_sha256: str | None = None,
) -> dict[str, Any]:
    broker_ok = verify_broker_receipt(workspace_root, receipt_dict)
    binding = dict(receipt_dict.get("implementation_binding") or {})
    binding_status = str(binding.get("binding_status") or "unbound")
    proof_status = receipt_dict.get("proof_status")
    effective_valid = broker_ok and proof_status == "proved"

    scope_raw = receipt_dict.get("verification_scope")
    scope_valid: bool | None = None
    if isinstance(scope_raw, dict) and scope_raw:
        try:
            validated_scope = validate_verification_scope(scope_raw, verify_digest=True)
            scope_valid = True
            if proof_status == "proved" and validated_scope["verdict"] != "PASS":
                scope_valid = False
        except VerificationScopeError:
            scope_valid = False
        if not scope_valid:
            effective_valid = False
    elif scope_raw not in (None, {}):
        scope_valid = False
        effective_valid = False

    if proof_status == "proved":
        if receipt_dict.get("statement_matches") is not True:
            effective_valid = False
        if receipt_dict.get("kernel_replay_passed") is not True:
            effective_valid = False
        if receipt_dict.get("forbidden_axioms_detected"):
            effective_valid = False
        if receipt_dict.get("engine") == "lean4":
            axioms = receipt_dict.get("axioms") or ()
            if any(a not in ALLOWED_LEAN_AXIOMS or a in FORBIDDEN_LEAN_TOKENS for a in axioms):
                effective_valid = False

    if current_implementation_sha256 is not None:
        recorded_impl = str(binding.get("implementation_sha256") or "")
        if not recorded_impl or recorded_impl != current_implementation_sha256:
            binding_status = "STALE_OR_FAILED"
            effective_valid = False
    return {
        "broker_signature_valid": broker_ok,
        "proof_status": proof_status,
        "binding_status": binding_status,
        "scope_valid": scope_valid,
        "lean_version": str(receipt_dict.get("lean_version") or ""),
        "effective_valid": effective_valid,
    }


def _check_evidence_ids(evidence_ids: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    cleaned = tuple(e.strip() for e in evidence_ids if isinstance(e, str) and e.strip())
    return cleaned


def _base_rejected(
    *,
    proof_id: str,
    claim_id: str,
    invariant_id: str,
    engine: str,
    evidence_ids: tuple[str, ...],
    theorem_name: str,
    status: str,
    reason_code: str,
    numeric_domain_scope: str = "THEOREM_REAL_MODEL_ONLY",
    implementation_binding: dict[str, Any] | None = None,
    axioms: tuple[str, ...] = (),
    forbidden: tuple[str, ...] = (),
    non_vacuity_witness: str = "",
    kernel_expr_sha256: str = "",
    statement_sha256: str = "",
    toolchain: str = "",
    toolchain_sha256: str = "",
    dependency_lock_sha256: str = "",
    lean_version: str = "",
    verification_scope: dict[str, Any] | None = None,
) -> ProofReceipt:
    return ProofReceipt(
        id=proof_id,
        claim_id=claim_id,
        invariant_id=invariant_id,
        engine=engine,
        evidence_ids=evidence_ids,
        evidence_manifest_sha256=_sha256_obj(list(evidence_ids)),
        statement_sha256=statement_sha256,
        kernel_expr_sha256=kernel_expr_sha256,
        definition_closure_sha256="",
        proof_sha256="",
        toolchain=toolchain,
        toolchain_sha256=toolchain_sha256,
        dependency_lock_sha256=dependency_lock_sha256,
        mathlib_revision=None,
        checker_sha256="",
        theorem_name=theorem_name,
        axioms=axioms,
        forbidden_axioms_detected=forbidden,
        non_vacuity_witness=non_vacuity_witness,
        numeric_domain_scope=numeric_domain_scope,
        implementation_binding=dict(implementation_binding or {"binding_status": "unbound"}),
        sandbox_audit_id="",
        statement_matches=False,
        kernel_replay_passed=False,
        proof_status=status,
        reason_code=reason_code,
        lean_version=lean_version,
        verification_scope=dict(verification_scope or {}),
    )


def _run_sandboxed_worker(
    workspace_root: Path,
    tool_name: str,
    argv: tuple[str, ...],
    *,
    read_roots: tuple[Path, ...] = (),
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    rule = ToolCapabilityRule(
        tool_name=tool_name,
        command_allowlist=(argv,),
        read_roots=read_roots,
        write_roots=(),
        allow_network=False,
        timeout_s=timeout_s,
        max_output_bytes=131_072,
    )
    runner = CoreSandboxedToolRunner(workspace_root, (rule,))
    token = AgentTokenScope(scope="tool_enabled", token_id=f"formal-{tool_name}", allowed_tools=(tool_name,))
    return runner.run(tool_name, token, argv[1:], timeout_s=timeout_s, network=False)


def verify_sympy_obligation(
    workspace_root: Path | str,
    project_id: str,
    *,
    proof_id: str = "proof-sympy",
    claim_id: str,
    invariant_id: str,
    lhs_expr: str,
    rhs_expr: str,
    evidence_ids: list[str] | tuple[str, ...],
    opt_in: bool = False,
    sandbox_available: bool = True,
    timeout_s: float = 10.0,
    worker_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], Path | None]:
    """P5.1 opt-in SymPy equivalence check using strict AST allowlist + isolated subprocess."""
    ev = _check_evidence_ids(evidence_ids)
    stmt_hash = _sha256_obj({"lhs": lhs_expr, "rhs": rhs_expr})
    if not opt_in:
        r = _base_rejected(proof_id=proof_id, claim_id=claim_id, invariant_id=invariant_id, engine="sympy", evidence_ids=ev, theorem_name=f"{lhs_expr} == {rhs_expr}", status="not_requested", reason_code="opt_in_required", statement_sha256=stmt_hash, numeric_domain_scope="EXACT_RATIONAL")
        return sign_broker_receipt(workspace_root, r.to_dict()), None
    if not ev:
        r = _base_rejected(proof_id=proof_id, claim_id=claim_id, invariant_id=invariant_id, engine="sympy", evidence_ids=ev, theorem_name=f"{lhs_expr} == {rhs_expr}", status="rejected", reason_code="missing_evidence_ids", statement_sha256=stmt_hash, numeric_domain_scope="EXACT_RATIONAL")
        return sign_broker_receipt(workspace_root, r.to_dict()), None
    if not sandbox_available:
        r = _base_rejected(proof_id=proof_id, claim_id=claim_id, invariant_id=invariant_id, engine="sympy", evidence_ids=ev, theorem_name=f"{lhs_expr} == {rhs_expr}", status="sandbox_unavailable", reason_code="sandbox_unavailable", statement_sha256=stmt_hash, numeric_domain_scope="EXACT_RATIONAL")
        return sign_broker_receipt(workspace_root, r.to_dict()), None
    _validate_expr_ast(lhs_expr)
    _validate_expr_ast(rhs_expr)

    if worker_runner is None:
        if importlib.util.find_spec("sympy") is None:
            r = _base_rejected(proof_id=proof_id, claim_id=claim_id, invariant_id=invariant_id, engine="sympy", evidence_ids=ev, theorem_name=f"{lhs_expr} == {rhs_expr}", status="unavailable", reason_code="sympy_not_installed", statement_sha256=stmt_hash, numeric_domain_scope="EXACT_RATIONAL")
            return sign_broker_receipt(workspace_root, r.to_dict()), None
        worker_code = (
            "import json, sympy as sp\n"
            "from sympy.parsing.sympy_parser import parse_expr\n"
            f"lhs = parse_expr({lhs_expr!r}, evaluate=False)\n"
            f"rhs = parse_expr({rhs_expr!r}, evaluate=False)\n"
            "ok = bool(sp.simplify(lhs - rhs) == 0)\n"
            "print(json.dumps({'status': 'proved' if ok else 'refuted', 'non_vacuity_witness': 'symbolic_diff_zero' if ok else ''}))\n"
        )
        raw = _run_sandboxed_worker(Path(workspace_root).resolve(), "formal_sympy", (sys.executable, "-I", "-c", worker_code), timeout_s=timeout_s)
        decision = (raw.get("audit") or {}).get("decision")
        if decision == "timed_out":
            outcome = {"status": "unknown", "reason_code": "timeout"}
        elif raw.get("exit_code") != 0:
            outcome = {"status": "unknown", "reason_code": (raw.get("audit") or {}).get("reason") or "worker_error"}
        else:
            outcome = parse_strict_json_stdout(raw["stdout"].encode("utf-8", errors="strict"))
    else:
        outcome = worker_runner({"lhs": lhs_expr, "rhs": rhs_expr, "timeout_s": timeout_s})

    status = str(outcome.get("status") or "unknown")
    if status == "timed_out":
        status = "unknown"
    receipt = ProofReceipt(
        id=proof_id,
        claim_id=claim_id,
        invariant_id=invariant_id,
        engine="sympy",
        evidence_ids=ev,
        evidence_manifest_sha256=_sha256_obj(list(ev)),
        statement_sha256=stmt_hash,
        kernel_expr_sha256=_sha256_obj({"lhs": lhs_expr, "rhs": rhs_expr}),
        definition_closure_sha256=stmt_hash,
        proof_sha256=_sha256_obj(outcome),
        toolchain="sympy",
        toolchain_sha256=_sha256_text("sympy"),
        dependency_lock_sha256="",
        mathlib_revision=None,
        checker_sha256="",
        theorem_name=f"{lhs_expr} == {rhs_expr}",
        axioms=(),
        forbidden_axioms_detected=(),
        non_vacuity_witness=str(outcome.get("non_vacuity_witness") or ""),
        numeric_domain_scope="EXACT_RATIONAL",
        implementation_binding={"binding_status": "symbolic_only"},
        sandbox_audit_id=str(outcome.get("sandbox_audit_id") or "sandbox-sympy"),
        statement_matches=(status == "proved"),
        kernel_replay_passed=(status == "proved"),
        proof_status=status,
        reason_code=str(outcome.get("reason_code") or status),
    )
    signed, path = persist_proof_receipt(workspace_root, project_id, receipt)
    return signed, path


def verify_z3_obligation(
    workspace_root: Path | str,
    project_id: str,
    *,
    proof_id: str = "proof-z3",
    claim_id: str,
    invariant_id: str,
    assumptions_smt2: str,
    claim_smt2: str,
    evidence_ids: list[str] | tuple[str, ...],
    opt_in: bool = False,
    sandbox_available: bool = True,
    timeout_s: float = 10.0,
    worker_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], Path | None]:
    """P5.2 opt-in Z3 SMT gate with mandatory 2-step non-vacuity check."""
    ev = _check_evidence_ids(evidence_ids)
    stmt_hash = _sha256_obj({"assumptions": assumptions_smt2, "claim": claim_smt2})
    if not opt_in:
        r = _base_rejected(proof_id=proof_id, claim_id=claim_id, invariant_id=invariant_id, engine="z3", evidence_ids=ev, theorem_name=invariant_id, status="not_requested", reason_code="opt_in_required", statement_sha256=stmt_hash)
        return sign_broker_receipt(workspace_root, r.to_dict()), None
    if not ev:
        r = _base_rejected(proof_id=proof_id, claim_id=claim_id, invariant_id=invariant_id, engine="z3", evidence_ids=ev, theorem_name=invariant_id, status="rejected", reason_code="missing_evidence_ids", statement_sha256=stmt_hash)
        return sign_broker_receipt(workspace_root, r.to_dict()), None
    if not sandbox_available:
        r = _base_rejected(proof_id=proof_id, claim_id=claim_id, invariant_id=invariant_id, engine="z3", evidence_ids=ev, theorem_name=invariant_id, status="sandbox_unavailable", reason_code="sandbox_unavailable", statement_sha256=stmt_hash)
        return sign_broker_receipt(workspace_root, r.to_dict()), None

    if worker_runner is None:
        if importlib.util.find_spec("z3") is None:
            r = _base_rejected(proof_id=proof_id, claim_id=claim_id, invariant_id=invariant_id, engine="z3", evidence_ids=ev, theorem_name=invariant_id, status="unavailable", reason_code="z3_not_installed", statement_sha256=stmt_hash)
            return sign_broker_receipt(workspace_root, r.to_dict()), None
        worker_code = (
            "import json, z3\n"
            f"a_src = {assumptions_smt2!r}\n"
            f"c_src = {claim_smt2!r}\n"
            "s1 = z3.Solver(); s1.set('timeout', 5000); s1.from_string(a_src)\n"
            "r1 = str(s1.check())\n"
            "if r1 == 'unsat':\n"
            "    print(json.dumps({'assumptions_check': 'unsat', 'negated_claim_check': 'skipped', 'witness': ''}))\n"
            "elif r1 != 'sat':\n"
            "    print(json.dumps({'assumptions_check': 'unknown', 'negated_claim_check': 'unknown', 'witness': ''}))\n"
            "else:\n"
            "    w = str(s1.model())[:400]\n"
            "    s2 = z3.Solver(); s2.set('timeout', 5000); s2.from_string(a_src + '\\n' + c_src)\n"
            "    r2 = str(s2.check())\n"
            "    print(json.dumps({'assumptions_check': 'sat', 'negated_claim_check': r2, 'witness': w, 'counterexample': str(s2.model())[:400] if r2 == 'sat' else ''}))\n"
        )
        raw = _run_sandboxed_worker(Path(workspace_root).resolve(), "formal_z3", (sys.executable, "-I", "-c", worker_code), timeout_s=timeout_s)
        decision = (raw.get("audit") or {}).get("decision")
        if decision == "timed_out":
            outcome = {"assumptions_check": "unknown", "negated_claim_check": "unknown", "reason_code": "timeout"}
        elif raw.get("exit_code") != 0:
            outcome = {"assumptions_check": "unknown", "negated_claim_check": "unknown", "reason_code": "worker_error"}
        else:
            outcome = parse_strict_json_stdout(raw["stdout"].encode("utf-8", errors="strict"))
    else:
        outcome = worker_runner({"assumptions_smt2": assumptions_smt2, "claim_smt2": claim_smt2, "timeout_s": timeout_s})

    a_check = str(outcome.get("assumptions_check") or "unknown")
    c_check = str(outcome.get("negated_claim_check") or "unknown")
    witness = str(outcome.get("witness") or outcome.get("non_vacuity_witness") or "")
    if a_check == "unsat":
        status, reason = "inconsistent_assumptions", "assumptions_unsat"
    elif a_check != "sat" or not witness:
        status, reason = "unknown", "missing_non_vacuity_witness" if a_check == "sat" else str(outcome.get("reason_code") or "assumptions_unknown")
    elif c_check == "unsat":
        status, reason = "proved", "verified_non_vacuous_unsat"
    elif c_check == "sat":
        status, reason = "refuted", "counterexample_found"
    else:
        status, reason = "unknown", str(outcome.get("reason_code") or "solver_unknown")

    receipt = ProofReceipt(
        id=proof_id,
        claim_id=claim_id,
        invariant_id=invariant_id,
        engine="z3",
        evidence_ids=ev,
        evidence_manifest_sha256=_sha256_obj(list(ev)),
        statement_sha256=stmt_hash,
        kernel_expr_sha256=stmt_hash,
        definition_closure_sha256=stmt_hash,
        proof_sha256=_sha256_obj(outcome),
        toolchain="z3",
        toolchain_sha256=_sha256_text("z3"),
        dependency_lock_sha256="",
        mathlib_revision=None,
        checker_sha256="",
        theorem_name=invariant_id,
        axioms=(),
        forbidden_axioms_detected=(),
        non_vacuity_witness=witness,
        numeric_domain_scope="EXACT_RATIONAL",
        implementation_binding={"binding_status": "smt_only"},
        sandbox_audit_id=str(outcome.get("sandbox_audit_id") or "sandbox-z3"),
        statement_matches=(status == "proved"),
        kernel_replay_passed=(status == "proved"),
        proof_status=status,
        reason_code=reason,
    )
    signed, path = persist_proof_receipt(workspace_root, project_id, receipt)
    return signed, path


def _strip_lean_comments_and_strings(source: str) -> tuple[str, str, list[str]]:
    """Lex Lean 4 comments (nested /- -/ and --) and string/char literals safely."""
    errors: list[str] = []
    if "\x00" in source:
        errors.append("nul_byte")
    spaced: list[str] = []
    collapsed: list[str] = []
    n = len(source)
    i = 0
    block_depth = 0
    in_line = False
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_line:
            if ch in ("\n", "\r"):
                in_line = False
                spaced.append(ch)
                collapsed.append(ch)
            else:
                spaced.append(" ")
            i += 1
            continue
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                spaced.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                spaced.append("  ")
                i += 2
            else:
                spaced.append("\n" if ch in ("\n", "\r") else " ")
                i += 1
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            spaced.append("  ")
            i += 2
            continue
        if ch == "-" and nxt == "/":
            errors.append("unbalanced_block_comment")
            spaced.append("  ")
            i += 2
            continue
        if ch == "-" and nxt == "-":
            in_line = True
            spaced.append("  ")
            i += 2
            continue
        if ch == '"':
            i += 1
            closed = False
            while i < n:
                sc = source[i]
                if sc == "\\":
                    i += 2
                    continue
                if sc == '"':
                    closed = True
                    i += 1
                    break
                i += 1
            if not closed:
                errors.append("unclosed_string_literal")
            spaced.append('""')
            collapsed.append('""')
            continue
        if ch == "'":
            prev = source[i - 1] if i > 0 else ""
            if not (prev.isalnum() or prev in ("_", "'")):
                if i + 2 < n and source[i + 1] != "\\" and source[i + 2] == "'":
                    spaced.append("''")
                    collapsed.append("''")
                    i += 3
                    continue
                if i + 3 < n and source[i + 1] == "\\" and source[i + 3] == "'":
                    spaced.append("''")
                    collapsed.append("''")
                    i += 4
                    continue
        spaced.append(ch)
        collapsed.append(ch)
        i += 1
    if block_depth > 0:
        errors.append("unbalanced_block_comment")
    return "".join(spaced), "".join(collapsed), sorted(set(errors))


def _scan_forbidden_lean_tokens(source: str) -> tuple[str, tuple[str, ...], list[str]]:
    """Return (live_code, forbidden_hits, lexer_errors)."""
    spaced, collapsed, lexer_errors = _strip_lean_comments_and_strings(source)
    hits: set[str] = set()
    for haystack in (source, spaced, collapsed):
        hits.update(_FORBIDDEN_TOKEN_RE.findall(haystack))
    for match in _DANGEROUS_LEAN_DIRECTIVE_RE.finditer(spaced):
        hits.add(match.group("tok"))
    for match in _DANGEROUS_LEAN_DIRECTIVE_RE.finditer(collapsed):
        hits.add(match.group("tok"))
    return spaced, tuple(sorted(hits)), lexer_errors


def _split_top_level_colon(signature: str) -> tuple[str, str] | None:
    """Split '<binders> : <type>' at the first top-level ':' outside delimiters."""
    depth = 0
    for idx, ch in enumerate(signature):
        if ch in ("(", "{", "["):
            depth += 1
        elif ch in (")", "}", "]") and depth > 0:
            depth -= 1
        elif ch == ":" and depth == 0:
            return signature[:idx].strip(), signature[idx + 1 :].strip()
    return None


def _extract_lean_theorems(live_code: str) -> list[tuple[str, str]]:
    """Extract (name, raw_signature) pairs for theorem/lemma declarations."""
    decls: list[tuple[str, str]] = []
    n = len(live_code)
    for match in _LEAN_DECL_HEAD_RE.finditer(live_code):
        name = match.group(1)
        idx = match.end()
        depth = 0
        end_idx = n
        while idx < n:
            ch = live_code[idx]
            if ch in ("(", "{", "["):
                depth += 1
            elif ch in (")", "}", "]") and depth > 0:
                depth -= 1
            elif depth == 0:
                if live_code.startswith(":=", idx):
                    end_idx = idx
                    break
                if (
                    live_code.startswith("where", idx)
                    and (idx == 0 or live_code[idx - 1].isspace())
                    and (idx + 5 == n or live_code[idx + 5].isspace() or live_code[idx + 5] == "\n")
                ):
                    end_idx = idx
                    break
            idx += 1
        sig = live_code[match.end() : end_idx].strip()
        decls.append((name, sig))
    return decls


def _tokenize_lean_signature(signature: str) -> list[str]:
    return _LEAN_SIG_TOKEN_RE.findall(signature)


def _normalize_expected_statement(
    theorem_name: str, expected_statement: str
) -> tuple[bool, list[str], str]:
    """Return (ok, canonical_tokens, normalized_signature) for an expected Lean statement."""
    live, _, lexer_errors = _strip_lean_comments_and_strings(expected_statement)
    if lexer_errors:
        return False, [], ""
    text = live.strip()
    if not text:
        return False, [], ""
    header = _LEAN_EXPECTED_STMT_HEADER_RE.match(text)
    if header:
        if header.group(1) != theorem_name:
            return False, [], ""
        text = text[header.end() :].strip()
    if ":=" in text:
        depth = 0
        for idx, ch in enumerate(text):
            if ch in ("(", "{", "["):
                depth += 1
            elif ch in (")", "}", "]") and depth > 0:
                depth -= 1
            elif depth == 0 and text.startswith(":=", idx):
                text = text[:idx].strip()
                break
    tokens = _tokenize_lean_signature(text)
    if not tokens:
        return False, [], ""
    return True, tokens, text


def _verify_expected_statement(
    theorem_name: str, live_code: str, expected_statement: str | None
) -> tuple[bool, str, list[str], str]:
    """Verify theorem declaration uniquely exists and matches expected statement tokens."""
    decls = [d for d in _extract_lean_theorems(live_code) if d[0] == theorem_name]
    if len(decls) != 1:
        return False, "statement_mismatch", [], ""
    actual_sig = decls[0][1]
    actual_tokens = _tokenize_lean_signature(actual_sig)
    if not actual_tokens:
        return False, "statement_mismatch", [], ""
    if expected_statement is None:
        return True, "ok", actual_tokens, actual_sig
    ok, expected_tokens, normalized_expected = _normalize_expected_statement(
        theorem_name, expected_statement
    )
    if not ok:
        return False, "statement_mismatch", actual_tokens, ""
    if actual_tokens == expected_tokens:
        return True, "ok", actual_tokens, normalized_expected
    # Allow omitting a leading ':' when caller passed bare proposition "True" vs ": True".
    if expected_tokens[0] != ":" and actual_tokens[0] == ":" and actual_tokens[1:] == expected_tokens:
        return True, "ok", actual_tokens, normalized_expected
    return False, "statement_mismatch", actual_tokens, ""


def _build_trusted_lean_wrapper(
    lean_source: str,
    theorem_name: str,
    normalized_expected_sig: str,
    nonce: str,
) -> str:
    """Build a trusted Lean 4 harness checking theorem type equality and axioms."""
    split = _split_top_level_colon(normalized_expected_sig)
    if split is None:
        expected_type = normalized_expected_sig.strip()
    else:
        binders, body = split
        if binders:
            expected_type = f"∀ {binders}, {body}"
        else:
            expected_type = body
    check_name = f"_df_stmt_check_{nonce}"
    return (
        f"{lean_source.rstrip()}\n\n"
        f"-- DATAFORGE_TRUSTED_STATEMENT_CHECK\n"
        f"theorem _root_.{check_name} : {expected_type} := @{theorem_name}\n"
        f"#print axioms {theorem_name}\n"
    )


def _extract_lean_semver(text: str) -> str:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if not first_line:
        return ""
    m = _LEAN_VERSION_SEMVER_RE.search(first_line)
    if m:
        return m.group(1)
    m2 = _LEAN_TOOLCHAIN_SEMVER_RE.search(first_line)
    if m2:
        return m2.group(1)
    return ""


def _lean_versions_match(actual_version_line: str, expected: str) -> bool:
    actual_clean = actual_version_line.strip()
    expected_clean = expected.strip()
    if not actual_clean or not expected_clean:
        return False
    if actual_clean == expected_clean:
        return True
    actual_ver = _extract_lean_semver(actual_clean)
    expected_ver = _extract_lean_semver(expected_clean)
    return bool(actual_ver and expected_ver and actual_ver == expected_ver)


def _parse_lean_axioms_output(output: str, theorem_name: str) -> tuple[bool, tuple[str, ...]]:
    """Parse Lean 4 `#print axioms <theorem_name>` output fail-closed."""
    matches: list[tuple[str, ...]] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        m = _LEAN_AXIOMS_LINE_RE.match(line)
        if not m:
            continue
        reported_name = m.group("qname") or m.group("name") or ""
        if reported_name != theorem_name:
            continue
        clause = m.group("clause") or ""
        if clause.startswith("does not depend"):
            matches.append(())
        else:
            raw_list = (m.group("axioms") or "").strip()
            if not raw_list:
                matches.append(())
            else:
                matches.append(tuple(item.strip() for item in raw_list.split(",") if item.strip()))
    if len(matches) != 1:
        return False, ()
    return True, matches[0]


def _sha256_file_if_possible(path: Path) -> str:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return ""


def _build_lean4_verification_scope(
    *,
    proof_id: str,
    claim_id: str,
    invariant_id: str,
    theorem_name: str,
    lean_source: str,
    lean_toolchain: str,
    tc_hash: str,
    lock_hash: str,
    stmt_hash: str,
    kernel_expr_sha256: str,
    checker_sha256: str,
    proof_sha256: str,
    evidence_ids: tuple[str, ...],
    numeric_domain_scope: str,
    proof_status: str,
    lean_version: str,
    expected_statement: str | None,
    expected_lean_version: str | None,
    axioms: tuple[str, ...],
    implementation_id: str,
    implementation_sha256: str,
    implementation_binding: dict[str, Any],
    assumptions: list[str] | tuple[str, ...],
    not_checked: list[str] | tuple[str, ...],
    executed: bool,
) -> dict[str, Any]:
    inputs: list[dict[str, str]] = [
        {"role": "lean_source", "path_or_id": theorem_name or "lean_source", "sha256": _sha256_text(lean_source)},
        {"role": "lean_toolchain", "path_or_id": "lean-toolchain", "sha256": tc_hash},
        {"role": "lake_manifest", "path_or_id": "lake-manifest.json", "sha256": lock_hash},
    ]
    if expected_statement is not None:
        inputs.append(
            {
                "role": "expected_statement",
                "path_or_id": theorem_name or "expected_statement",
                "sha256": _sha256_text(expected_statement),
            }
        )
    if implementation_sha256 and valid_hash(implementation_sha256):
        inputs.append(
            {
                "role": "implementation",
                "path_or_id": implementation_id or "implementation",
                "sha256": implementation_sha256,
            }
        )

    evidence_refs: list[dict[str, str]] = [
        {"id": eid, "kind": "obligation_evidence", "sha256": _sha256_text(eid)}
        for eid in evidence_ids
    ]
    if checker_sha256 and valid_hash(checker_sha256):
        evidence_refs.append({"id": "lean4-checker", "kind": "checker_digest", "sha256": checker_sha256})
    if proof_sha256 and valid_hash(proof_sha256) and proof_status == "proved":
        evidence_refs.append({"id": proof_id, "kind": "lean_proof_source", "sha256": proof_sha256})

    all_assumptions = [f"domain_scope:{numeric_domain_scope}", *(f"axiom:{a}" for a in axioms)]
    for item in assumptions:
        if isinstance(item, str) and item.strip():
            all_assumptions.append(item.strip())

    all_not_checked = [
        "runtime_implementation_equivalence",
        "gpu_behavior",
        "empirical_data_performance",
    ]
    if not executed:
        all_not_checked.extend(["kernel_replay", "statement_typecheck", "axiom_closure"])
    if proof_status == "unavailable":
        all_not_checked.append("lean_runtime_unavailable")
    if expected_statement is None and proof_status != "proved":
        all_not_checked.append("source_statement_signature")
    if expected_lean_version is None and not lean_version:
        all_not_checked.append("lean_version_unverified")
    if implementation_binding.get("binding_status") != "differentially_tested":
        all_not_checked.append("implementation_differential_binding")
    for item in not_checked:
        if isinstance(item, str) and item.strip():
            all_not_checked.append(item.strip())

    if proof_status == "proved":
        verdict = "PASS"
    elif proof_status in ("rejected", "dependency_mismatch", "inconsistent_assumptions"):
        verdict = "FAIL"
    elif proof_status in ("unavailable", "sandbox_unavailable", "not_requested"):
        verdict = "UNVERIFIED"
    else:
        verdict = "INCONCLUSIVE"

    versions: dict[str, str | None] = {
        "app_version": "dataforge",
        "model_id": f"formal:{claim_id}:{invariant_id}",
        "model_sha256": kernel_expr_sha256 if valid_hash(kernel_expr_sha256) else stmt_hash,
        "dataset_version": lock_hash[:16] if valid_hash(lock_hash) else "none",
        "evaluator_version": (lean_version or lean_toolchain or "lean4-unavailable")[:200],
        "runtime_id": lean_version[:200] if lean_version else None,
    }
    return build_verification_scope(
        method="lean4_kernel",
        inputs=inputs,
        versions=versions,
        assumptions=all_assumptions,
        sample_count=1 if executed else 0,
        split="formal_proof",
        holdout_isolated=executed,
        not_checked=all_not_checked,
        verdict=verdict,
        evidence_refs=evidence_refs,
    )


def _resolve_lean_binary(lean_executable: str | Path | None) -> Path | None:
    if lean_executable is not None:
        candidate = Path(lean_executable).expanduser()
        if candidate.is_file():
            try:
                resolved = candidate.resolve(strict=True)
            except OSError:
                return None
            return resolved if resolved.is_file() else None
        return None
    found = shutil.which("lean")
    if not found:
        return None
    candidate = Path(found)
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return None
    return resolved if resolved.is_file() else None


def verify_lean4_obligation(
    workspace_root: Path | str,
    project_id: str,
    *,
    proof_id: str = "proof-lean4",
    claim_id: str,
    invariant_id: str,
    theorem_name: str,
    lean_source: str,
    lean_toolchain: str,
    lake_manifest_json: str,
    expected_toolchain_sha256: str,
    expected_dependency_lock_sha256: str,
    expected_kernel_expr_sha256: str,
    evidence_ids: list[str] | tuple[str, ...],
    mathlib_revision: str | None = None,
    numeric_domain_scope: str = "THEOREM_REAL_MODEL_ONLY",
    implementation_id: str = "",
    implementation_sha256: str = "",
    verification_receipt: dict[str, Any] | None = None,
    opt_in: bool = False,
    sandbox_available: bool = True,
    build_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    kernel_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    expected_statement: str | None = None,
    expected_lean_version: str | None = None,
    lean_executable: str | Path | None = None,
    timeout_s: float = 15.0,
    assumptions: list[str] | tuple[str, ...] = (),
    not_checked: list[str] | tuple[str, ...] = (),
) -> tuple[dict[str, Any], Path | None]:
    """P5.3 opt-in Lean 4 Proof Gate with trusted statement, version, axiom, and CLI checks."""
    ev = _check_evidence_ids(evidence_ids)
    if numeric_domain_scope not in NUMERIC_DOMAIN_SCOPES:
        raise ValueError(f"Invalid numeric_domain_scope: {numeric_domain_scope}")
    tc_hash = _sha256_text(lean_toolchain)
    lock_hash = _sha256_text(lake_manifest_json)
    stmt_hash = _sha256_text(f"{theorem_name}\n{lean_source}")

    def _scope_for(
        *,
        status: str,
        lean_version: str = "",
        kernel_expr_sha256: str = "",
        checker_sha256: str = "",
        proof_sha256: str = "",
        axioms: tuple[str, ...] = (),
        binding: dict[str, Any] | None = None,
        executed: bool = False,
    ) -> dict[str, Any]:
        return _build_lean4_verification_scope(
            proof_id=proof_id,
            claim_id=claim_id,
            invariant_id=invariant_id,
            theorem_name=theorem_name,
            lean_source=lean_source,
            lean_toolchain=lean_toolchain,
            tc_hash=tc_hash,
            lock_hash=lock_hash,
            stmt_hash=stmt_hash,
            kernel_expr_sha256=kernel_expr_sha256,
            checker_sha256=checker_sha256,
            proof_sha256=proof_sha256,
            evidence_ids=ev,
            numeric_domain_scope=numeric_domain_scope,
            proof_status=status,
            lean_version=lean_version,
            expected_statement=expected_statement,
            expected_lean_version=expected_lean_version,
            axioms=axioms,
            implementation_id=implementation_id,
            implementation_sha256=implementation_sha256,
            implementation_binding=binding or {"binding_status": "unbound"},
            assumptions=assumptions,
            not_checked=not_checked,
            executed=executed,
        )

    def _reject(
        status: str,
        reason_code: str,
        *,
        forbidden: tuple[str, ...] = (),
        axioms: tuple[str, ...] = (),
        lean_version: str = "",
        executed: bool = False,
        kernel_expr_sha256: str = "",
    ) -> tuple[dict[str, Any], None]:
        scope = _scope_for(
            status=status,
            lean_version=lean_version,
            kernel_expr_sha256=kernel_expr_sha256,
            axioms=axioms,
            executed=executed,
        )
        r = _base_rejected(
            proof_id=proof_id,
            claim_id=claim_id,
            invariant_id=invariant_id,
            engine="lean4",
            evidence_ids=ev,
            theorem_name=theorem_name,
            status=status,
            reason_code=reason_code,
            numeric_domain_scope=numeric_domain_scope,
            statement_sha256=stmt_hash,
            kernel_expr_sha256=kernel_expr_sha256,
            toolchain=lean_toolchain,
            toolchain_sha256=tc_hash,
            dependency_lock_sha256=lock_hash,
            axioms=axioms,
            forbidden=forbidden,
            lean_version=lean_version,
            verification_scope=scope,
        )
        return sign_broker_receipt(workspace_root, r.to_dict()), None

    def _build_binding() -> dict[str, Any]:
        binding_status = "unbound"
        receipt_id = None
        if implementation_sha256:
            if (
                isinstance(verification_receipt, dict)
                and verify_broker_receipt(workspace_root, verification_receipt)
                and verification_receipt.get("verdict") == "tested_against_spec"
                and verification_receipt.get("implementation_sha256") == implementation_sha256
            ):
                binding_status = "differentially_tested"
                receipt_id = verification_receipt.get("id")
            else:
                binding_status = "STALE_OR_FAILED"
        return {
            "implementation_id": implementation_id,
            "implementation_sha256": implementation_sha256,
            "binding_status": binding_status,
            "verification_receipt_id": receipt_id,
        }

    if not opt_in:
        return _reject("not_requested", "opt_in_required")
    if not ev:
        return _reject("rejected", "missing_evidence_ids")
    if not sandbox_available:
        return _reject("sandbox_unavailable", "sandbox_unavailable")
    if (
        not valid_hash(expected_toolchain_sha256)
        or not valid_hash(expected_dependency_lock_sha256)
        or not valid_hash(expected_kernel_expr_sha256)
    ):
        return _reject("rejected", "missing_pinned_hashes")
    if tc_hash != expected_toolchain_sha256 or lock_hash != expected_dependency_lock_sha256:
        return _reject("dependency_mismatch", "toolchain_or_manifest_hash_mismatch")

    live_code, forbidden_hits, lexer_errors = _scan_forbidden_lean_tokens(lean_source)
    if lexer_errors:
        return _reject("rejected", "malformed_lean_source", forbidden=tuple(lexer_errors))
    if forbidden_hits:
        return _reject("rejected", "forbidden_lean_token", forbidden=forbidden_hits)

    stmt_ok, stmt_reason, stmt_tokens, normalized_expected_sig = _verify_expected_statement(
        theorem_name, live_code, expected_statement
    )
    if expected_statement is not None and not stmt_ok:
        return _reject("rejected", stmt_reason)

    # Real Lean 4 CLI path when custom build/kernel runners are not both injected.
    if build_runner is None or kernel_runner is None:
        lean_path = _resolve_lean_binary(lean_executable)
        if lean_path is None:
            return _reject("unavailable", "runtime_unavailable")
        if not _LEAN_IDENT_RE.fullmatch(theorem_name):
            return _reject("rejected", "statement_mismatch")
        if expected_statement is None:
            return _reject("rejected", "missing_expected_statement")

        ws_root = Path(workspace_root).resolve()
        lean_dir = lean_path.parent.resolve()
        checker_sha256 = _sha256_file_if_possible(lean_path)
        ver_res = _run_sandboxed_worker(
            ws_root,
            "formal_lean4_version",
            (str(lean_path), "--version"),
            read_roots=(lean_dir,),
            timeout_s=min(float(timeout_s), 10.0),
        )
        ver_decision = (ver_res.get("audit") or {}).get("decision")
        if ver_decision == "timed_out":
            return _reject("unknown", "lean_version_timeout")
        if ver_decision == "denied":
            return _reject("sandbox_unavailable", (ver_res.get("audit") or {}).get("reason") or "sandbox_launch_failed")
        ver_lines = (ver_res.get("stdout") or ver_res.get("stderr") or "").strip().splitlines()
        actual_lean_version = ver_lines[0][:200].strip() if ver_lines else ""
        if ver_res.get("exit_code") != 0 or not actual_lean_version:
            return _reject("rejected", "lean_version_check_failed", lean_version=actual_lean_version)

        pinned_version = lean_toolchain if _extract_lean_semver(lean_toolchain) else None
        if any(
            target and not _lean_versions_match(actual_lean_version, target)
            for target in (pinned_version, expected_lean_version)
        ):
            return _reject(
                "dependency_mismatch",
                "toolchain_version_mismatch",
                lean_version=actual_lean_version,
                executed=True,
            )

        nonce = _sha256_text(f"{proof_id}:{theorem_name}:{stmt_hash}")[:12]
        wrapper_source = _build_trusted_lean_wrapper(
            lean_source, theorem_name, normalized_expected_sig, nonce
        )
        canonical_expr_hash = _sha256_text(f"{theorem_name}\n{' '.join(stmt_tokens)}")
        with tempfile.TemporaryDirectory(prefix="df_lean4_") as tmp_dir:
            run_dir = Path(tmp_dir).resolve()
            wrapper_path = run_dir / f"check_{nonce}.lean"
            wrapper_path.write_text(wrapper_source, encoding="utf-8")
            cli_res = _run_sandboxed_worker(
                ws_root,
                "formal_lean4_check",
                (str(lean_path), str(wrapper_path)),
                read_roots=(run_dir, lean_dir),
                timeout_s=float(timeout_s),
            )

        cli_decision = (cli_res.get("audit") or {}).get("decision")
        if cli_decision == "timed_out":
            return _reject(
                "unknown",
                "lean_timeout",
                lean_version=actual_lean_version,
                executed=True,
                kernel_expr_sha256=canonical_expr_hash,
            )
        if cli_decision == "denied":
            return _reject(
                "sandbox_unavailable",
                (cli_res.get("audit") or {}).get("reason") or "sandbox_launch_failed",
                lean_version=actual_lean_version,
            )

        stdout_text = str(cli_res.get("stdout") or "")
        stderr_text = str(cli_res.get("stderr") or "")
        combined_text = f"{stdout_text}\n{stderr_text}"
        check_marker = f"_df_stmt_check_{nonce}"
        if cli_res.get("exit_code") != 0:
            if check_marker in combined_text:
                return _reject(
                    "rejected",
                    "statement_mismatch",
                    lean_version=actual_lean_version,
                    executed=True,
                    kernel_expr_sha256=canonical_expr_hash,
                )
            if _LEAN_SORRY_WARNING_RE.search(combined_text):
                return _reject(
                    "rejected",
                    "forbidden_lean_token",
                    forbidden=("sorry",),
                    lean_version=actual_lean_version,
                    executed=True,
                    kernel_expr_sha256=canonical_expr_hash,
                )
            return _reject(
                "rejected",
                "lean_check_failed",
                lean_version=actual_lean_version,
                executed=True,
                kernel_expr_sha256=canonical_expr_hash,
            )

        if _LEAN_SORRY_WARNING_RE.search(combined_text):
            return _reject(
                "rejected",
                "forbidden_lean_token",
                forbidden=("sorry",),
                lean_version=actual_lean_version,
                executed=True,
                kernel_expr_sha256=canonical_expr_hash,
            )

        parsed_ok, axioms = _parse_lean_axioms_output(stdout_text, theorem_name)
        if not parsed_ok:
            return _reject(
                "rejected",
                "missing_axiom_report",
                lean_version=actual_lean_version,
                executed=True,
                kernel_expr_sha256=canonical_expr_hash,
            )
        bad_axioms = tuple(
            sorted(
                {a for a in axioms if a not in ALLOWED_LEAN_AXIOMS or a in FORBIDDEN_LEAN_TOKENS}
            )
        )
        if bad_axioms:
            return _reject(
                "rejected",
                "forbidden_or_custom_axiom",
                axioms=axioms,
                forbidden=bad_axioms,
                lean_version=actual_lean_version,
                executed=True,
                kernel_expr_sha256=canonical_expr_hash,
            )

        binding = _build_binding()
        proof_sha256 = _sha256_text(lean_source)
        scope = _scope_for(
            status="proved",
            lean_version=actual_lean_version,
            kernel_expr_sha256=canonical_expr_hash,
            checker_sha256=checker_sha256,
            proof_sha256=proof_sha256,
            axioms=axioms,
            binding=binding,
            executed=True,
        )
        receipt = ProofReceipt(
            id=proof_id,
            claim_id=claim_id,
            invariant_id=invariant_id,
            engine="lean4",
            evidence_ids=ev,
            evidence_manifest_sha256=_sha256_obj(list(ev)),
            statement_sha256=stmt_hash,
            kernel_expr_sha256=canonical_expr_hash,
            definition_closure_sha256=_sha256_obj({"wrapper": wrapper_source, "axioms": list(axioms)}),
            proof_sha256=proof_sha256,
            toolchain=lean_toolchain,
            toolchain_sha256=tc_hash,
            dependency_lock_sha256=lock_hash,
            mathlib_revision=mathlib_revision,
            checker_sha256=checker_sha256,
            theorem_name=theorem_name,
            axioms=axioms,
            forbidden_axioms_detected=(),
            non_vacuity_witness=f"lean4_kernel_axioms:{','.join(axioms) or 'none'}",
            numeric_domain_scope=numeric_domain_scope,
            implementation_binding=binding,
            sandbox_audit_id=str((cli_res.get("audit") or {}).get("audit_id") or "sandbox-lean4"),
            statement_matches=True,
            kernel_replay_passed=True,
            proof_status="proved",
            reason_code="kernel_verified",
            lean_version=actual_lean_version,
            verification_scope=scope,
        )
        signed, path = persist_proof_receipt(workspace_root, project_id, receipt)
        return signed, path

    # Tier A: Offline Build / Elaborate (injected runner path)
    tier_a = build_runner(
        {
            "theorem_name": theorem_name,
            "lean_source": lean_source,
            "lean_toolchain": lean_toolchain,
            "allow_network": False,
        }
    )
    a_status = str(tier_a.get("status") or "unknown")
    reported_version = str(tier_a.get("lean_version") or "").strip()[:200]
    if a_status in ("timed_out", "unknown"):
        return _reject("unknown", "tier_a_timeout_or_unknown", lean_version=reported_version, executed=True)
    if a_status != "ok":
        return _reject("rejected", f"tier_a_failed:{a_status}", lean_version=reported_version, executed=True)
    if expected_lean_version is not None and reported_version and not _lean_versions_match(reported_version, expected_lean_version):
        return _reject("dependency_mismatch", "toolchain_version_mismatch", lean_version=reported_version, executed=True)

    # Tier B: Independent Minimal Kernel Replay & Axiom Closure Audit
    tier_b = kernel_runner(
        {
            "theorem_name": theorem_name,
            "build_artifact_sha256": str(tier_a.get("artifact_sha256") or ""),
            "allow_network": False,
        }
    )
    b_status = str(tier_b.get("status") or "unknown")
    b_version = str(tier_b.get("lean_version") or reported_version).strip()[:200]
    if b_status in ("timed_out", "unknown"):
        return _reject("unknown", "tier_b_timeout_or_unknown", lean_version=b_version, executed=True)
    if expected_lean_version is not None and b_version and not _lean_versions_match(b_version, expected_lean_version):
        return _reject("dependency_mismatch", "toolchain_version_mismatch", lean_version=b_version, executed=True)

    actual_theorem = str(tier_b.get("theorem_name") or "")
    actual_kernel_hash = str(tier_b.get("kernel_expr_sha256") or "")
    axioms = tuple(str(a) for a in (tier_b.get("axioms") or ()))
    bad_axioms = tuple(
        sorted(
            {
                a
                for a in axioms
                if a not in ALLOWED_LEAN_AXIOMS or a in FORBIDDEN_LEAN_TOKENS
            }
        )
    )
    witness = str(tier_b.get("non_vacuity_witness") or "").strip()
    replay_ok = tier_b.get("kernel_replay_passed") is True
    assumptions_consistent = tier_b.get("assumptions_consistent", True) is True

    binding = _build_binding()

    if not assumptions_consistent:
        status, reason = "inconsistent_assumptions", "contradictory_assumptions"
    elif bad_axioms:
        status, reason = "rejected", "forbidden_or_custom_axiom"
    elif actual_theorem != theorem_name:
        status, reason = "rejected", "theorem_name_mismatch"
    elif actual_kernel_hash != expected_kernel_expr_sha256:
        status, reason = "rejected", "kernel_expr_sha256_mismatch"
    elif not witness:
        status, reason = "rejected", "missing_non_vacuity_witness"
    elif not replay_ok:
        status, reason = "rejected", "kernel_replay_failed"
    else:
        status, reason = "proved", "kernel_verified"

    proof_sha256 = _sha256_text(lean_source)
    checker_sha256 = str(tier_b.get("checker_sha256") or "")
    scope = _scope_for(
        status=status,
        lean_version=b_version,
        kernel_expr_sha256=actual_kernel_hash,
        checker_sha256=checker_sha256,
        proof_sha256=proof_sha256,
        axioms=axioms,
        binding=binding,
        executed=True,
    )
    receipt = ProofReceipt(
        id=proof_id,
        claim_id=claim_id,
        invariant_id=invariant_id,
        engine="lean4",
        evidence_ids=ev,
        evidence_manifest_sha256=_sha256_obj(list(ev)),
        statement_sha256=stmt_hash,
        kernel_expr_sha256=actual_kernel_hash,
        definition_closure_sha256=str(tier_b.get("definition_closure_sha256") or ""),
        proof_sha256=proof_sha256,
        toolchain=lean_toolchain,
        toolchain_sha256=tc_hash,
        dependency_lock_sha256=lock_hash,
        mathlib_revision=mathlib_revision,
        checker_sha256=checker_sha256,
        theorem_name=actual_theorem or theorem_name,
        axioms=axioms,
        forbidden_axioms_detected=bad_axioms,
        non_vacuity_witness=witness,
        numeric_domain_scope=numeric_domain_scope,
        implementation_binding=binding,
        sandbox_audit_id=str(tier_b.get("sandbox_audit_id") or tier_a.get("sandbox_audit_id") or ""),
        statement_matches=(actual_theorem == theorem_name and actual_kernel_hash == expected_kernel_expr_sha256),
        kernel_replay_passed=replay_ok,
        proof_status=status,
        reason_code=reason,
        lean_version=b_version,
        verification_scope=scope,
    )
    signed, path = persist_proof_receipt(workspace_root, project_id, receipt)
    return signed, path


def _numeric_checks(source):
    from .exact_oracle import check_simplex_sum, compare_exact_vs_float64

    extra = source.get("math_checks", [])
    for item in [source, *(extra if isinstance(extra, list) else [extra])]:
        if not isinstance(item, dict):
            yield {"kind": "math_checks", "status": "warning"}
            continue
        inputs = dict(item)
        if item is not source and "algorithm_id" in item:
            inputs["math_ir"] = item
        if item.get("kind") == "compare_exact_vs_float64":
            inputs.setdefault("math_ir", item.get("ir"))
        if item.get("kind") in ("simplex", "simplex_sum", "check_simplex_sum"):
            inputs.setdefault("probabilities", item.get("values"))
        for key, value in inputs.items():
            if key not in ("math_ir", "probabilities", "simplex"):
                continue
            comparison = key == "math_ir"
            result = {
                "kind": "compare_exact_vs_float64"
                if comparison
                else "check_simplex_sum"
            }
            try:
                if comparison:
                    result.update(compare_exact_vs_float64(value))
                    passed = result["within_tolerance"]
                else:
                    values = (
                        dict(enumerate(value)) if isinstance(value, list) else value
                    )
                    passed = (
                        isinstance(values, dict)
                        and all(type(x) in (float, int) for x in values.values())
                        and check_simplex_sum(values)
                    )
            except (
                ValueError,
                TypeError,
                ArithmeticError,
                AttributeError,
                KeyError,
                IndexError,
            ):
                passed = False
            result["status"] = "passed" if passed else "warning"
            yield result


def run_background_math_audit(
    workspace_root, project_id, *, artifact=None, parsed_output=None, actor="broker"
):
    """Audit numeric output and dispatch only artifact declarations to isolated verifiers."""
    try:
        runtimes = detect_formal_runtimes()
    except (OSError, ValueError, ImportError, IndexError):
        runtimes = {}
    artifact = artifact if isinstance(artifact, dict) else {}
    sources = [
        artifact,
        artifact.get("verification_plan_payload"),
        artifact.get("contract_payload"),
    ]
    sources = [s for s in sources if isinstance(s, dict)]
    checks = [
        c
        for s in [*sources, parsed_output]
        if isinstance(s, dict)
        for c in _numeric_checks(s)
    ]
    engines = {
        "sympy": (verify_sympy_obligation, ("lhs_expr", "rhs_expr")),
        "z3": (verify_z3_obligation, ("assumptions_smt2", "claim_smt2")),
        "lean": (
            verify_lean4_obligation,
            (
                "theorem_name",
                "lean_source",
                "lean_toolchain",
                "lake_manifest_json",
                "expected_toolchain_sha256",
                "expected_dependency_lock_sha256",
                "expected_kernel_expr_sha256",
                "expected_statement",
                "expected_lean_version",
                "mathlib_revision",
                "numeric_domain_scope",
            ),
        ),
    }
    results = []
    count = 0
    for source in sources:
        obligations = source.get("formal_obligations", [])
        for ob in obligations if isinstance(obligations, list) else [None]:
            if not isinstance(ob, dict):
                results.append({"status": "invalid_obligation"})
                continue
            engine = str(ob.get("engine", "")).lower()
            runtime = "lean" if engine == "lean4" else engine
            row = {"engine": engine, "theorem_name": str(ob.get("theorem_name", ""))}
            results.append(row)
            if runtime not in engines or not runtimes.get(runtime, {}).get("available"):
                row["status"] = "skipped_runtime_unavailable"
                continue
            verify, fields = engines[runtime]
            # Never accept worker hooks, sandbox overrides or receipt paths from a paper.
            try:
                kwargs = {k: ob[k] for k in fields if k in ob}
                receipt, path = verify(
                    workspace_root,
                    project_id,
                    opt_in=True,
                    proof_id="proof-"
                    + _sha256_obj([artifact.get("artifact_id"), ob])[:32],
                    claim_id=ob["claim_id"],
                    invariant_id=ob["invariant_id"],
                    evidence_ids=ob.get("evidence_ids", []),
                    **kwargs,
                )
                row.update(
                    status=receipt["proof_status"],
                    reason_code=receipt.get("reason_code", ""),
                )
                if path is None:
                    # Direct APIs return signed rejection records without writing them.
                    _write_signed_proof(workspace_root, project_id, receipt)
                row["receipt_id"] = receipt["id"]
                count += 1
            except Exception as exc:
                # Optional workers must not invalidate a successful sandbox execution.
                row.update(status="warning", reason_code=type(exc).__name__)
    proved = any(r["status"] == "proved" and "receipt_id" in r for r in results)
    status = "checked_no_formal_obligations"
    if proved or (
        checks and not results and all(c["status"] == "passed" for c in checks)
    ):
        status = "verified"
    elif results or checks:
        status = "warning"
    return dict(
        tier="formal_proved" if proved else "exact_oracle_stdlib",
        status=status,
        exact_oracle_checks=checks,
        formal_receipts_count=count,
        formal_results=results,
        available_runtimes=runtimes,
    )
