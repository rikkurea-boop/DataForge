"""Standalone pure-stdlib verification core for DataForge (DF-141 / R18 · A8).

This module intentionally uses Python stdlib only and performs zero top-level
imports from ``dataforge_workbench.desktop``, ``dataforge_workbench.studio``,
``dataforge_workbench.cli``, ``dataforge_workbench.labs``, or third-party ML/web
libraries. It provides canonical request/bundle/report schemas, DF-126 scope
verification, DF-138 proof receipt integrity and offline formal-obligation
dispatch, a deterministic tamper-probe suite, a strict JSON runner, and a
bidirectional parity checker against DataForge's existing subsystems.
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CORE_VERIFIER_SCHEMA_VERSION = "1.0"
VERIFICATION_SCOPE_SCHEMA_VERSION = "1.0"
VALID_VERDICTS = frozenset({"PASS", "FAIL", "INCONCLUSIVE", "UNVERIFIED"})
KNOWN_VERIFICATION_METHODS = frozenset(
    {
        "paired_eval",
        "exact_oracle",
        "canary_multilingual",
        "manual_review",
        "simulation_only",
        "differential_check",
        "gradient_check",
        "smoke_check",
    }
)
REQUIRED_VERSION_KEYS = (
    "app_version",
    "model_id",
    "model_sha256",
    "dataset_version",
    "evaluator_version",
)
OPTIONAL_VERSION_KEYS = ("runtime_id",)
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
MAX_BUNDLE_JSON_BYTES = 1_048_576
VALID_REQUEST_KINDS = frozenset({"scope", "receipt", "obligation", "tamper_probe"})
FORBIDDEN_CORE_IMPORT_PREFIXES = (
    "dataforge_workbench.desktop",
    "dataforge_workbench.studio",
    "dataforge_workbench.cli",
    "dataforge_workbench.labs",
    "tauri",
    "torch",
    "transformers",
    "gradio",
    "fastapi",
    "requests",
    "httpx",
)

_INPUT_REQUIRED_KEYS = frozenset({"role", "path_or_id", "sha256"})
_INPUT_ALLOWED_KEYS = _INPUT_REQUIRED_KEYS | {"bytes"}
_EVIDENCE_REQUIRED_KEYS = frozenset({"id", "kind", "sha256"})
_EVIDENCE_ALLOWED_KEYS = _EVIDENCE_REQUIRED_KEYS | {"path"}
_SCOPE_CORE_FIELDS = (
    "schema_version",
    "method",
    "inputs",
    "versions",
    "assumptions",
    "sample_count",
    "split",
    "holdout_isolated",
    "not_checked",
    "verdict",
    "evidence_refs",
    "legacy_format",
)
_SCOPE_LOADER_METADATA_KEYS = frozenset(
    {"scope_complete", "eligible_for_auto_promotion", "legacy_verdict", "warnings"}
)
_FAILURE_PRIORITY = (
    "invalid_scope",
    "legacy_format",
    "digest_mismatch",
    "artifact_modified",
    "artifact_missing",
    "evidence_missing",
)
_LEGACY_BASE_NOT_CHECKED = ("legacy_missing_scope", "legacy_missing_evidence_hashes")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SHA256_ANY_RE = re.compile(r"^[0-9a-fA-F]{64}$")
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
_REQUEST_ALLOWED_KEYS = frozenset(
    {
        "request_id",
        "kind",
        "payload",
        "workspace_root",
        "artifact_hashes",
        "artifact_paths",
        "evidence_hashes",
        "evidence_paths",
        "current_implementation_sha256",
        "strict",
    }
)
_BUNDLE_ALLOWED_KEYS = frozenset({"schema_version", "bundle_id", "requests", "metadata"})
_REPORT_DIGEST_FIELDS = (
    "schema_version",
    "bundle_id",
    "verdict",
    "ok",
    "scope_check",
    "receipt_check",
    "obligation_check",
    "tamper_probe",
    "checks",
    "not_checked",
    "blocking_reasons",
)


class VerificationCoreError(ValueError):
    """Fail-closed validation or integrity error in standalone verification core."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json_bytes(data: Any) -> bytes:
    """Serialize data deterministically matching DF-138 receipt canonicalization."""
    return json.dumps(
        data,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def _valid_hex_sha256_any(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_ANY_RE.fullmatch(value) is not None


def _require_non_empty_str(value: Any, field_name: str, *, code: str = "invalid_scope") -> str:
    if not isinstance(value, str) or "\0" in value:
        raise VerificationCoreError(code, f"{field_name} must be a non-empty string")
    cleaned = value.strip()
    if not cleaned:
        raise VerificationCoreError(code, f"{field_name} must be a non-empty string")
    return cleaned


def _require_sha256(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise VerificationCoreError(
            "invalid_scope",
            f"{field_name} must be a 64-character lowercase hexadecimal SHA-256 digest",
        )
    return value


def _normalize_string_list(values: Any, field_name: str) -> list[str]:
    if not isinstance(values, (list, tuple)):
        raise VerificationCoreError("invalid_scope", f"{field_name} must be a list of strings")
    cleaned = [
        _require_non_empty_str(item, f"{field_name}[{idx}]") for idx, item in enumerate(values)
    ]
    return sorted(set(cleaned))


def _normalize_inputs(inputs: Any) -> list[dict[str, Any]]:
    if not isinstance(inputs, (list, tuple)):
        raise VerificationCoreError(
            "invalid_scope", "inputs must be a list of artifact descriptors"
        )
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(inputs):
        if not isinstance(item, Mapping):
            raise VerificationCoreError("invalid_scope", f"inputs[{idx}] must be a mapping")
        unknown = set(item) - _INPUT_ALLOWED_KEYS
        if unknown:
            raise VerificationCoreError(
                "invalid_scope",
                f"inputs[{idx}] contains unsupported keys: {sorted(unknown)}",
            )
        missing = _INPUT_REQUIRED_KEYS - set(item)
        if missing:
            raise VerificationCoreError(
                "invalid_scope",
                f"inputs[{idx}] missing required keys: {sorted(missing)}",
            )
        entry: dict[str, Any] = {
            "role": _require_non_empty_str(item["role"], f"inputs[{idx}].role"),
            "path_or_id": _require_non_empty_str(item["path_or_id"], f"inputs[{idx}].path_or_id"),
            "sha256": _require_sha256(item["sha256"], f"inputs[{idx}].sha256"),
        }
        if "bytes" in item and item["bytes"] is not None:
            size = item["bytes"]
            if type(size) is not int or size < 0:
                raise VerificationCoreError(
                    "invalid_scope", f"inputs[{idx}].bytes must be a non-negative integer"
                )
            entry["bytes"] = size
        normalized.append(entry)
    normalized.sort(key=lambda row: (row["role"], row["path_or_id"], row["sha256"]))
    return normalized


def _normalize_evidence_refs(evidence_refs: Any) -> list[dict[str, Any]]:
    if not isinstance(evidence_refs, (list, tuple)):
        raise VerificationCoreError(
            "invalid_scope", "evidence_refs must be a list of evidence descriptors"
        )
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(evidence_refs):
        if not isinstance(item, Mapping):
            raise VerificationCoreError(
                "invalid_scope", f"evidence_refs[{idx}] must be a mapping"
            )
        unknown = set(item) - _EVIDENCE_ALLOWED_KEYS
        if unknown:
            raise VerificationCoreError(
                "invalid_scope",
                f"evidence_refs[{idx}] contains unsupported keys: {sorted(unknown)}",
            )
        missing = _EVIDENCE_REQUIRED_KEYS - set(item)
        if missing:
            raise VerificationCoreError(
                "invalid_scope",
                f"evidence_refs[{idx}] missing required keys: {sorted(missing)}",
            )
        entry: dict[str, Any] = {
            "id": _require_non_empty_str(item["id"], f"evidence_refs[{idx}].id"),
            "kind": _require_non_empty_str(item["kind"], f"evidence_refs[{idx}].kind"),
            "sha256": _require_sha256(item["sha256"], f"evidence_refs[{idx}].sha256"),
        }
        if "path" in item and item["path"] is not None:
            entry["path"] = _require_non_empty_str(item["path"], f"evidence_refs[{idx}].path")
        normalized.append(entry)
    normalized.sort(key=lambda row: (row["id"], row["kind"], row["sha256"]))
    return normalized


def _normalize_versions(versions: Any) -> dict[str, str]:
    if not isinstance(versions, Mapping):
        raise VerificationCoreError("invalid_scope", "versions must be a mapping")
    missing = [key for key in REQUIRED_VERSION_KEYS if key not in versions]
    if missing:
        raise VerificationCoreError(
            "invalid_scope", f"versions missing required keys: {missing}"
        )
    normalized: dict[str, str] = {}
    for key in sorted(versions):
        clean_key = _require_non_empty_str(key, "versions key")
        raw_value = versions[key]
        if clean_key in OPTIONAL_VERSION_KEYS and raw_value is None:
            continue
        if clean_key == "model_sha256":
            normalized[clean_key] = _require_sha256(raw_value, "versions.model_sha256")
        else:
            normalized[clean_key] = _require_non_empty_str(raw_value, f"versions.{clean_key}")
    return normalized


def compute_sha256_file(path: str | Path, *, chunk_bytes: int = 1024 * 1024) -> tuple[str, int]:
    """Compute streaming SHA-256 hex digest and byte length for a regular file."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"File not found or not a regular file: {target}")
    digest = hashlib.sha256()
    total = 0
    with target.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def compute_scope_digest(record: Mapping[str, Any]) -> str:
    """Compute the canonical DF-126 deterministic SHA-256 digest excluding content_sha256."""
    payload = {key: record[key] for key in _SCOPE_CORE_FIELDS if key in record}
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=True,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_verification_scope(
    *,
    method: str,
    inputs: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    versions: Mapping[str, Any],
    assumptions: list[str] | tuple[str, ...],
    sample_count: int,
    not_checked: list[str] | tuple[str, ...],
    verdict: str,
    evidence_refs: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    split: str = "unknown",
    holdout_isolated: bool = False,
) -> dict[str, Any]:
    """Build, validate, and digest a v1.0 verification scope record (DF-126 parity)."""
    if type(sample_count) is not int or sample_count < 0:
        raise VerificationCoreError("invalid_scope", "sample_count must be a non-negative integer")
    if type(holdout_isolated) is not bool:
        raise VerificationCoreError("invalid_scope", "holdout_isolated must be a boolean")
    clean_verdict = _require_non_empty_str(verdict, "verdict")
    if clean_verdict not in VALID_VERDICTS:
        raise VerificationCoreError(
            "invalid_scope", f"verdict must be one of {sorted(VALID_VERDICTS)}"
        )

    record: dict[str, Any] = {
        "schema_version": VERIFICATION_SCOPE_SCHEMA_VERSION,
        "method": _require_non_empty_str(method, "method"),
        "inputs": _normalize_inputs(inputs),
        "versions": _normalize_versions(versions),
        "assumptions": _normalize_string_list(assumptions, "assumptions"),
        "sample_count": sample_count,
        "split": _require_non_empty_str(split, "split"),
        "holdout_isolated": holdout_isolated,
        "not_checked": _normalize_string_list(not_checked, "not_checked"),
        "verdict": clean_verdict,
        "evidence_refs": _normalize_evidence_refs(evidence_refs),
        "legacy_format": False,
    }
    if record["verdict"] == "PASS" and not record["evidence_refs"]:
        raise VerificationCoreError(
            "evidence_missing", "verdict 'PASS' requires at least one evidence_ref"
        )
    record["content_sha256"] = compute_scope_digest(record)
    return record


def validate_verification_scope(
    record: Mapping[str, Any],
    *,
    verify_digest: bool = True,
) -> dict[str, Any]:
    """Validate a v1.0 verification scope record fail-closed and return normalized copy."""
    if not isinstance(record, Mapping):
        raise VerificationCoreError("invalid_scope", "Verification scope must be a mapping")
    if record.get("legacy_format") is True:
        raise VerificationCoreError(
            "legacy_format", "Legacy verification record lacks a complete v1.0 scope"
        )
    schema_version = record.get("schema_version")
    if schema_version != VERIFICATION_SCOPE_SCHEMA_VERSION:
        raise VerificationCoreError(
            "invalid_scope",
            f"Unsupported verification scope schema_version: {schema_version!r}",
        )
    allowed_keys = set(_SCOPE_CORE_FIELDS) | {"content_sha256"} | _SCOPE_LOADER_METADATA_KEYS
    unknown = set(record) - allowed_keys
    if unknown:
        raise VerificationCoreError(
            "invalid_scope",
            f"Verification scope contains unsupported keys: {sorted(unknown)}",
        )
    missing = [key for key in _SCOPE_CORE_FIELDS if key not in record]
    if missing:
        raise VerificationCoreError(
            "invalid_scope", f"Verification scope missing required keys: {missing}"
        )
    if record["legacy_format"] is not False:
        raise VerificationCoreError("invalid_scope", "legacy_format must be False for v1.0 records")

    normalized = build_verification_scope(
        method=record["method"],
        inputs=record["inputs"],
        versions=record["versions"],
        assumptions=record["assumptions"],
        sample_count=record["sample_count"],
        split=record["split"],
        holdout_isolated=record["holdout_isolated"],
        not_checked=record["not_checked"],
        verdict=record["verdict"],
        evidence_refs=record["evidence_refs"],
    )
    if verify_digest:
        recorded_digest = record.get("content_sha256")
        if not isinstance(recorded_digest, str) or _SHA256_RE.fullmatch(recorded_digest) is None:
            raise VerificationCoreError(
                "digest_mismatch", "content_sha256 is missing or not a valid SHA-256 hex digest"
            )
        if not hmac.compare_digest(recorded_digest, normalized["content_sha256"]):
            raise VerificationCoreError(
                "digest_mismatch", "content_sha256 does not match canonical scope content"
            )
    return normalized


def _lookup_mapping(mapping: Mapping[str, Any] | None, *keys: str | None) -> tuple[bool, Any]:
    if mapping is None:
        return False, None
    for key in keys:
        if key is not None and key in mapping:
            return True, mapping[key]
    return False, None


def _check_digest_value(actual: Any, expected: str) -> tuple[bool, str | None]:
    if actual is None:
        return False, "missing"
    if not isinstance(actual, str) or _SHA256_RE.fullmatch(actual) is None:
        return False, "modified"
    if not hmac.compare_digest(actual, expected):
        return False, "modified"
    return True, None


def _check_file_digest(
    path: str | Path, expected: str, expected_bytes: int | None = None
) -> tuple[bool, str | None, str]:
    try:
        actual_sha, actual_bytes = compute_sha256_file(path)
    except OSError as exc:
        return False, "missing", str(exc)
    if not hmac.compare_digest(actual_sha, expected):
        return False, "modified", f"sha256 mismatch: expected {expected}, got {actual_sha}"
    if expected_bytes is not None and actual_bytes != expected_bytes:
        return (
            False,
            "modified",
            f"byte size mismatch: expected {expected_bytes}, got {actual_bytes}",
        )
    return True, None, "ok"


def _ordered_reasons(issues: list[dict[str, str]]) -> list[str]:
    present = {issue["code"] for issue in issues}
    ordered = [code for code in _FAILURE_PRIORITY if code in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def verify_scope_against_artifacts(
    scope: Mapping[str, Any],
    *,
    artifact_hashes: Mapping[str, str] | None = None,
    artifact_paths: Mapping[str, str | Path] | None = None,
    evidence_hashes: Mapping[str, str] | None = None,
    evidence_paths: Mapping[str, str | Path] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Fail-closed verification of scope digest, input artifacts, and evidence refs."""
    if not isinstance(scope, Mapping):
        issues = [{"code": "invalid_scope", "target": "scope", "detail": "scope must be a mapping"}]
        return {
            "ok": False,
            "reason": "invalid_scope",
            "reasons": ["invalid_scope"],
            "issues": issues,
            "checked_inputs": 0,
            "checked_evidence": 0,
            "content_sha256_valid": False,
        }
    if scope.get("legacy_format") is True:
        issues = [
            {
                "code": "legacy_format",
                "target": "scope",
                "detail": "legacy record lacks tamper-evident v1.0 verification scope",
            }
        ]
        return {
            "ok": False,
            "reason": "legacy_format",
            "reasons": ["legacy_format"],
            "issues": issues,
            "checked_inputs": 0,
            "checked_evidence": 0,
            "content_sha256_valid": False,
        }

    try:
        validated = validate_verification_scope(scope, verify_digest=True)
    except VerificationCoreError as exc:
        issues = [{"code": exc.code, "target": "scope", "detail": str(exc)}]
        return {
            "ok": False,
            "reason": exc.code,
            "reasons": [exc.code],
            "issues": issues,
            "checked_inputs": 0,
            "checked_evidence": 0,
            "content_sha256_valid": exc.code not in {"digest_mismatch", "invalid_scope"},
        }

    issues = []
    checked_inputs = 0
    for inp in validated["inputs"]:
        path_or_id = inp["path_or_id"]
        role = inp["role"]
        expected = inp["sha256"]
        expected_bytes = inp.get("bytes")
        found_hash, actual_hash = _lookup_mapping(artifact_hashes, path_or_id, role)
        if found_hash:
            ok, status = _check_digest_value(actual_hash, expected)
            if ok:
                checked_inputs += 1
            elif status == "missing":
                issues.append(
                    {
                        "code": "artifact_missing",
                        "target": path_or_id,
                        "detail": "artifact hash missing",
                    }
                )
            else:
                issues.append(
                    {
                        "code": "artifact_modified",
                        "target": path_or_id,
                        "detail": "artifact hash mismatch",
                    }
                )
            continue
        found_path, actual_path = _lookup_mapping(artifact_paths, path_or_id, role)
        if found_path:
            if actual_path is None:
                issues.append(
                    {
                        "code": "artifact_missing",
                        "target": path_or_id,
                        "detail": "artifact path is None",
                    }
                )
                continue
            ok, status, detail = _check_file_digest(actual_path, expected, expected_bytes)
            if ok:
                checked_inputs += 1
            elif status == "missing":
                issues.append({"code": "artifact_missing", "target": path_or_id, "detail": detail})
            else:
                issues.append({"code": "artifact_modified", "target": path_or_id, "detail": detail})
            continue
        if artifact_hashes is None and artifact_paths is None and Path(path_or_id).is_absolute():
            ok, status, detail = _check_file_digest(path_or_id, expected, expected_bytes)
            if ok:
                checked_inputs += 1
            elif status == "missing":
                issues.append({"code": "artifact_missing", "target": path_or_id, "detail": detail})
            else:
                issues.append({"code": "artifact_modified", "target": path_or_id, "detail": detail})
            continue
        if strict:
            issues.append(
                {
                    "code": "artifact_missing",
                    "target": path_or_id,
                    "detail": "no current hash or readable file path supplied for input artifact",
                }
            )

    checked_evidence = 0
    for ev in validated["evidence_refs"]:
        ev_id = ev["id"]
        ev_path = ev.get("path")
        expected = ev["sha256"]
        found_hash, actual_hash = _lookup_mapping(evidence_hashes, ev_id, ev_path)
        if found_hash:
            ok, status = _check_digest_value(actual_hash, expected)
            if ok:
                checked_evidence += 1
            elif status == "missing":
                issues.append(
                    {
                        "code": "evidence_missing",
                        "target": ev_id,
                        "detail": "evidence hash missing",
                    }
                )
            else:
                issues.append(
                    {
                        "code": "artifact_modified",
                        "target": ev_id,
                        "detail": "evidence hash mismatch",
                    }
                )
            continue
        found_path, actual_path = _lookup_mapping(evidence_paths, ev_id, ev_path)
        if found_path:
            if actual_path is None:
                issues.append(
                    {
                        "code": "evidence_missing",
                        "target": ev_id,
                        "detail": "evidence path is None",
                    }
                )
                continue
            ok, status, detail = _check_file_digest(actual_path, expected)
            if ok:
                checked_evidence += 1
            elif status == "missing":
                issues.append({"code": "evidence_missing", "target": ev_id, "detail": detail})
            else:
                issues.append({"code": "artifact_modified", "target": ev_id, "detail": detail})
            continue
        fallback_path = (
            ev_path if ev_path is not None else (ev_id if Path(ev_id).is_absolute() else None)
        )
        if evidence_hashes is None and evidence_paths is None and fallback_path is not None:
            ok, status, detail = _check_file_digest(fallback_path, expected)
            if ok:
                checked_evidence += 1
            elif status == "missing":
                issues.append({"code": "evidence_missing", "target": ev_id, "detail": detail})
            else:
                issues.append({"code": "artifact_modified", "target": ev_id, "detail": detail})
            continue
        if strict:
            issues.append(
                {
                    "code": "evidence_missing",
                    "target": ev_id,
                    "detail": "no current hash or readable file path supplied for evidence ref",
                }
            )

    reasons = _ordered_reasons(issues)
    return {
        "ok": not issues,
        "reason": "ok" if not issues else reasons[0],
        "reasons": reasons,
        "issues": issues,
        "checked_inputs": checked_inputs,
        "checked_evidence": checked_evidence,
        "content_sha256_valid": True,
    }


def _load_legacy_conclusion(raw: Mapping[str, Any]) -> dict[str, Any]:
    raw_verdict = raw.get("verdict")
    if raw_verdict is None:
        raw_verdict = raw.get("gate_verdict")
    legacy_verdict = raw_verdict.strip().upper() if isinstance(raw_verdict, str) else None
    if legacy_verdict not in VALID_VERDICTS:
        legacy_verdict = None

    not_checked = set(_LEGACY_BASE_NOT_CHECKED)
    raw_method = raw.get("method")
    if isinstance(raw_method, str) and raw_method.strip() and "\0" not in raw_method:
        method = raw_method.strip()
    else:
        method = "legacy_unspecified"
        not_checked.add("legacy_missing_method")

    not_checked.add("legacy_missing_inputs")
    not_checked.add("legacy_missing_versions")
    not_checked.add("legacy_missing_assumptions")
    not_checked.add("legacy_unverified_holdout_isolation")

    sample_count = raw.get("sample_count")
    if type(sample_count) is not int or sample_count < 0:
        n_paired = raw.get("n_paired")
        if type(n_paired) is int and n_paired >= 0:
            sample_count = n_paired
        else:
            sample_count = 0
            not_checked.add("legacy_missing_sample_count")

    raw_split = raw.get("split")
    split = (
        raw_split.strip()
        if isinstance(raw_split, str) and raw_split.strip() and "\0" not in raw_split
        else "unknown"
    )

    warnings = ["Loaded legacy pre-DF-126 verification conclusion without scope or evidence hashes."]
    if legacy_verdict == "PASS":
        effective_verdict = "UNVERIFIED"
        warnings.append(
            "Legacy PASS downgraded to UNVERIFIED because scope and evidence hashes are absent."
        )
    else:
        effective_verdict = legacy_verdict or "UNVERIFIED"

    return {
        "schema_version": VERIFICATION_SCOPE_SCHEMA_VERSION,
        "method": method,
        "inputs": [],
        "versions": {},
        "assumptions": [],
        "sample_count": sample_count,
        "split": split,
        "holdout_isolated": False,
        "not_checked": sorted(not_checked),
        "verdict": effective_verdict,
        "evidence_refs": [],
        "content_sha256": "",
        "legacy_format": True,
        "legacy_verdict": legacy_verdict,
        "scope_complete": False,
        "eligible_for_auto_promotion": False,
        "warnings": warnings,
    }


def load_verification_conclusion(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Read a v1.0 verification scope, wrapped conclusion, or legacy pre-DF-126 verdict."""
    if not isinstance(raw, Mapping):
        raise VerificationCoreError("invalid_scope", "Verification conclusion must be a mapping")

    wrapped = raw.get("verification_scope")
    if wrapped is not None:
        if not isinstance(wrapped, Mapping):
            raise VerificationCoreError(
                "invalid_scope", "verification_scope field must be a mapping"
            )
        validated = validate_verification_scope(wrapped, verify_digest=True)
        return {
            **validated,
            "scope_complete": True,
            "eligible_for_auto_promotion": (
                validated["verdict"] == "PASS" and bool(validated["evidence_refs"])
            ),
            "warnings": [],
        }

    if "schema_version" in raw and raw["schema_version"] is not None:
        validated = validate_verification_scope(raw, verify_digest=True)
        return {
            **validated,
            "scope_complete": True,
            "eligible_for_auto_promotion": (
                validated["verdict"] == "PASS" and bool(validated["evidence_refs"])
            ),
            "warnings": [],
        }

    return _load_legacy_conclusion(raw)


# ---------------------------------------------------------------------------
# Broker HMAC signing/verification (exact parity with research_map/receipt_broker.py)
# ---------------------------------------------------------------------------


def _load_broker_key(workspace_root: Path | str, *, create: bool = False) -> bytes:
    root = Path(workspace_root)
    directory = root / ".secrets"
    path = directory / "paper2exec_broker.key"
    if root.is_symlink() or directory.is_symlink() or path.is_symlink():
        raise ValueError("Unsafe broker path")
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if create:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "wb") as stream:
                stream.write(os.urandom(32).hex().encode("ascii"))
    if not path.is_file():
        raise ValueError("Missing broker key")
    with os.fdopen(os.open(path, os.O_RDONLY | nofollow), "rb") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or (os.name == "posix" and info.st_mode & 0o077)
        ):
            raise ValueError("Unsafe broker key")
        raw = stream.read(65)
    if not re.fullmatch(b"[0-9a-f]{64}", raw):
        raise ValueError("Invalid broker key")
    return bytes.fromhex(raw.decode("ascii"))


def _broker_signature(key: bytes, data: Mapping[str, Any]) -> dict[str, str]:
    return {
        "alg": "hmac-sha256",
        "key_id": hashlib.sha256(key).hexdigest()[:12],
        "mac": hmac.digest(key, canonical_json_bytes(data), "sha256").hex(),
    }


def sign_broker_receipt(workspace_root: Path | str, receipt_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Sign a receipt payload using the local workspace HMAC-SHA256 broker key."""
    data = {
        k: v
        for k, v in receipt_payload.items()
        if k not in ("broker_signature", "broker_signed_at")
    }
    return data | {
        "broker_signature": _broker_signature(_load_broker_key(workspace_root, create=True), data)
    }


def verify_broker_receipt(workspace_root: Path | str, receipt_payload: Mapping[str, Any]) -> bool:
    """Verify a receipt payload HMAC-SHA256 signature with zero filesystem side effects."""
    if not isinstance(receipt_payload, dict):
        return False
    data = receipt_payload.copy()
    sig = data.pop("broker_signature", None)
    if not isinstance(sig, dict) or set(sig) != {"alg", "key_id", "mac"}:
        return False
    try:
        expected = _broker_signature(_load_broker_key(workspace_root), data)
        return (
            sig["alg"] == expected["alg"]
            and sig["key_id"] == expected["key_id"]
            and hmac.compare_digest(sig["mac"], expected["mac"])
        )
    except (OSError, ValueError, TypeError, RecursionError):
        return False


# ---------------------------------------------------------------------------
# Offline formal runtime detection & DF-138 receipt integrity verification
# ---------------------------------------------------------------------------


def _probe_binary(name: str) -> dict[str, Any]:
    path = shutil.which(name)
    if not path:
        return {"available": False, "status": "unavailable", "path_or_spec": None, "version": None}
    version = None
    try:
        out = subprocess.run(
            [path, "--version"], capture_output=True, text=True, timeout=3, check=False
        )
        if out.returncode == 0:
            lines = (out.stdout or out.stderr).strip().splitlines()
            version = lines[0][:120] if lines else None
    except (OSError, subprocess.SubprocessError, IndexError, UnicodeError):
        version = None
    return {"available": True, "status": "available", "path_or_spec": name, "version": version}


def _probe_python_module(mod_name: str) -> dict[str, Any]:
    spec = importlib.util.find_spec(mod_name)
    if spec is None:
        return {"available": False, "status": "unavailable", "path_or_spec": None, "version": None}
    return {"available": True, "status": "available", "path_or_spec": mod_name, "version": "installed"}


def detect_formal_runtimes() -> dict[str, dict[str, Any]]:
    """Offline-only runtime detection; never downloads or installs dependencies."""
    return {
        "sympy": _probe_python_module("sympy"),
        "z3": _probe_python_module("z3"),
        "lean": _probe_binary("lean"),
        "lake": _probe_binary("lake"),
        "lean4checker": _probe_binary("lean4checker"),
        "comparator": _probe_binary("comparator"),
    }


def verify_proof_receipt_integrity(
    workspace_root: Path | str,
    receipt_dict: Mapping[str, Any],
    *,
    current_implementation_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify ProofReceipt integrity with exact DF-138 parity (zero Studio/Desktop imports)."""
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
        except VerificationCoreError:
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


# ---------------------------------------------------------------------------
# Strict AST / Lean 4 source scanners & offline obligation dispatchers
# ---------------------------------------------------------------------------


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
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _ALLOWED_MATH_FUNCS
            and not node.keywords
        ):
            continue
        raise ValueError(f"Disallowed AST node in symbolic expression: {type(node).__name__}")


def _strip_lean_comments_and_strings(source: str) -> tuple[str, str, list[str]]:
    """Lex Lean 4 nested comments (/- -/), line comments (--), and string/char literals."""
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


def scan_lean_source(source: str) -> tuple[str, tuple[str, ...], list[str]]:
    """Return (live_code, forbidden_hits, lexer_errors) for Lean 4 source."""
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
        decls.append((name, live_code[match.end() : end_idx].strip()))
    return decls


def _tokenize_lean_signature(signature: str) -> list[str]:
    return _LEAN_SIG_TOKEN_RE.findall(signature)


def _normalize_expected_statement(
    theorem_name: str, expected_statement: str
) -> tuple[bool, list[str], str]:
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
    if expected_tokens[0] != ":" and actual_tokens[0] == ":" and actual_tokens[1:] == expected_tokens:
        return True, "ok", actual_tokens, normalized_expected
    return False, "statement_mismatch", actual_tokens, ""


def _build_trusted_lean_wrapper(
    lean_source: str,
    theorem_name: str,
    normalized_expected_sig: str,
    nonce: str,
) -> str:
    split = _split_top_level_colon(normalized_expected_sig)
    if split is None:
        expected_type = normalized_expected_sig.strip()
    else:
        binders, body = split
        expected_type = f"∀ {binders}, {body}" if binders else body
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
    return m2.group(1) if m2 else ""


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
            matches.append(
                tuple(item.strip() for item in raw_list.split(",") if item.strip())
                if raw_list
                else ()
            )
    if len(matches) != 1:
        return False, ()
    return True, matches[0]


def _status_to_verdict(proof_status: str) -> str:
    if proof_status == "proved":
        return "PASS"
    if proof_status in ("rejected", "dependency_mismatch", "inconsistent_assumptions"):
        return "FAIL"
    if proof_status in ("unavailable", "sandbox_unavailable", "not_requested"):
        return "UNVERIFIED"
    return "INCONCLUSIVE"


def _build_lean4_scope(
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
    implementation_binding: Mapping[str, Any],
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
    if implementation_sha256 and _valid_hex_sha256_any(implementation_sha256):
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
    if checker_sha256 and _valid_hex_sha256_any(checker_sha256):
        evidence_refs.append({"id": "lean4-checker", "kind": "checker_digest", "sha256": checker_sha256})
    if proof_sha256 and _valid_hex_sha256_any(proof_sha256) and proof_status == "proved":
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

    versions: dict[str, str | None] = {
        "app_version": "dataforge",
        "model_id": f"formal:{claim_id}:{invariant_id}",
        "model_sha256": kernel_expr_sha256 if _valid_hex_sha256_any(kernel_expr_sha256) else stmt_hash,
        "dataset_version": lock_hash[:16] if _valid_hex_sha256_any(lock_hash) else "none",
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
        verdict=_status_to_verdict(proof_status),
        evidence_refs=evidence_refs,
    )


def _base_receipt_dict(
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
    statement_sha256: str = "",
    kernel_expr_sha256: str = "",
    definition_closure_sha256: str = "",
    proof_sha256: str = "",
    toolchain: str = "",
    toolchain_sha256: str = "",
    dependency_lock_sha256: str = "",
    checker_sha256: str = "",
    axioms: tuple[str, ...] = (),
    forbidden: tuple[str, ...] = (),
    non_vacuity_witness: str = "",
    implementation_binding: dict[str, Any] | None = None,
    sandbox_audit_id: str = "",
    statement_matches: bool = False,
    kernel_replay_passed: bool = False,
    lean_version: str = "",
    verification_scope: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": proof_id,
        "claim_id": claim_id,
        "invariant_id": invariant_id,
        "engine": engine,
        "evidence_ids": list(evidence_ids),
        "evidence_manifest_sha256": _sha256_obj(list(evidence_ids)),
        "statement_sha256": statement_sha256,
        "kernel_expr_sha256": kernel_expr_sha256,
        "definition_closure_sha256": definition_closure_sha256,
        "proof_sha256": proof_sha256,
        "toolchain": toolchain,
        "toolchain_sha256": toolchain_sha256,
        "dependency_lock_sha256": dependency_lock_sha256,
        "mathlib_revision": None,
        "checker_sha256": checker_sha256,
        "theorem_name": theorem_name,
        "axioms": list(axioms),
        "forbidden_axioms_detected": list(forbidden),
        "non_vacuity_witness": non_vacuity_witness,
        "numeric_domain_scope": numeric_domain_scope,
        "implementation_binding": dict(implementation_binding or {"binding_status": "unbound"}),
        "sandbox_audit_id": sandbox_audit_id,
        "statement_matches": statement_matches,
        "kernel_replay_passed": kernel_replay_passed,
        "proof_status": status,
        "reason_code": reason_code,
        "lean_version": lean_version,
        "verification_scope": dict(verification_scope or {}),
    }


def _check_evidence_ids(evidence_ids: list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    if not evidence_ids:
        return ()
    return tuple(e.strip() for e in evidence_ids if isinstance(e, str) and e.strip())


def _safe_isolated_env() -> dict[str, str]:
    env: dict[str, str] = {"LC_ALL": "C"}
    for key in ("PATH", "SYSTEMROOT", "TMPDIR", "TEMP", "TMP"):
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    return env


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


def _run_sympy_standalone(
    spec: Mapping[str, Any],
    *,
    runtime_probe: Callable[[str], bool] | None = None,
    worker_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    proof_id = str(spec.get("proof_id") or "proof-sympy")
    claim_id = str(spec.get("claim_id") or "claim")
    invariant_id = str(spec.get("invariant_id") or "invariant")
    lhs_expr = str(spec.get("lhs_expr") or "")
    rhs_expr = str(spec.get("rhs_expr") or "")
    ev = _check_evidence_ids(spec.get("evidence_ids"))
    opt_in = spec.get("opt_in") is True
    timeout_s = float(spec.get("timeout_s") or 10.0)
    stmt_hash = _sha256_obj({"lhs": lhs_expr, "rhs": rhs_expr})

    if not opt_in:
        return _base_receipt_dict(
            proof_id=proof_id, claim_id=claim_id, invariant_id=invariant_id,
            engine="sympy", evidence_ids=ev, theorem_name=f"{lhs_expr} == {rhs_expr}",
            status="not_requested", reason_code="opt_in_required",
            numeric_domain_scope="EXACT_RATIONAL", statement_sha256=stmt_hash,
        )
    if not ev:
        return _base_receipt_dict(
            proof_id=proof_id, claim_id=claim_id, invariant_id=invariant_id,
            engine="sympy", evidence_ids=ev, theorem_name=f"{lhs_expr} == {rhs_expr}",
            status="rejected", reason_code="missing_evidence_ids",
            numeric_domain_scope="EXACT_RATIONAL", statement_sha256=stmt_hash,
        )
    _validate_expr_ast(lhs_expr)
    _validate_expr_ast(rhs_expr)

    if worker_runner is None:
        installed = (
            runtime_probe("sympy")
            if runtime_probe is not None
            else importlib.util.find_spec("sympy") is not None
        )
        if not installed:
            return _base_receipt_dict(
                proof_id=proof_id, claim_id=claim_id, invariant_id=invariant_id,
                engine="sympy", evidence_ids=ev, theorem_name=f"{lhs_expr} == {rhs_expr}",
                status="unavailable", reason_code="sympy_not_installed",
                numeric_domain_scope="EXACT_RATIONAL", statement_sha256=stmt_hash,
            )
        worker_code = (
            "import json, sympy as sp\n"
            "from sympy.parsing.sympy_parser import parse_expr\n"
            f"lhs = parse_expr({lhs_expr!r}, evaluate=False)\n"
            f"rhs = parse_expr({rhs_expr!r}, evaluate=False)\n"
            "ok = bool(sp.simplify(lhs - rhs) == 0)\n"
            "print(json.dumps({'status': 'proved' if ok else 'refuted', "
            "'non_vacuity_witness': 'symbolic_diff_zero' if ok else ''}))\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", worker_code],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                env=_safe_isolated_env(),
            )
        except subprocess.TimeoutExpired:
            outcome: dict[str, Any] = {"status": "unknown", "reason_code": "timeout"}
        except OSError:
            outcome = {"status": "unknown", "reason_code": "worker_error"}
        else:
            if proc.returncode != 0:
                outcome = {"status": "unknown", "reason_code": "worker_error"}
            else:
                outcome = parse_strict_json(proc.stdout)
    else:
        outcome = dict(worker_runner({"lhs": lhs_expr, "rhs": rhs_expr, "timeout_s": timeout_s}))

    status = str(outcome.get("status") or "unknown")
    if status == "timed_out":
        status = "unknown"
    return _base_receipt_dict(
        proof_id=proof_id,
        claim_id=claim_id,
        invariant_id=invariant_id,
        engine="sympy",
        evidence_ids=ev,
        theorem_name=f"{lhs_expr} == {rhs_expr}",
        status=status,
        reason_code=str(outcome.get("reason_code") or status),
        numeric_domain_scope="EXACT_RATIONAL",
        statement_sha256=stmt_hash,
        kernel_expr_sha256=stmt_hash,
        definition_closure_sha256=stmt_hash,
        proof_sha256=_sha256_obj(outcome),
        toolchain="sympy",
        toolchain_sha256=_sha256_text("sympy"),
        non_vacuity_witness=str(outcome.get("non_vacuity_witness") or ""),
        implementation_binding={"binding_status": "symbolic_only"},
        sandbox_audit_id=str(outcome.get("sandbox_audit_id") or "core-sympy"),
        statement_matches=(status == "proved"),
        kernel_replay_passed=(status == "proved"),
    )


def _run_z3_standalone(
    spec: Mapping[str, Any],
    *,
    runtime_probe: Callable[[str], bool] | None = None,
    worker_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    proof_id = str(spec.get("proof_id") or "proof-z3")
    claim_id = str(spec.get("claim_id") or "claim")
    invariant_id = str(spec.get("invariant_id") or "invariant")
    assumptions_smt2 = str(spec.get("assumptions_smt2") or "")
    claim_smt2 = str(spec.get("claim_smt2") or "")
    ev = _check_evidence_ids(spec.get("evidence_ids"))
    opt_in = spec.get("opt_in") is True
    timeout_s = float(spec.get("timeout_s") or 10.0)
    stmt_hash = _sha256_obj({"assumptions": assumptions_smt2, "claim": claim_smt2})

    if not opt_in:
        return _base_receipt_dict(
            proof_id=proof_id, claim_id=claim_id, invariant_id=invariant_id,
            engine="z3", evidence_ids=ev, theorem_name=invariant_id,
            status="not_requested", reason_code="opt_in_required",
            statement_sha256=stmt_hash,
        )
    if not ev:
        return _base_receipt_dict(
            proof_id=proof_id, claim_id=claim_id, invariant_id=invariant_id,
            engine="z3", evidence_ids=ev, theorem_name=invariant_id,
            status="rejected", reason_code="missing_evidence_ids",
            statement_sha256=stmt_hash,
        )

    if worker_runner is None:
        installed = (
            runtime_probe("z3")
            if runtime_probe is not None
            else importlib.util.find_spec("z3") is not None
        )
        if not installed:
            return _base_receipt_dict(
                proof_id=proof_id, claim_id=claim_id, invariant_id=invariant_id,
                engine="z3", evidence_ids=ev, theorem_name=invariant_id,
                status="unavailable", reason_code="z3_not_installed",
                statement_sha256=stmt_hash,
            )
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
            "    print(json.dumps({'assumptions_check': 'sat', 'negated_claim_check': r2, 'witness': w}))\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", worker_code],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                env=_safe_isolated_env(),
            )
        except subprocess.TimeoutExpired:
            outcome: dict[str, Any] = {
                "assumptions_check": "unknown",
                "negated_claim_check": "unknown",
                "reason_code": "timeout",
            }
        except OSError:
            outcome = {
                "assumptions_check": "unknown",
                "negated_claim_check": "unknown",
                "reason_code": "worker_error",
            }
        else:
            if proc.returncode != 0:
                outcome = {
                    "assumptions_check": "unknown",
                    "negated_claim_check": "unknown",
                    "reason_code": "worker_error",
                }
            else:
                outcome = parse_strict_json(proc.stdout)
    else:
        outcome = dict(
            worker_runner(
                {
                    "assumptions_smt2": assumptions_smt2,
                    "claim_smt2": claim_smt2,
                    "timeout_s": timeout_s,
                }
            )
        )

    a_check = str(outcome.get("assumptions_check") or "unknown")
    c_check = str(outcome.get("negated_claim_check") or "unknown")
    witness = str(outcome.get("witness") or outcome.get("non_vacuity_witness") or "")
    if a_check == "unsat":
        status, reason = "inconsistent_assumptions", "assumptions_unsat"
    elif a_check != "sat" or not witness:
        status = "unknown"
        reason = (
            "missing_non_vacuity_witness"
            if a_check == "sat"
            else str(outcome.get("reason_code") or "assumptions_unknown")
        )
    elif c_check == "unsat":
        status, reason = "proved", "verified_non_vacuous_unsat"
    elif c_check == "sat":
        status, reason = "refuted", "counterexample_found"
    else:
        status, reason = "unknown", str(outcome.get("reason_code") or "solver_unknown")

    return _base_receipt_dict(
        proof_id=proof_id,
        claim_id=claim_id,
        invariant_id=invariant_id,
        engine="z3",
        evidence_ids=ev,
        theorem_name=invariant_id,
        status=status,
        reason_code=reason,
        numeric_domain_scope="EXACT_RATIONAL",
        statement_sha256=stmt_hash,
        kernel_expr_sha256=stmt_hash,
        definition_closure_sha256=stmt_hash,
        proof_sha256=_sha256_obj(outcome),
        toolchain="z3",
        toolchain_sha256=_sha256_text("z3"),
        non_vacuity_witness=witness,
        implementation_binding={"binding_status": "smt_only"},
        sandbox_audit_id=str(outcome.get("sandbox_audit_id") or "core-z3"),
        statement_matches=(status == "proved"),
        kernel_replay_passed=(status == "proved"),
    )


def _run_lean4_standalone(
    spec: Mapping[str, Any],
    *,
    runtime_probe: Callable[[str], bool] | None = None,
    lean_executable: str | Path | None = None,
) -> dict[str, Any]:
    proof_id = str(spec.get("proof_id") or "proof-lean4")
    claim_id = str(spec.get("claim_id") or "claim")
    invariant_id = str(spec.get("invariant_id") or "invariant")
    theorem_name = str(spec.get("theorem_name") or "")
    lean_source = str(spec.get("lean_source") or "")
    lean_toolchain = str(spec.get("lean_toolchain") or "")
    lake_manifest_json = str(spec.get("lake_manifest_json") or "")
    expected_tc = str(spec.get("expected_toolchain_sha256") or "")
    expected_lock = str(spec.get("expected_dependency_lock_sha256") or "")
    expected_expr = str(spec.get("expected_kernel_expr_sha256") or "")
    numeric_domain_scope = str(spec.get("numeric_domain_scope") or "THEOREM_REAL_MODEL_ONLY")
    expected_statement = spec.get("expected_statement")
    expected_lean_version = spec.get("expected_lean_version")
    assumptions = tuple(spec.get("assumptions") or ())
    not_checked = tuple(spec.get("not_checked") or ())
    ev = _check_evidence_ids(spec.get("evidence_ids"))
    opt_in = spec.get("opt_in") is True
    timeout_s = float(spec.get("timeout_s") or 15.0)
    exe_override = lean_executable if lean_executable is not None else spec.get("lean_executable")

    if numeric_domain_scope not in NUMERIC_DOMAIN_SCOPES:
        raise VerificationCoreError(
            "invalid_scope", f"Invalid numeric_domain_scope: {numeric_domain_scope}"
        )

    tc_hash = _sha256_text(lean_toolchain)
    lock_hash = _sha256_text(lake_manifest_json)
    stmt_hash = _sha256_text(f"{theorem_name}\n{lean_source}")

    def _reject(
        status: str,
        reason_code: str,
        *,
        forbidden: tuple[str, ...] = (),
        axioms: tuple[str, ...] = (),
        lean_version: str = "",
        executed: bool = False,
        kernel_expr_sha256: str = "",
    ) -> dict[str, Any]:
        scope = _build_lean4_scope(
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
            checker_sha256="",
            proof_sha256="",
            evidence_ids=ev,
            numeric_domain_scope=numeric_domain_scope,
            proof_status=status,
            lean_version=lean_version,
            expected_statement=expected_statement,
            expected_lean_version=expected_lean_version,
            axioms=axioms,
            implementation_id=str(spec.get("implementation_id") or ""),
            implementation_sha256=str(spec.get("implementation_sha256") or ""),
            implementation_binding={"binding_status": "unbound"},
            assumptions=assumptions,
            not_checked=not_checked,
            executed=executed,
        )
        return _base_receipt_dict(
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

    if not opt_in:
        return _reject("not_requested", "opt_in_required")
    if not ev:
        return _reject("rejected", "missing_evidence_ids")
    if (
        not _valid_hex_sha256_any(expected_tc)
        or not _valid_hex_sha256_any(expected_lock)
        or not _valid_hex_sha256_any(expected_expr)
    ):
        return _reject("rejected", "missing_pinned_hashes")
    if tc_hash != expected_tc or lock_hash != expected_lock:
        return _reject("dependency_mismatch", "toolchain_or_manifest_hash_mismatch")

    live_code, forbidden_hits, lexer_errors = scan_lean_source(lean_source)
    if lexer_errors:
        return _reject("rejected", "malformed_lean_source", forbidden=tuple(lexer_errors))
    if forbidden_hits:
        return _reject("rejected", "forbidden_lean_token", forbidden=forbidden_hits)

    stmt_ok, stmt_reason, stmt_tokens, normalized_expected_sig = _verify_expected_statement(
        theorem_name, live_code, expected_statement
    )
    if expected_statement is not None and not stmt_ok:
        return _reject("rejected", stmt_reason)

    if runtime_probe is not None and not runtime_probe("lean"):
        return _reject("unavailable", "runtime_unavailable")

    lean_path = _resolve_lean_binary(exe_override)
    if lean_path is None:
        return _reject("unavailable", "runtime_unavailable")
    if not _LEAN_IDENT_RE.fullmatch(theorem_name):
        return _reject("rejected", "statement_mismatch")
    if expected_statement is None:
        return _reject("rejected", "missing_expected_statement")

    checker_sha256 = ""
    try:
        checker_sha256, _ = compute_sha256_file(lean_path)
    except OSError:
        checker_sha256 = ""

    try:
        ver_res = subprocess.run(
            [str(lean_path), "--version"],
            capture_output=True,
            text=True,
            timeout=min(timeout_s, 10.0),
            check=False,
            env=_safe_isolated_env(),
        )
    except subprocess.TimeoutExpired:
        return _reject("unknown", "lean_version_timeout")
    except OSError:
        return _reject("unavailable", "runtime_unavailable")

    ver_lines = (ver_res.stdout or ver_res.stderr or "").strip().splitlines()
    actual_lean_version = ver_lines[0][:200].strip() if ver_lines else ""
    if ver_res.returncode != 0 or not actual_lean_version:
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
    with tempfile.TemporaryDirectory(prefix="df_core_lean4_") as tmp_dir:
        wrapper_path = Path(tmp_dir) / f"check_{nonce}.lean"
        wrapper_path.write_text(wrapper_source, encoding="utf-8")
        try:
            cli_res = subprocess.run(
                [str(lean_path), str(wrapper_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                env=_safe_isolated_env(),
            )
        except subprocess.TimeoutExpired:
            return _reject(
                "unknown",
                "lean_timeout",
                lean_version=actual_lean_version,
                executed=True,
                kernel_expr_sha256=canonical_expr_hash,
            )
        except OSError:
            return _reject("unavailable", "runtime_unavailable", lean_version=actual_lean_version)

    stdout_text = cli_res.stdout or ""
    stderr_text = cli_res.stderr or ""
    combined_text = f"{stdout_text}\n{stderr_text}"
    if cli_res.returncode != 0:
        if f"_df_stmt_check_{nonce}" in combined_text:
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
        sorted({a for a in axioms if a not in ALLOWED_LEAN_AXIOMS or a in FORBIDDEN_LEAN_TOKENS})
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

    proof_sha256 = _sha256_text(lean_source)
    binding = {
        "implementation_id": str(spec.get("implementation_id") or ""),
        "implementation_sha256": str(spec.get("implementation_sha256") or ""),
        "binding_status": "unbound",
        "verification_receipt_id": None,
    }
    scope = _build_lean4_scope(
        proof_id=proof_id,
        claim_id=claim_id,
        invariant_id=invariant_id,
        theorem_name=theorem_name,
        lean_source=lean_source,
        lean_toolchain=lean_toolchain,
        tc_hash=tc_hash,
        lock_hash=lock_hash,
        stmt_hash=stmt_hash,
        kernel_expr_sha256=canonical_expr_hash,
        checker_sha256=checker_sha256,
        proof_sha256=proof_sha256,
        evidence_ids=ev,
        numeric_domain_scope=numeric_domain_scope,
        proof_status="proved",
        lean_version=actual_lean_version,
        expected_statement=expected_statement,
        expected_lean_version=expected_lean_version,
        axioms=axioms,
        implementation_id=binding["implementation_id"],
        implementation_sha256=binding["implementation_sha256"],
        implementation_binding=binding,
        assumptions=assumptions,
        not_checked=not_checked,
        executed=True,
    )
    return _base_receipt_dict(
        proof_id=proof_id,
        claim_id=claim_id,
        invariant_id=invariant_id,
        engine="lean4",
        evidence_ids=ev,
        theorem_name=theorem_name,
        status="proved",
        reason_code="kernel_verified",
        numeric_domain_scope=numeric_domain_scope,
        statement_sha256=stmt_hash,
        kernel_expr_sha256=canonical_expr_hash,
        definition_closure_sha256=_sha256_obj({"wrapper": wrapper_source, "axioms": list(axioms)}),
        proof_sha256=proof_sha256,
        toolchain=lean_toolchain,
        toolchain_sha256=tc_hash,
        dependency_lock_sha256=lock_hash,
        checker_sha256=checker_sha256,
        axioms=axioms,
        non_vacuity_witness=f"lean4_kernel_axioms:{','.join(axioms) or 'none'}",
        implementation_binding=binding,
        sandbox_audit_id="core-lean4",
        statement_matches=True,
        kernel_replay_passed=True,
        lean_version=actual_lean_version,
        verification_scope=scope,
    )


def verify_obligation(
    obligation: Mapping[str, Any],
    *,
    workspace_root: Path | str | None = None,
    runtime_probe: Callable[[str], bool] | None = None,
    worker_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    lean_executable: str | Path | None = None,
) -> dict[str, Any]:
    """Dispatch sympy/z3/lean4 obligation offline without Studio or Desktop imports."""
    if not isinstance(obligation, Mapping):
        raise VerificationCoreError("invalid_request", "obligation must be a mapping")
    engine = str(obligation.get("engine") or "").strip().lower()
    if engine == "lean":
        engine = "lean4"
    if engine not in FORMAL_ENGINES:
        raise VerificationCoreError(
            "invalid_request", f"Unsupported formal engine: {engine!r} (expected {FORMAL_ENGINES})"
        )
    if engine == "sympy":
        receipt = _run_sympy_standalone(
            obligation, runtime_probe=runtime_probe, worker_runner=worker_runner
        )
    elif engine == "z3":
        receipt = _run_z3_standalone(
            obligation, runtime_probe=runtime_probe, worker_runner=worker_runner
        )
    else:
        receipt = _run_lean4_standalone(
            obligation, runtime_probe=runtime_probe, lean_executable=lean_executable
        )

    if workspace_root is not None:
        receipt = sign_broker_receipt(workspace_root, receipt)
    status = str(receipt.get("proof_status") or "unknown")
    verdict = _status_to_verdict(status)
    return {
        "engine": engine,
        "status": status,
        "verdict": verdict,
        "reason_code": str(receipt.get("reason_code") or ""),
        "receipt": receipt,
        "runtime_available": status not in ("unavailable", "sandbox_unavailable"),
    }


# ---------------------------------------------------------------------------
# Canonical standalone contract: Request / Bundle / Report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerificationRequest:
    """Single verification item within a standalone VerificationBundle."""

    request_id: str
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    workspace_root: str | None = None
    artifact_hashes: dict[str, str] | None = None
    artifact_paths: dict[str, str] | None = None
    evidence_hashes: dict[str, str] | None = None
    evidence_paths: dict[str, str] | None = None
    current_implementation_sha256: str | None = None
    strict: bool = True

    def __post_init__(self) -> None:
        clean_id = _require_non_empty_str(self.request_id, "request_id", code="invalid_request")
        if self.kind not in VALID_REQUEST_KINDS:
            raise VerificationCoreError(
                "invalid_request",
                f"request.kind must be one of {sorted(VALID_REQUEST_KINDS)}, got {self.kind!r}",
            )
        if not isinstance(self.payload, Mapping):
            raise VerificationCoreError("invalid_request", "request.payload must be a mapping")
        if type(self.strict) is not bool:
            raise VerificationCoreError("invalid_request", "request.strict must be a boolean")
        object.__setattr__(self, "request_id", clean_id)
        object.__setattr__(self, "payload", dict(self.payload))

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "kind": self.kind,
            "payload": self.payload,
            "workspace_root": self.workspace_root,
            "artifact_hashes": self.artifact_hashes,
            "artifact_paths": self.artifact_paths,
            "evidence_hashes": self.evidence_hashes,
            "evidence_paths": self.evidence_paths,
            "current_implementation_sha256": self.current_implementation_sha256,
            "strict": self.strict,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> VerificationRequest:
        if not isinstance(raw, Mapping):
            raise VerificationCoreError("invalid_request", "VerificationRequest must be a mapping")
        unknown = set(raw) - _REQUEST_ALLOWED_KEYS
        if unknown:
            raise VerificationCoreError(
                "invalid_request", f"Unsupported request keys: {sorted(unknown)}"
            )
        if "request_id" not in raw or "kind" not in raw:
            raise VerificationCoreError(
                "invalid_request", "VerificationRequest requires 'request_id' and 'kind'"
            )
        return cls(
            request_id=raw["request_id"],
            kind=raw["kind"],
            payload=dict(raw.get("payload") or {}),
            workspace_root=raw.get("workspace_root"),
            artifact_hashes=raw.get("artifact_hashes"),
            artifact_paths=raw.get("artifact_paths"),
            evidence_hashes=raw.get("evidence_hashes"),
            evidence_paths=raw.get("evidence_paths"),
            current_implementation_sha256=raw.get("current_implementation_sha256"),
            strict=raw.get("strict", True),
        )


@dataclass(frozen=True)
class VerificationBundle:
    """Versioned standalone bundle of verification requests."""

    bundle_id: str
    requests: tuple[VerificationRequest, ...]
    schema_version: str = CORE_VERIFIER_SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version != CORE_VERIFIER_SCHEMA_VERSION:
            raise VerificationCoreError(
                "unsupported_schema_version",
                f"Unsupported core verifier schema_version: {self.schema_version!r}",
            )
        clean_id = _require_non_empty_str(self.bundle_id, "bundle_id", code="invalid_bundle")
        object.__setattr__(self, "bundle_id", clean_id)
        if not isinstance(self.requests, (list, tuple)) or not self.requests:
            raise VerificationCoreError(
                "invalid_bundle", "VerificationBundle.requests must be a non-empty sequence"
            )
        normalized: list[VerificationRequest] = []
        for item in self.requests:
            if isinstance(item, VerificationRequest):
                normalized.append(item)
            else:
                normalized.append(VerificationRequest.from_mapping(item))
        object.__setattr__(self, "requests", tuple(normalized))
        if not isinstance(self.metadata, Mapping):
            raise VerificationCoreError("invalid_bundle", "metadata must be a mapping")
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bundle_id": self.bundle_id,
            "requests": [req.to_dict() for req in self.requests],
            "metadata": self.metadata,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> VerificationBundle:
        if not isinstance(raw, Mapping):
            raise VerificationCoreError("invalid_bundle", "VerificationBundle must be a mapping")
        unknown = set(raw) - _BUNDLE_ALLOWED_KEYS
        if unknown:
            raise VerificationCoreError(
                "invalid_bundle", f"Unsupported bundle keys: {sorted(unknown)}"
            )
        schema_version = raw.get("schema_version")
        if schema_version != CORE_VERIFIER_SCHEMA_VERSION:
            raise VerificationCoreError(
                "unsupported_schema_version",
                f"Unsupported core verifier schema_version: {schema_version!r}",
            )
        if "bundle_id" not in raw or "requests" not in raw:
            raise VerificationCoreError(
                "invalid_bundle", "VerificationBundle requires 'bundle_id' and 'requests'"
            )
        return cls(
            schema_version=schema_version,
            bundle_id=raw["bundle_id"],
            requests=tuple(raw["requests"]),
            metadata=dict(raw.get("metadata") or {}),
        )


@dataclass(frozen=True)
class CoreVerificationReport:
    """Canonical pure-stdlib report emitted by the standalone verification core."""

    schema_version: str
    bundle_id: str
    verdict: str
    ok: bool
    scope_check: dict[str, Any]
    receipt_check: dict[str, Any]
    obligation_check: dict[str, Any]
    tamper_probe: dict[str, Any]
    checks: tuple[dict[str, Any], ...]
    not_checked: tuple[str, ...]
    blocking_reasons: tuple[str, ...]
    content_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bundle_id": self.bundle_id,
            "verdict": self.verdict,
            "ok": self.ok,
            "scope_check": self.scope_check,
            "receipt_check": self.receipt_check,
            "obligation_check": self.obligation_check,
            "tamper_probe": self.tamper_probe,
            "checks": list(self.checks),
            "not_checked": list(self.not_checked),
            "blocking_reasons": list(self.blocking_reasons),
            "content_sha256": self.content_sha256,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False, ensure_ascii=True)


def _compute_report_digest(report_body: Mapping[str, Any]) -> str:
    payload = {key: report_body[key] for key in _REPORT_DIGEST_FIELDS if key in report_body}
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=True,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Built-in deterministic tamper-probe suite
# ---------------------------------------------------------------------------


def _sample_valid_scope(
    *,
    verdict: str = "PASS",
    input_sha: str | None = None,
    evidence_sha: str | None = None,
) -> dict[str, Any]:
    in_sha = input_sha or _sha256_text("core-sample-input")
    ev_sha = evidence_sha or _sha256_text("core-sample-evidence")
    return build_verification_scope(
        method="paired_eval",
        inputs=[{"role": "candidate", "path_or_id": "cand-model", "sha256": in_sha, "bytes": 16}],
        versions={
            "app_version": "dataforge-core-1.0",
            "model_id": "core-fixture-model",
            "model_sha256": _sha256_text("core-fixture-weights"),
            "dataset_version": "held_out-core-v1",
            "evaluator_version": "core-eval-1.0",
            "runtime_id": "stdlib-core",
        },
        assumptions=["deterministic_fixture"],
        sample_count=10,
        split="held_out",
        holdout_isolated=True,
        not_checked=["real_gpu_run"],
        verdict=verdict,
        evidence_refs=(
            [{"id": "ev-1", "kind": "json_report", "sha256": ev_sha}] if verdict == "PASS" else []
        ),
    )


def _sample_valid_signed_receipt(tmp_dir: Path) -> dict[str, Any]:
    lean_source = "theorem add_zero_id (n : Nat) : n + 0 = n := by rfl"
    tc = "leanprover/lean4:v4.15.0"
    manifest = '{"packages":[]}'
    stmt_hash = _sha256_text(f"add_zero_id\n{lean_source}")
    expr_hash = _sha256_text("add_zero_id\n( n : Nat ) : n + 0 = n")
    proof_hash = _sha256_text(lean_source)
    checker_hash = _sha256_text("lean-4.15.0-checker")
    scope = _build_lean4_scope(
        proof_id="proof-core-fixture",
        claim_id="claim-core",
        invariant_id="inv-core",
        theorem_name="add_zero_id",
        lean_source=lean_source,
        lean_toolchain=tc,
        tc_hash=_sha256_text(tc),
        lock_hash=_sha256_text(manifest),
        stmt_hash=stmt_hash,
        kernel_expr_sha256=expr_hash,
        checker_sha256=checker_hash,
        proof_sha256=proof_hash,
        evidence_ids=("ev-1",),
        numeric_domain_scope="THEOREM_REAL_MODEL_ONLY",
        proof_status="proved",
        lean_version="Lean (version 4.15.0)",
        expected_statement="(n : Nat) : n + 0 = n",
        expected_lean_version="4.15.0",
        axioms=("propext", "Classical.choice", "Quot.sound"),
        implementation_id="impl-core",
        implementation_sha256=_sha256_text("impl-v1"),
        implementation_binding={"binding_status": "unbound"},
        assumptions=("nat_model_exact",),
        not_checked=(),
        executed=True,
    )
    receipt = _base_receipt_dict(
        proof_id="proof-core-fixture",
        claim_id="claim-core",
        invariant_id="inv-core",
        engine="lean4",
        evidence_ids=("ev-1",),
        theorem_name="add_zero_id",
        status="proved",
        reason_code="kernel_verified",
        statement_sha256=stmt_hash,
        kernel_expr_sha256=expr_hash,
        definition_closure_sha256=_sha256_text("closure-core"),
        proof_sha256=proof_hash,
        toolchain=tc,
        toolchain_sha256=_sha256_text(tc),
        dependency_lock_sha256=_sha256_text(manifest),
        checker_sha256=checker_hash,
        axioms=("propext", "Classical.choice", "Quot.sound"),
        non_vacuity_witness="lean4_kernel_axioms:propext,Classical.choice,Quot.sound",
        implementation_binding={
            "implementation_id": "impl-core",
            "implementation_sha256": _sha256_text("impl-v1"),
            "binding_status": "unbound",
            "verification_receipt_id": None,
        },
        sandbox_audit_id="core-fixture-audit",
        statement_matches=True,
        kernel_replay_passed=True,
        lean_version="Lean (version 4.15.0)",
        verification_scope=scope,
    )
    return sign_broker_receipt(tmp_dir, receipt)


def run_tamper_suite() -> dict[str, Any]:
    """Run deterministic built-in tamper probes; every bad sample must be caught fail-closed."""
    probes: list[dict[str, Any]] = []

    def _record(probe_id: str, caught: bool, detail: str) -> None:
        probes.append({"probe_id": probe_id, "caught": bool(caught), "detail": detail})

    base_scope = _sample_valid_scope()

    # 1. Mutated content_sha256 digest
    bad_digest = {**base_scope, "content_sha256": "0" * 64}
    caught = False
    try:
        validate_verification_scope(bad_digest, verify_digest=True)
    except VerificationCoreError as exc:
        caught = exc.code == "digest_mismatch"
    _record("scope_mutated_digest", caught, "mutated content_sha256 must raise digest_mismatch")

    # 2. Flipped verdict without recomputing digest
    flipped_verdict = {**base_scope, "verdict": "FAIL"}
    caught = False
    try:
        validate_verification_scope(flipped_verdict, verify_digest=True)
    except VerificationCoreError as exc:
        caught = exc.code == "digest_mismatch"
    _record("scope_flipped_verdict", caught, "flipped verdict must fail digest validation")

    # 3. Swapped input_digest relative to actual artifact hash
    swapped = verify_scope_against_artifacts(
        base_scope,
        artifact_hashes={"cand-model": _sha256_text("attacker-swapped-model")},
        evidence_hashes={"ev-1": _sha256_text("core-sample-evidence")},
    )
    _record(
        "scope_swapped_input_digest",
        (swapped["ok"] is False and swapped["reason"] == "artifact_modified"),
        f"reason={swapped['reason']}",
    )

    # 4. Missing not_checked transparency
    missing_nc = {k: v for k, v in base_scope.items() if k != "not_checked"}
    caught = False
    try:
        validate_verification_scope(missing_nc, verify_digest=True)
    except VerificationCoreError as exc:
        caught = exc.code == "invalid_scope"
    _record("scope_missing_not_checked", caught, "missing not_checked must raise invalid_scope")

    # 5. Legacy PASS without scope must never silently promote
    legacy = load_verification_conclusion({"verdict": "PASS", "n_paired": 10})
    _record(
        "scope_legacy_pass_record",
        (
            legacy["verdict"] == "UNVERIFIED"
            and legacy["legacy_format"] is True
            and legacy["eligible_for_auto_promotion"] is False
        ),
        f"verdict={legacy['verdict']}",
    )

    with tempfile.TemporaryDirectory(prefix="df_core_tamper_") as tmp:
        tmp_dir = Path(tmp)
        valid_receipt = _sample_valid_signed_receipt(tmp_dir)

        # 6. Tampered receipt field without re-signing
        r_tampered = {**valid_receipt, "theorem_name": "weakened_theorem"}
        res = verify_proof_receipt_integrity(tmp_dir, r_tampered)
        _record(
            "receipt_tampered_field",
            (res["broker_signature_valid"] is False and res["effective_valid"] is False),
            f"effective_valid={res['effective_valid']}",
        )

        # 7. Re-signed receipt with mismatched scope verdict (FAIL while proved)
        bad_scope = dict(valid_receipt["verification_scope"], verdict="FAIL")
        bad_scope["content_sha256"] = compute_scope_digest(bad_scope)
        r_bad_scope = sign_broker_receipt(tmp_dir, {**valid_receipt, "verification_scope": bad_scope})
        res = verify_proof_receipt_integrity(tmp_dir, r_bad_scope)
        _record(
            "receipt_resigned_mismatched_scope_verdict",
            (res["scope_valid"] is False and res["effective_valid"] is False),
            f"scope_valid={res['scope_valid']}",
        )

        # 8. Re-signed receipt with unauthorized Lean axiom
        r_bad_ax = sign_broker_receipt(
            tmp_dir, {**valid_receipt, "axioms": ["propext", "customEvilAxiom"]}
        )
        res = verify_proof_receipt_integrity(tmp_dir, r_bad_ax)
        _record(
            "receipt_resigned_unauthorized_lean_axiom",
            res["effective_valid"] is False,
            f"effective_valid={res['effective_valid']}",
        )

        # 9. Re-signed receipt with missing/false statement_matches
        r_no_stmt = sign_broker_receipt(
            tmp_dir, {**valid_receipt, "statement_matches": False}
        )
        res = verify_proof_receipt_integrity(tmp_dir, r_no_stmt)
        _record(
            "receipt_resigned_missing_statement_matches",
            res["effective_valid"] is False,
            f"effective_valid={res['effective_valid']}",
        )

        # 10. Re-signed receipt with kernel_replay_passed=False
        r_no_replay = sign_broker_receipt(
            tmp_dir, {**valid_receipt, "kernel_replay_passed": False}
        )
        res = verify_proof_receipt_integrity(tmp_dir, r_no_replay)
        _record(
            "receipt_resigned_kernel_replay_false",
            res["effective_valid"] is False,
            f"effective_valid={res['effective_valid']}",
        )

    # 11. Lean 4 `sorry` leak
    _, hits, _ = scan_lean_source("theorem t : True := by sorry")
    _record("lean_source_sorry_leak", "sorry" in hits, f"hits={list(hits)}")

    # 12. Lean 4 comment-split `so/- -/rry` bypass
    _, hits_split, _ = scan_lean_source("theorem t : True := by so/- -/rry")
    _record(
        "lean_source_comment_split_sorry",
        "sorry" in hits_split,
        f"hits={list(hits_split)}",
    )

    false_passes = [p["probe_id"] for p in probes if not p["caught"]]
    return {
        "passed": not false_passes,
        "total_probes": len(probes),
        "caught_probes": len(probes) - len(false_passes),
        "false_passes": false_passes,
        "probes": probes,
    }


# ---------------------------------------------------------------------------
# Strict JSON parser & bundle evaluator
# ---------------------------------------------------------------------------


def parse_strict_json(raw_text: str, *, max_bytes: int = MAX_BUNDLE_JSON_BYTES) -> Any:
    """Parse one UTF-8 JSON value rejecting oversized input, duplicate keys, and NaN/Inf."""
    if not isinstance(raw_text, str):
        raise VerificationCoreError("invalid_json", "JSON payload must be a string")
    if "\0" in raw_text:
        raise VerificationCoreError("invalid_json", "JSON payload must not contain NUL bytes")
    byte_len = len(raw_text.encode("utf-8"))
    if byte_len > max_bytes:
        raise VerificationCoreError(
            "payload_too_large",
            f"JSON payload size {byte_len} bytes exceeds limit {max_bytes} bytes",
        )

    def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise VerificationCoreError("invalid_json", f"Duplicate JSON key: {key!r}")
            result[key] = value
        return result

    def _reject_constant(token: str) -> Any:
        raise VerificationCoreError("invalid_json", f"Disallowed JSON constant: {token}")

    text = raw_text.lstrip(" \t\r\n")
    decoder = json.JSONDecoder(object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    try:
        value, end = decoder.raw_decode(text)
    except VerificationCoreError:
        raise
    except ValueError as exc:
        raise VerificationCoreError("invalid_json", f"Malformed JSON payload: {exc}") from exc
    if text[end:].strip(" \t\r\n"):
        raise VerificationCoreError("invalid_json", "Trailing data after JSON value")
    return value


def evaluate_bundle(
    bundle: VerificationBundle | Mapping[str, Any],
    *,
    runtime_probe: Callable[[str], bool] | None = None,
    worker_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    lean_executable: str | Path | None = None,
) -> CoreVerificationReport:
    """Evaluate a standalone VerificationBundle and produce a canonical signed-digest report."""
    parsed = bundle if isinstance(bundle, VerificationBundle) else VerificationBundle.from_mapping(bundle)

    scope_results: list[dict[str, Any]] = []
    receipt_results: list[dict[str, Any]] = []
    obligation_results: list[dict[str, Any]] = []
    tamper_results: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    not_checked: set[str] = set()
    blocking_reasons: list[str] = []
    verdicts: list[str] = []

    for req in parsed.requests:
        if req.kind == "scope":
            try:
                if "scope" in req.payload and isinstance(req.payload["scope"], Mapping):
                    raw_scope = req.payload["scope"]
                else:
                    raw_scope = req.payload
                if (
                    req.artifact_hashes is not None
                    or req.artifact_paths is not None
                    or req.evidence_hashes is not None
                    or req.evidence_paths is not None
                ):
                    validated = validate_verification_scope(raw_scope, verify_digest=True)
                    art_check = verify_scope_against_artifacts(
                        validated,
                        artifact_hashes=req.artifact_hashes,
                        artifact_paths=req.artifact_paths,
                        evidence_hashes=req.evidence_hashes,
                        evidence_paths=req.evidence_paths,
                        strict=req.strict,
                    )
                    verdict = validated["verdict"] if art_check["ok"] else "FAIL"
                    item = {
                        "request_id": req.request_id,
                        "ok": bool(art_check["ok"]),
                        "verdict": verdict,
                        "content_sha256": validated["content_sha256"],
                        "reason": art_check["reason"],
                        "artifact_check": art_check,
                    }
                    not_checked.update(validated["not_checked"])
                else:
                    validated = validate_verification_scope(raw_scope, verify_digest=True)
                    verdict = validated["verdict"]
                    item = {
                        "request_id": req.request_id,
                        "ok": verdict == "PASS",
                        "verdict": verdict,
                        "content_sha256": validated["content_sha256"],
                        "reason": "ok",
                    }
                    not_checked.update(validated["not_checked"])
                if not item["ok"] and verdict == "FAIL":
                    blocking_reasons.append(f"{req.request_id}:{item['reason']}")
            except VerificationCoreError as exc:
                verdict = "FAIL"
                item = {
                    "request_id": req.request_id,
                    "ok": False,
                    "verdict": verdict,
                    "content_sha256": "",
                    "reason": exc.code,
                    "detail": str(exc),
                }
                blocking_reasons.append(f"{req.request_id}:{exc.code}")
            scope_results.append(item)
            checks.append({"request_id": req.request_id, "kind": "scope", "verdict": verdict, "ok": item["ok"]})
            verdicts.append(verdict)

        elif req.kind == "receipt":
            ws_root = req.workspace_root or req.payload.get("workspace_root")
            receipt_data = req.payload.get("receipt", req.payload)
            if not ws_root or not isinstance(receipt_data, Mapping):
                item = {
                    "request_id": req.request_id,
                    "ok": False,
                    "verdict": "FAIL",
                    "reason": "invalid_receipt_request",
                }
                blocking_reasons.append(f"{req.request_id}:invalid_receipt_request")
            else:
                integrity = verify_proof_receipt_integrity(
                    ws_root,
                    receipt_data,
                    current_implementation_sha256=req.current_implementation_sha256,
                )
                status = str(integrity.get("proof_status") or "")
                if integrity["effective_valid"]:
                    verdict = "PASS"
                elif status in ("unavailable", "sandbox_unavailable", "not_requested") and integrity["broker_signature_valid"]:
                    verdict = "UNVERIFIED"
                    not_checked.add("formal_runtime_unavailable")
                else:
                    verdict = "FAIL"
                    blocking_reasons.append(f"{req.request_id}:receipt_invalid")
                item = {
                    "request_id": req.request_id,
                    "ok": integrity["effective_valid"],
                    "verdict": verdict,
                    **integrity,
                }
            receipt_results.append(item)
            checks.append(
                {
                    "request_id": req.request_id,
                    "kind": "receipt",
                    "verdict": item["verdict"],
                    "ok": item["ok"],
                }
            )
            verdicts.append(item["verdict"])

        elif req.kind == "obligation":
            try:
                res = verify_obligation(
                    req.payload,
                    workspace_root=req.workspace_root,
                    runtime_probe=runtime_probe,
                    worker_runner=worker_runner,
                    lean_executable=lean_executable,
                )
                verdict = res["verdict"]
                if verdict == "UNVERIFIED":
                    not_checked.add(f"{res['engine']}_runtime_or_opt_in")
                elif verdict == "FAIL":
                    blocking_reasons.append(f"{req.request_id}:{res['reason_code']}")
                item = {"request_id": req.request_id, "ok": verdict == "PASS", **res}
            except (VerificationCoreError, ValueError) as exc:
                verdict = "FAIL"
                code = exc.code if isinstance(exc, VerificationCoreError) else "invalid_obligation"
                item = {
                    "request_id": req.request_id,
                    "ok": False,
                    "verdict": "FAIL",
                    "reason_code": code,
                    "detail": str(exc),
                }
                blocking_reasons.append(f"{req.request_id}:{code}")
            obligation_results.append(item)
            checks.append(
                {"request_id": req.request_id, "kind": "obligation", "verdict": verdict, "ok": item["ok"]}
            )
            verdicts.append(verdict)

        elif req.kind == "tamper_probe":
            probe_res = run_tamper_suite()
            verdict = "PASS" if probe_res["passed"] else "FAIL"
            if not probe_res["passed"]:
                blocking_reasons.append(
                    f"{req.request_id}:tamper_false_passes:{','.join(probe_res['false_passes'])}"
                )
            item = {"request_id": req.request_id, "ok": probe_res["passed"], "verdict": verdict, **probe_res}
            tamper_results.append(item)
            checks.append(
                {"request_id": req.request_id, "kind": "tamper_probe", "verdict": verdict, "ok": item["ok"]}
            )
            verdicts.append(verdict)

    if any(v == "FAIL" for v in verdicts):
        overall = "FAIL"
    elif any(v == "INCONCLUSIVE" for v in verdicts):
        overall = "INCONCLUSIVE"
    elif any(v == "UNVERIFIED" for v in verdicts):
        overall = "UNVERIFIED"
    elif verdicts and all(v == "PASS" for v in verdicts):
        overall = "PASS"
    else:
        overall = "UNVERIFIED"

    scope_summary = {"count": len(scope_results), "results": scope_results}
    receipt_summary = {"count": len(receipt_results), "results": receipt_results}
    obligation_summary = {"count": len(obligation_results), "results": obligation_results}
    tamper_summary = {"count": len(tamper_results), "results": tamper_results}

    body: dict[str, Any] = {
        "schema_version": CORE_VERIFIER_SCHEMA_VERSION,
        "bundle_id": parsed.bundle_id,
        "verdict": overall,
        "ok": overall == "PASS" and not blocking_reasons,
        "scope_check": scope_summary,
        "receipt_check": receipt_summary,
        "obligation_check": obligation_summary,
        "tamper_probe": tamper_summary,
        "checks": tuple(checks),
        "not_checked": tuple(sorted(not_checked)),
        "blocking_reasons": tuple(blocking_reasons),
    }
    digest = _compute_report_digest(
        {
            **body,
            "checks": list(body["checks"]),
            "not_checked": list(body["not_checked"]),
            "blocking_reasons": list(body["blocking_reasons"]),
        }
    )
    return CoreVerificationReport(**body, content_sha256=digest)


def evaluate_bundle_json(
    payload_json: str,
    *,
    max_bytes: int = MAX_BUNDLE_JSON_BYTES,
    runtime_probe: Callable[[str], bool] | None = None,
    worker_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    lean_executable: str | Path | None = None,
) -> str:
    """Pure JSON-in/JSON-out bundle runner rejecting invalid/oversized/NaN inputs fail-closed."""
    parsed = parse_strict_json(payload_json, max_bytes=max_bytes)
    if not isinstance(parsed, dict):
        raise VerificationCoreError("invalid_bundle", "Top-level JSON value must be an object")
    bundle = VerificationBundle.from_mapping(parsed)
    report = evaluate_bundle(
        bundle,
        runtime_probe=runtime_probe,
        worker_runner=worker_runner,
        lean_executable=lean_executable,
    )
    return report.to_json()


# ---------------------------------------------------------------------------
# Import isolation audit & bidirectional parity verification (DF-126 & DF-138)
# ---------------------------------------------------------------------------


def _matches_forbidden_prefix(module_name: str) -> bool:
    for prefix in FORBIDDEN_CORE_IMPORT_PREFIXES:
        if module_name == prefix or module_name.startswith(prefix + "."):
            return True
    return False


def audit_core_imports(
    *,
    module_path: Path | None = None,
    run_subprocess: bool = True,
) -> dict[str, Any]:
    """Verify verification_core.py uses pure stdlib with zero Desktop/Studio/ML imports."""
    target = Path(module_path) if module_path is not None else Path(__file__).resolve()
    source = target.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(target))

    imported_modules: set[str] = set()
    relative_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                relative_imports.append(node.module or ".")
            elif node.module:
                imported_modules.add(node.module)

    non_stdlib = sorted(
        m for m in imported_modules if m.split(".", 1)[0] not in sys.stdlib_module_names
    )
    static_forbidden = sorted(m for m in imported_modules if _matches_forbidden_prefix(m))

    subprocess_forbidden: list[str] = []
    subprocess_ok = True
    subprocess_error = ""
    if run_subprocess:
        src_root = target.parent.parent
        probe = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(src_root)!r})\n"
            "import dataforge_workbench.verification_core\n"
            f"prefixes = {FORBIDDEN_CORE_IMPORT_PREFIXES!r}\n"
            "bad = sorted(m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in prefixes))\n"
            "print(json.dumps({'bad': bad, 'df_loaded': sorted(m for m in sys.modules if m.startswith('dataforge_workbench'))}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-c", probe],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            subprocess_ok = False
            subprocess_error = (proc.stderr or proc.stdout).strip()[:400]
        else:
            info = json.loads(proc.stdout)
            subprocess_forbidden = list(info.get("bad") or [])

    clean = (
        not relative_imports
        and not non_stdlib
        and not static_forbidden
        and subprocess_ok
        and not subprocess_forbidden
    )
    return {
        "clean": clean,
        "relative_imports": relative_imports,
        "non_stdlib_imports": non_stdlib,
        "static_forbidden": static_forbidden,
        "subprocess_checked": run_subprocess,
        "subprocess_ok": subprocess_ok,
        "subprocess_forbidden": subprocess_forbidden,
        "subprocess_error": subprocess_error,
    }


def _load_df126_standalone(repo_src: Path) -> Any:
    vs_path = repo_src / "dataforge_workbench" / "impact" / "verification_scope.py"
    if not vs_path.is_file():
        raise FileNotFoundError(f"Missing DF-126 module at {vs_path}")
    spec = importlib.util.spec_from_file_location("_df126_parity_ref", vs_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load spec for {vs_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _invoke_df138_batch_subprocess(
    repo_src: Path,
    workspace_root: Path,
    cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run DF-138 verify_proof_receipt_integrity in a child process to keep caller clean."""
    helper = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(repo_src)!r})\n"
        "from dataforge_workbench.research_map.formal_gate import verify_proof_receipt_integrity\n"
        "payload = json.loads(sys.stdin.read())\n"
        "ws = payload['workspace_root']\n"
        "out = []\n"
        "for case in payload['cases']:\n"
        "    res = verify_proof_receipt_integrity(\n"
        "        ws, case['receipt'],\n"
        "        current_implementation_sha256=case.get('current_implementation_sha256'),\n"
        "    )\n"
        "    out.append(res)\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", helper],
        input=json.dumps({"workspace_root": str(workspace_root), "cases": cases}),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"DF-138 subprocess failed ({proc.returncode}): {(proc.stderr or proc.stdout).strip()[:400]}"
        )
    return list(json.loads(proc.stdout))


def check_bidirectional_parity(
    *,
    repo_src: Path | None = None,
    df126_module: Any | None = None,
    df138_verifier: Callable[[Path | str, Mapping[str, Any], str | None], Mapping[str, Any]]
    | None = None,
    extra_import_violations: list[str] | tuple[str, ...] = (),
    run_subprocess_audit: bool = True,
) -> dict[str, Any]:
    """Verify forward and reverse parity between verification_core and DF-126 / DF-138."""
    src_root = Path(repo_src) if repo_src is not None else Path(__file__).resolve().parent.parent
    blocking_reasons: list[str] = []
    forward_mismatches: list[dict[str, Any]] = []
    reverse_mismatches: list[dict[str, Any]] = []
    checked_fixtures = 0

    # 1. Import isolation audit
    import_audit = audit_core_imports(run_subprocess=run_subprocess_audit)
    if extra_import_violations:
        import_audit["clean"] = False
        import_audit["injected_violations"] = list(extra_import_violations)
    if not import_audit["clean"]:
        blocking_reasons.append("forbidden_imports_detected")

    # 2. Tamper suite
    tamper_suite = run_tamper_suite()
    if not tamper_suite["passed"]:
        blocking_reasons.append("tamper_suite_false_pass")

    # 3. DF-126 scope forward & reverse parity
    df126 = df126_module
    if df126 is None:
        try:
            df126 = _load_df126_standalone(src_root)
        except (OSError, ImportError, AttributeError) as exc:
            blocking_reasons.append(f"df126_unavailable:{type(exc).__name__}")
            df126 = None

    if df126 is not None:
        scope_specs = [
            {
                "name": "valid_pass",
                "kwargs": {
                    "method": "paired_eval",
                    "inputs": [{"role": "candidate", "path_or_id": "cand", "sha256": _sha256_text("c1"), "bytes": 4}],
                    "versions": {
                        "app_version": "1.0",
                        "model_id": "m",
                        "model_sha256": _sha256_text("w"),
                        "dataset_version": "d1",
                        "evaluator_version": "e1",
                        "runtime_id": "r1",
                    },
                    "assumptions": ["a1"],
                    "sample_count": 12,
                    "split": "held_out",
                    "holdout_isolated": True,
                    "not_checked": ["gpu_run"],
                    "verdict": "PASS",
                    "evidence_refs": [{"id": "ev", "kind": "json", "sha256": _sha256_text("ev1")}],
                },
            },
            {
                "name": "incomplete_unverified",
                "kwargs": {
                    "method": "simulation_only",
                    "inputs": [],
                    "versions": {
                        "app_version": "1.0",
                        "model_id": "m",
                        "model_sha256": _sha256_text("w"),
                        "dataset_version": "d1",
                        "evaluator_version": "e1",
                    },
                    "assumptions": [],
                    "sample_count": 0,
                    "split": "unknown",
                    "holdout_isolated": False,
                    "not_checked": ["real_eval", "gpu_run"],
                    "verdict": "UNVERIFIED",
                    "evidence_refs": [],
                },
            },
            {
                "name": "valid_fail",
                "kwargs": {
                    "method": "paired_eval",
                    "inputs": [],
                    "versions": {
                        "app_version": "1.0",
                        "model_id": "m",
                        "model_sha256": _sha256_text("w"),
                        "dataset_version": "d1",
                        "evaluator_version": "e1",
                    },
                    "assumptions": ["a1"],
                    "sample_count": 5,
                    "split": "dev",
                    "holdout_isolated": False,
                    "not_checked": ["ood"],
                    "verdict": "FAIL",
                    "evidence_refs": [],
                },
            },
        ]
        for spec in scope_specs:
            checked_fixtures += 1
            df_scope = df126.build_verification_scope(**spec["kwargs"])
            core_scope = build_verification_scope(**spec["kwargs"])
            # Forward: DF-126 scope -> core digest/verdict match
            try:
                core_val = validate_verification_scope(df_scope, verify_digest=True)
            except VerificationCoreError as exc:
                forward_mismatches.append(
                    {
                        "fixture": f"df126:{spec['name']}",
                        "error_code": exc.code,
                        "detail": str(exc),
                    }
                )
            else:
                if (
                    core_val["content_sha256"] != df_scope["content_sha256"]
                    or core_val["verdict"] != df_scope["verdict"]
                    or core_scope["content_sha256"] != df_scope["content_sha256"]
                ):
                    forward_mismatches.append(
                        {
                            "fixture": f"df126:{spec['name']}",
                            "df_digest": df_scope["content_sha256"],
                            "core_digest": core_val["content_sha256"],
                            "df_verdict": df_scope["verdict"],
                            "core_verdict": core_val["verdict"],
                        }
                    )
            # Reverse: core scope -> DF-126 validator accepts valid and rejects tampered
            df_val = df126.validate_verification_scope(core_scope, verify_digest=True)
            if (
                df_val["content_sha256"] != core_scope["content_sha256"]
                or df_val["verdict"] != core_scope["verdict"]
            ):
                reverse_mismatches.append(
                    {
                        "fixture": f"df126_reverse_valid:{spec['name']}",
                        "core_digest": core_scope["content_sha256"],
                        "df_digest": df_val["content_sha256"],
                    }
                )
            tampered = {**core_scope, "sample_count": core_scope["sample_count"] + 1}
            df_rejected = False
            core_rejected = False
            try:
                df126.validate_verification_scope(tampered, verify_digest=True)
            except ValueError:
                df_rejected = True
            try:
                validate_verification_scope(tampered, verify_digest=True)
            except VerificationCoreError:
                core_rejected = True
            if df_rejected != core_rejected or not df_rejected:
                reverse_mismatches.append(
                    {
                        "fixture": f"df126_reverse_tampered:{spec['name']}",
                        "df_rejected": df_rejected,
                        "core_rejected": core_rejected,
                    }
                )

    # 4. DF-138 receipt integrity forward & reverse parity
    with tempfile.TemporaryDirectory(prefix="df_core_parity_") as tmp:
        ws_dir = Path(tmp)
        valid_receipt = _sample_valid_signed_receipt(ws_dir)
        bad_scope = dict(valid_receipt["verification_scope"], verdict="FAIL")
        bad_scope["content_sha256"] = compute_scope_digest(bad_scope)
        receipt_cases = [
            {"name": "valid_proved", "receipt": valid_receipt, "current_implementation_sha256": None},
            {
                "name": "tampered_theorem",
                "receipt": {**valid_receipt, "theorem_name": "other"},
                "current_implementation_sha256": None,
            },
            {
                "name": "resigned_bad_axiom",
                "receipt": sign_broker_receipt(ws_dir, {**valid_receipt, "axioms": ["propext", "evilAxiom"]}),
                "current_implementation_sha256": None,
            },
            {
                "name": "resigned_mismatched_scope",
                "receipt": sign_broker_receipt(ws_dir, {**valid_receipt, "verification_scope": bad_scope}),
                "current_implementation_sha256": None,
            },
            {
                "name": "resigned_statement_mismatch",
                "receipt": sign_broker_receipt(ws_dir, {**valid_receipt, "statement_matches": False}),
                "current_implementation_sha256": None,
            },
            {
                "name": "resigned_replay_false",
                "receipt": sign_broker_receipt(ws_dir, {**valid_receipt, "kernel_replay_passed": False}),
                "current_implementation_sha256": None,
            },
            {
                "name": "stale_impl_hash",
                "receipt": valid_receipt,
                "current_implementation_sha256": _sha256_text("different-impl"),
            },
        ]

        df138_results: list[dict[str, Any]] | None = None
        if df138_verifier is not None:
            df138_results = [
                dict(
                    df138_verifier(
                        ws_dir, case["receipt"], case.get("current_implementation_sha256")
                    )
                )
                for case in receipt_cases
            ]
        else:
            try:
                df138_results = _invoke_df138_batch_subprocess(src_root, ws_dir, receipt_cases)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                blocking_reasons.append(f"df138_unavailable:{type(exc).__name__}")

        if df138_results is not None:
            for case, df_res in zip(receipt_cases, df138_results, strict=True):
                checked_fixtures += 1
                core_res = verify_proof_receipt_integrity(
                    ws_dir,
                    case["receipt"],
                    current_implementation_sha256=case.get("current_implementation_sha256"),
                )
                if core_res != df_res:
                    forward_mismatches.append(
                        {
                            "fixture": f"df138:{case['name']}",
                            "df_result": df_res,
                            "core_result": core_res,
                        }
                    )
                    reverse_mismatches.append(
                        {
                            "fixture": f"df138_reverse:{case['name']}",
                            "df_effective_valid": df_res.get("effective_valid"),
                            "core_effective_valid": core_res.get("effective_valid"),
                        }
                    )

    if forward_mismatches:
        blocking_reasons.append(f"forward_parity_mismatches:{len(forward_mismatches)}")
    if reverse_mismatches:
        blocking_reasons.append(f"reverse_parity_mismatches:{len(reverse_mismatches)}")
    if checked_fixtures == 0:
        blocking_reasons.append("no_parity_fixtures_checked")

    extraction_ready = not blocking_reasons
    return {
        "extraction_ready": extraction_ready,
        "blocking_reasons": blocking_reasons,
        "forward_parity": {"ok": not forward_mismatches, "mismatches": forward_mismatches},
        "reverse_parity": {"ok": not reverse_mismatches, "mismatches": reverse_mismatches},
        "import_audit": import_audit,
        "tamper_suite": tamper_suite,
        "checked_fixtures": checked_fixtures,
        "core_schema_version": CORE_VERIFIER_SCHEMA_VERSION,
    }


__all__ = [
    "ALLOWED_LEAN_AXIOMS",
    "CORE_VERIFIER_SCHEMA_VERSION",
    "FORBIDDEN_CORE_IMPORT_PREFIXES",
    "FORBIDDEN_LEAN_TOKENS",
    "FORMAL_ENGINES",
    "KNOWN_VERIFICATION_METHODS",
    "MAX_BUNDLE_JSON_BYTES",
    "NUMERIC_DOMAIN_SCOPES",
    "OPTIONAL_VERSION_KEYS",
    "REQUIRED_VERSION_KEYS",
    "VALID_REQUEST_KINDS",
    "VALID_VERDICTS",
    "VERIFICATION_SCOPE_SCHEMA_VERSION",
    "CoreVerificationReport",
    "VerificationBundle",
    "VerificationCoreError",
    "VerificationRequest",
    "audit_core_imports",
    "build_verification_scope",
    "canonical_json_bytes",
    "check_bidirectional_parity",
    "compute_scope_digest",
    "compute_sha256_file",
    "detect_formal_runtimes",
    "evaluate_bundle",
    "evaluate_bundle_json",
    "load_verification_conclusion",
    "parse_strict_json",
    "run_tamper_suite",
    "scan_lean_source",
    "sign_broker_receipt",
    "validate_verification_scope",
    "verify_broker_receipt",
    "verify_obligation",
    "verify_proof_receipt_integrity",
    "verify_scope_against_artifacts",
]
