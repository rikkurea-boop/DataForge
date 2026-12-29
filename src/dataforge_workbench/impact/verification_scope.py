"""Pure-stdlib, tamper-evident verification scope records (DF-126 / Audit A3 & A8).

This module intentionally has zero imports from ``dataforge_workbench.studio``,
``apps/``, or third-party packages so it can be extracted or reused standalone.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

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
_INPUT_REQUIRED_KEYS = frozenset({"role", "path_or_id", "sha256"})
_INPUT_ALLOWED_KEYS = _INPUT_REQUIRED_KEYS | {"bytes"}
_EVIDENCE_REQUIRED_KEYS = frozenset({"id", "kind", "sha256"})
_EVIDENCE_ALLOWED_KEYS = _EVIDENCE_REQUIRED_KEYS | {"path"}
_CORE_FIELDS = (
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
_LOADER_METADATA_KEYS = frozenset(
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
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LEGACY_BASE_NOT_CHECKED = ("legacy_missing_scope", "legacy_missing_evidence_hashes")


class VerificationScopeError(ValueError):
    """Fail-closed validation or integrity error for verification scope records."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or "\0" in value:
        raise VerificationScopeError("invalid_scope", f"{field_name} must be a non-empty string")
    cleaned = value.strip()
    if not cleaned:
        raise VerificationScopeError("invalid_scope", f"{field_name} must be a non-empty string")
    return cleaned


def _require_sha256(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise VerificationScopeError(
            "invalid_scope",
            f"{field_name} must be a 64-character lowercase hexadecimal SHA-256 digest",
        )
    return value


def _normalize_string_list(values: Any, field_name: str) -> list[str]:
    if not isinstance(values, (list, tuple)):
        raise VerificationScopeError("invalid_scope", f"{field_name} must be a list of strings")
    cleaned = [_require_non_empty_str(item, f"{field_name}[{idx}]") for idx, item in enumerate(values)]
    return sorted(set(cleaned))


def _normalize_inputs(inputs: Any) -> list[dict[str, Any]]:
    if not isinstance(inputs, (list, tuple)):
        raise VerificationScopeError("invalid_scope", "inputs must be a list of artifact descriptors")
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(inputs):
        if not isinstance(item, Mapping):
            raise VerificationScopeError("invalid_scope", f"inputs[{idx}] must be a mapping")
        unknown = set(item) - _INPUT_ALLOWED_KEYS
        if unknown:
            raise VerificationScopeError(
                "invalid_scope",
                f"inputs[{idx}] contains unsupported keys: {sorted(unknown)}",
            )
        missing = _INPUT_REQUIRED_KEYS - set(item)
        if missing:
            raise VerificationScopeError(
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
                raise VerificationScopeError(
                    "invalid_scope", f"inputs[{idx}].bytes must be a non-negative integer"
                )
            entry["bytes"] = size
        normalized.append(entry)
    normalized.sort(key=lambda row: (row["role"], row["path_or_id"], row["sha256"]))
    return normalized


def _normalize_evidence_refs(evidence_refs: Any) -> list[dict[str, Any]]:
    if not isinstance(evidence_refs, (list, tuple)):
        raise VerificationScopeError(
            "invalid_scope", "evidence_refs must be a list of evidence descriptors"
        )
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(evidence_refs):
        if not isinstance(item, Mapping):
            raise VerificationScopeError("invalid_scope", f"evidence_refs[{idx}] must be a mapping")
        unknown = set(item) - _EVIDENCE_ALLOWED_KEYS
        if unknown:
            raise VerificationScopeError(
                "invalid_scope",
                f"evidence_refs[{idx}] contains unsupported keys: {sorted(unknown)}",
            )
        missing = _EVIDENCE_REQUIRED_KEYS - set(item)
        if missing:
            raise VerificationScopeError(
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
        raise VerificationScopeError("invalid_scope", "versions must be a mapping")
    missing = [key for key in REQUIRED_VERSION_KEYS if key not in versions]
    if missing:
        raise VerificationScopeError(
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
    """Compute the canonical deterministic SHA-256 digest excluding content_sha256."""
    payload = {key: record[key] for key in _CORE_FIELDS if key in record}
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
    """Build, validate, and digest a v1.0 verification scope record."""
    if type(sample_count) is not int or sample_count < 0:
        raise VerificationScopeError("invalid_scope", "sample_count must be a non-negative integer")
    if type(holdout_isolated) is not bool:
        raise VerificationScopeError("invalid_scope", "holdout_isolated must be a boolean")
    clean_verdict = _require_non_empty_str(verdict, "verdict")
    if clean_verdict not in VALID_VERDICTS:
        raise VerificationScopeError(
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
        raise VerificationScopeError(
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
        raise VerificationScopeError("invalid_scope", "Verification scope must be a mapping")
    if record.get("legacy_format") is True:
        raise VerificationScopeError(
            "legacy_format", "Legacy verification record lacks a complete v1.0 scope"
        )
    schema_version = record.get("schema_version")
    if schema_version != VERIFICATION_SCOPE_SCHEMA_VERSION:
        raise VerificationScopeError(
            "invalid_scope",
            f"Unsupported verification scope schema_version: {schema_version!r}",
        )
    allowed_keys = set(_CORE_FIELDS) | {"content_sha256"} | _LOADER_METADATA_KEYS
    unknown = set(record) - allowed_keys
    if unknown:
        raise VerificationScopeError(
            "invalid_scope",
            f"Verification scope contains unsupported keys: {sorted(unknown)}",
        )
    missing = [key for key in _CORE_FIELDS if key not in record]
    if missing:
        raise VerificationScopeError(
            "invalid_scope", f"Verification scope missing required keys: {missing}"
        )
    if record["legacy_format"] is not False:
        raise VerificationScopeError("invalid_scope", "legacy_format must be False for v1.0 records")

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
            raise VerificationScopeError(
                "digest_mismatch", "content_sha256 is missing or not a valid SHA-256 hex digest"
            )
        if not hmac.compare_digest(recorded_digest, normalized["content_sha256"]):
            raise VerificationScopeError(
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
        return False, "modified", f"byte size mismatch: expected {expected_bytes}, got {actual_bytes}"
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
    """Fail-closed verification of scope digest, input artifacts, and evidence references."""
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
    except VerificationScopeError as exc:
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
                    {"code": "artifact_missing", "target": path_or_id, "detail": "artifact hash missing"}
                )
            else:
                issues.append(
                    {"code": "artifact_modified", "target": path_or_id, "detail": "artifact hash mismatch"}
                )
            continue
        found_path, actual_path = _lookup_mapping(artifact_paths, path_or_id, role)
        if found_path:
            if actual_path is None:
                issues.append(
                    {"code": "artifact_missing", "target": path_or_id, "detail": "artifact path is None"}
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
                    {"code": "evidence_missing", "target": ev_id, "detail": "evidence hash missing"}
                )
            else:
                issues.append(
                    {"code": "artifact_modified", "target": ev_id, "detail": "evidence hash mismatch"}
                )
            continue
        found_path, actual_path = _lookup_mapping(evidence_paths, ev_id, ev_path)
        if found_path:
            if actual_path is None:
                issues.append(
                    {"code": "evidence_missing", "target": ev_id, "detail": "evidence path is None"}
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
        fallback_path = ev_path if ev_path is not None else (ev_id if Path(ev_id).is_absolute() else None)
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
    split = raw_split.strip() if isinstance(raw_split, str) and raw_split.strip() and "\0" not in raw_split else "unknown"

    warnings = ["Loaded legacy pre-DF-126 verification conclusion without scope or evidence hashes."]
    # Never silently promote a legacy PASS without evidence into a trusted PASS.
    if legacy_verdict == "PASS":
        effective_verdict = "UNVERIFIED"
        warnings.append("Legacy PASS downgraded to UNVERIFIED because scope and evidence hashes are absent.")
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
        raise VerificationScopeError("invalid_scope", "Verification conclusion must be a mapping")

    wrapped = raw.get("verification_scope")
    if wrapped is not None:
        if not isinstance(wrapped, Mapping):
            raise VerificationScopeError(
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


def attach_verification_scope(
    conclusion: Mapping[str, Any],
    scope: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a shallow copy of conclusion with a validated v1.0 verification_scope attached."""
    if not isinstance(conclusion, Mapping):
        raise VerificationScopeError("invalid_scope", "conclusion must be a mapping")
    validated = validate_verification_scope(scope, verify_digest=True)
    return {**conclusion, "verification_scope": validated}


__all__ = [
    "KNOWN_VERIFICATION_METHODS",
    "REQUIRED_VERSION_KEYS",
    "VALID_VERDICTS",
    "VERIFICATION_SCOPE_SCHEMA_VERSION",
    "VerificationScopeError",
    "attach_verification_scope",
    "build_verification_scope",
    "compute_scope_digest",
    "compute_sha256_file",
    "load_verification_conclusion",
    "validate_verification_scope",
    "verify_scope_against_artifacts",
]
