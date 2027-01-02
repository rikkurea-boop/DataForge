"""Phase 3 compilation state machine and single atomic human approval bundle (R04)."""

from __future__ import annotations

import ast
import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import Any

from ..state.locks import LocalFileLock
from ..studio.models import atomic_write_text
from .autonomy import is_valid_human_actor as _is_valid_human_actor
from .autonomy import verify_sandbox_auto_policy
from .receipt_broker import sign_broker_receipt, verify_broker_receipt
from .schema import workspace_path
from .schema_v2 import canonical_bytes, check_id, compute_function_ast_hash

COMPILE_STATES = (
    "plan",
    "analysis",
    "codegen",
    "awaiting_approval",
    "approved",
    "verified",
    "stale_or_failed",
)

_APPROVAL_SCHEMA_HUMAN = "dataforge.paper2exec.human_approval.v1"
_APPROVAL_SCHEMA_POLICY = "dataforge.paper2exec.policy_approval.v1"


def _sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _sha256_obj(obj: Any) -> str:
    return _sha256_bytes(canonical_bytes(obj))


def _compile_dir(workspace_root: Path | str, project_id: str) -> Path:
    pid = check_id(project_id)
    root = Path(workspace_root).resolve()
    directory = workspace_path(Path("research_map") / f"{pid}.compile", root)
    if directory.is_symlink():
        raise ValueError("Unsafe compile directory")
    return directory


def _artifact_path(workspace_root: Path | str, project_id: str, artifact_id: str) -> Path:
    aid = check_id(artifact_id)
    directory = _compile_dir(workspace_root, project_id)
    path = workspace_path(directory / f"{aid}.json", Path(workspace_root).resolve())
    if path.is_symlink():
        raise ValueError("Unsafe compile artifact path")
    return path


@contextmanager
def _artifact_lock(workspace_root: Path | str, project_id: str, artifact_id: str):
    aid = check_id(artifact_id)
    directory = _compile_dir(workspace_root, project_id)
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = workspace_path(directory / f"{aid}.lock", Path(workspace_root).resolve())
    if lock_path.is_symlink():
        raise ValueError("Unsafe compile lock path")
    with LocalFileLock(lock_path, timeout=10):
        yield


def _write_artifact(workspace_root: Path | str, artifact: dict[str, Any]) -> Path:
    path = _artifact_path(workspace_root, artifact["project_id"], artifact["artifact_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path,
        json.dumps(artifact, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True),
    )
    return path


def load_compile_artifact(
    workspace_root: Path | str, project_id: str, artifact_id: str
) -> dict[str, Any]:
    path = _artifact_path(workspace_root, project_id, artifact_id)
    if not path.is_file():
        raise FileNotFoundError(f"Unknown compile artifact: {artifact_id}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("project_id") != project_id or data.get("artifact_id") != artifact_id:
        raise ValueError("Corrupted compile artifact metadata")
    return data


def list_compile_artifacts(workspace_root: Path | str, project_id: str) -> list[dict[str, Any]]:
    directory = _compile_dir(workspace_root, project_id)
    if not directory.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for entry in sorted(directory.glob("*.json")):
        if entry.is_symlink() or not entry.is_file():
            continue
        try:
            data = json.loads(entry.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("project_id") == project_id:
            items.append(data)
    return items


def _math_fields(payload):
    # Keep declarations inside the approval digest, including top-level shorthand.
    return {
        k: payload[k]
        for k in ("math_ir", "probabilities", "math_checks", "formal_obligations")
        if k in payload
    }


def compute_approval_bundle_digest(
    script_text: str,
    test_text: str,
    contract_payload: dict[str, Any],
    verification_plan_payload: dict[str, Any],
) -> str:
    """Single combined SHA-256 over script, test, contract, and verification plan."""
    if not isinstance(script_text, str) or not isinstance(test_text, str):
        raise TypeError("script_text and test_text must be strings")
    if not isinstance(contract_payload, dict) or not isinstance(verification_plan_payload, dict):
        raise TypeError("contract_payload and verification_plan_payload must be dicts")
    bundle = {
        "schema": "dataforge.paper2exec.approval_bundle.v1",
        "script_sha256": _sha256_bytes(script_text.encode("utf-8")),
        "test_sha256": _sha256_bytes(test_text.encode("utf-8")),
        "contract_sha256": _sha256_obj(contract_payload),
        "verification_plan_sha256": _sha256_obj(verification_plan_payload),
    }
    return _sha256_obj(bundle)


def _current_bundle_digest(artifact: dict[str, Any]) -> str:
    return compute_approval_bundle_digest(
        artifact.get("script_text", ""),
        artifact.get("test_text", ""),
        artifact.get("contract_payload") or {},
        artifact.get("verification_plan_payload") or {},
    )


def _cross_check_symbol_bindings(
    script_text: str, symbol_bindings: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    ast.parse(script_text)
    verified: list[dict[str, Any]] = []
    for binding in symbol_bindings:
        if not isinstance(binding, dict):
            raise ValueError("Invalid symbol binding")
        symbol = str(binding.get("symbol") or "").strip()
        fn_name = str(binding.get("function_name") or "").strip()
        if not symbol or not fn_name:
            raise ValueError("Symbol binding requires symbol and function_name")
        ast_hash = compute_function_ast_hash(script_text, fn_name)
        verified.append(
            {
                **binding,
                "symbol": symbol,
                "function_name": fn_name,
                "function_ast_hash": ast_hash,
            }
        )
    return verified


def _invalidate_if_approval_stale(artifact: dict[str, Any]) -> None:
    if artifact.get("approval") is not None:
        artifact["approval"] = None
        artifact["verification_receipt_id"] = None
        artifact["state"] = "stale_or_failed"
        artifact["reason_code"] = "stale_bundle_digest"


def submit_compile_plan(
    workspace_root: Path | str, project_id: str, payload: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Expected plan payload object")
    aid = check_id(str(payload.get("artifact_id") or "compile-1"))
    claim_ids = payload.get("claim_ids") or []
    if not isinstance(claim_ids, list) or not all(isinstance(c, str) and c.strip() for c in claim_ids):
        raise ValueError("claim_ids must be a list of non-empty strings")
    contract_payload = payload.get("contract_payload") or {}
    verification_plan_payload = payload.get("verification_plan_payload") or {}
    if not isinstance(contract_payload, dict) or not isinstance(verification_plan_payload, dict):
        raise ValueError("contract_payload and verification_plan_payload must be JSON objects")
    with _artifact_lock(workspace_root, project_id, aid):
        artifact = {
            "schema": "dataforge.paper2exec.compile_artifact.v1",
            "project_id": project_id,
            "artifact_id": aid,
            "state": "plan",
            "reason_code": "plan_recorded",
            "claim_ids": list(dict.fromkeys(claim_ids)),
            "plan": payload.get("plan") or {},
            "analysis": {},
            "symbol_bindings": list(payload.get("symbol_bindings") or []),
            "contract_payload": contract_payload,
            "verification_plan_payload": {**verification_plan_payload, **_math_fields(payload)},
            "script_text": "",
            "test_text": "",
            "bundle_sha256": "",
            "approval": None,
            "verification_receipt_id": None,
            "revision": 1,
        }
        _write_artifact(workspace_root, artifact)
        return artifact


def submit_compile_analysis(
    workspace_root: Path | str, project_id: str, artifact_id: str, payload: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Expected analysis payload object")
    with _artifact_lock(workspace_root, project_id, artifact_id):
        artifact = load_compile_artifact(workspace_root, project_id, artifact_id)
        had_approval = artifact.get("approval") is not None
        artifact["analysis"] = payload.get("analysis") or payload
        if "symbol_bindings" in payload:
            artifact["symbol_bindings"] = list(payload["symbol_bindings"])
        if "contract_payload" in payload:
            if not isinstance(payload["contract_payload"], dict):
                raise ValueError("contract_payload must be a JSON object")
            artifact["contract_payload"] = payload["contract_payload"]
        if "verification_plan_payload" in payload:
            if not isinstance(payload["verification_plan_payload"], dict):
                raise ValueError("verification_plan_payload must be a JSON object")
            artifact["verification_plan_payload"] = dict(payload["verification_plan_payload"])
        artifact["verification_plan_payload"].update(_math_fields(payload))
        if had_approval:
            _invalidate_if_approval_stale(artifact)
        else:
            artifact["state"] = "analysis"
            artifact["reason_code"] = "analysis_recorded"
        artifact["revision"] = int(artifact.get("revision", 0)) + 1
        artifact["bundle_sha256"] = _current_bundle_digest(artifact) if artifact.get("script_text") else ""
        _write_artifact(workspace_root, artifact)
        return artifact


def submit_compile_codegen(
    workspace_root: Path | str, project_id: str, artifact_id: str, payload: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Expected codegen payload object")
    script_text = payload.get("script_text")
    test_text = payload.get("test_text", "")
    if not isinstance(script_text, str) or not script_text.strip():
        raise ValueError("script_text must be a non-empty Python source string")
    if not isinstance(test_text, str):
        raise ValueError("test_text must be a string")
    with _artifact_lock(workspace_root, project_id, artifact_id):
        artifact = load_compile_artifact(workspace_root, project_id, artifact_id)
        had_approval = artifact.get("approval") is not None
        bindings = payload.get("symbol_bindings", artifact.get("symbol_bindings") or [])
        checked_bindings = _cross_check_symbol_bindings(script_text, bindings)
        if "contract_payload" in payload:
            if not isinstance(payload["contract_payload"], dict):
                raise ValueError("contract_payload must be a JSON object")
            artifact["contract_payload"] = payload["contract_payload"]
        if "verification_plan_payload" in payload:
            if not isinstance(payload["verification_plan_payload"], dict):
                raise ValueError("verification_plan_payload must be a JSON object")
            artifact["verification_plan_payload"] = dict(payload["verification_plan_payload"])
        artifact["verification_plan_payload"].update(_math_fields(payload))
        new_digest = compute_approval_bundle_digest(
            script_text,
            test_text,
            artifact.get("contract_payload") or {},
            artifact.get("verification_plan_payload") or {},
        )
        old_digest = artifact.get("bundle_sha256", "")
        artifact["script_text"] = script_text
        artifact["test_text"] = test_text
        artifact["symbol_bindings"] = checked_bindings
        artifact["implementation_sha256"] = _sha256_bytes(script_text.encode("utf-8"))
        artifact["bundle_sha256"] = new_digest
        if had_approval and new_digest != old_digest:
            _invalidate_if_approval_stale(artifact)
        else:
            artifact["approval"] = None
            artifact["verification_receipt_id"] = None
            artifact["state"] = "awaiting_approval"
            artifact["reason_code"] = "awaiting_human_approval"
        artifact["revision"] = int(artifact.get("revision", 0)) + 1
        _write_artifact(workspace_root, artifact)
        return artifact


def record_human_approval(
    workspace_root: Path | str,
    project_id: str,
    artifact_id: str,
    bundle_sha256: str,
    human_actor: str,
    *,
    via_mcp: bool = False,
) -> dict[str, Any]:
    """Host/UI/CLI-only single atomic approval for script + test + contract + plan."""
    if via_mcp:
        raise PermissionError("Human approval bundle cannot be signed via MCP")
    if not _is_valid_human_actor(human_actor):
        raise PermissionError("A non-agent human_actor is required to approve bundle")
    with _artifact_lock(workspace_root, project_id, artifact_id):
        artifact = load_compile_artifact(workspace_root, project_id, artifact_id)
        if not artifact.get("script_text"):
            raise ValueError("Cannot approve artifact without generated script_text")
        actual_digest = _current_bundle_digest(artifact)
        if bundle_sha256 != actual_digest:
            _invalidate_if_approval_stale(artifact)
            artifact["bundle_sha256"] = actual_digest
            artifact["revision"] = int(artifact.get("revision", 0)) + 1
            _write_artifact(workspace_root, artifact)
            raise ValueError("Approval bundle_sha256 does not match current artifact")
        approval_payload = sign_broker_receipt(
            workspace_root,
            {
                "schema": _APPROVAL_SCHEMA_HUMAN,
                "project_id": project_id,
                "artifact_id": artifact_id,
                "bundle_sha256": actual_digest,
                "human_actor": human_actor.strip(),
                "artifact_revision": artifact["revision"],
            },
        )
        artifact["bundle_sha256"] = actual_digest
        artifact["approval"] = approval_payload
        artifact["state"] = "approved"
        artifact["reason_code"] = "human_approved"
        artifact["revision"] = int(artifact.get("revision", 0)) + 1
        _write_artifact(workspace_root, artifact)
        return artifact


def record_policy_approval(
    workspace_root: Path | str,
    project_id: str,
    artifact_id: str,
    *,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Sign a bundle approval backed by an active human-granted sandbox_auto policy."""
    ok, reason, active_policy = verify_sandbox_auto_policy(workspace_root, project_id)
    if not ok or active_policy is None:
        raise PermissionError(f"Sandbox auto-approval blocked: {reason}")
    if isinstance(policy, dict) and policy.get("policy_id") != active_policy.get("policy_id"):
        raise PermissionError("Sandbox auto-approval policy mismatch")
    with _artifact_lock(workspace_root, project_id, artifact_id):
        artifact = load_compile_artifact(workspace_root, project_id, artifact_id)
        if not artifact.get("script_text"):
            raise ValueError("Cannot approve artifact without generated script_text")
        actual_digest = _current_bundle_digest(artifact)
        approval_payload = sign_broker_receipt(
            workspace_root,
            {
                "schema": _APPROVAL_SCHEMA_POLICY,
                "approval_mode": "workspace_sandbox_auto",
                "policy_id": active_policy["policy_id"],
                "project_id": project_id,
                "artifact_id": artifact_id,
                "bundle_sha256": actual_digest,
                "human_actor": str(active_policy["granted_by"]).strip(),
                "artifact_revision": artifact["revision"],
            },
        )
        artifact["bundle_sha256"] = actual_digest
        artifact["approval"] = approval_payload
        artifact["state"] = "approved"
        artifact["reason_code"] = "policy_auto_approved"
        artifact["revision"] = int(artifact.get("revision", 0)) + 1
        _write_artifact(workspace_root, artifact)
        return artifact


def verify_approval_active(workspace_root: Path | str, artifact: dict[str, Any]) -> tuple[bool, str]:
    """Fail-closed check confirming valid Broker-signed approval for exact current bundle."""
    approval = artifact.get("approval")
    if not isinstance(approval, dict):
        return False, "unapproved_bundle"
    if not verify_broker_receipt(workspace_root, approval):
        return False, "invalid_approval_signature"
    if not _is_valid_human_actor(str(approval.get("human_actor") or "")):
        return False, "invalid_approval_actor"
    actual_digest = _current_bundle_digest(artifact)
    if approval.get("bundle_sha256") != actual_digest or artifact.get("bundle_sha256") != actual_digest:
        return False, "stale_bundle_digest"
    if approval.get("project_id") != artifact.get("project_id") or approval.get("artifact_id") != artifact.get("artifact_id"):
        return False, "mismatched_approval_target"
    if approval.get("schema") == _APPROVAL_SCHEMA_POLICY:
        policy_ok, _policy_reason, _policy = verify_sandbox_auto_policy(
            workspace_root, str(artifact.get("project_id") or "")
        )
        if not policy_ok:
            return False, "policy_revoked"
    return True, "ok"


def mark_artifact_verified(
    workspace_root: Path | str, project_id: str, artifact_id: str, receipt_id: str
) -> dict[str, Any]:
    with _artifact_lock(workspace_root, project_id, artifact_id):
        artifact = load_compile_artifact(workspace_root, project_id, artifact_id)
        ok, reason = verify_approval_active(workspace_root, artifact)
        if not ok:
            artifact["state"] = "stale_or_failed"
            artifact["reason_code"] = reason
            _write_artifact(workspace_root, artifact)
            raise ValueError(f"Cannot mark verified: {reason}")
        artifact["state"] = "verified"
        artifact["reason_code"] = "verified_with_broker_receipt"
        artifact["verification_receipt_id"] = check_id(receipt_id)
        artifact["revision"] = int(artifact.get("revision", 0)) + 1
        _write_artifact(workspace_root, artifact)
        return artifact
