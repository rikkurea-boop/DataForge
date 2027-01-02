"""Single-paper Paper2Exec end-to-end execution and benefit measurement pipeline (DF-139).

Explicitly separated, fail-closed stages persisted atomically per workspace/project:
  extract -> awaiting_approval -> approved -> ran_isolated -> reproduction_recorded -> benefit_measured
  (with safe cancellation preserving full audit trail).

Reuses compiler, sandbox_bridge, studio_bridge, discovery, receipt_broker, and DF-126
verification_scope primitives. Never auto-executes external code, never allows agent
self-approval, never runs with network enabled, never claims unmeasured benefit, and
never triggers model swaps or weight merges.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..impact.verification_scope import (
    REQUIRED_VERSION_KEYS,
    build_verification_scope,
    validate_verification_scope,
)
from ..state.locks import LocalFileLock
from ..studio.models import atomic_write_text
from .autonomy import verify_sandbox_auto_policy
from .compiler import (
    _is_valid_human_actor,
    load_compile_artifact,
    record_human_approval,
    record_policy_approval,
    submit_compile_analysis,
    submit_compile_codegen,
    submit_compile_plan,
    verify_approval_active,
)
from .discovery import NegativeResultRecord, append_negative_result
from .receipt_broker import sign_broker_receipt, verify_broker_receipt
from .sandbox_bridge import SandboxedResearchRunner
from .schema import workspace_path
from .schema_v2 import canonical_bytes, check_id
from .store import RevisionConflictError
from .studio_bridge import VALID_HANDOFF_TARGETS, build_studio_handoff_spec

PIPELINE_SCHEMA_VERSION = "1.0"
PIPELINE_STATES = (
    "awaiting_approval",
    "approved",
    "approval_invalidated",
    "ran_isolated",
    "reproduction_recorded",
    "benefit_measured",
    "failed",
    "cancelled",
)
REPRODUCTION_CLASSIFICATIONS = (
    "reproduced",
    "partially_reproduced",
    "not_reproduced",
    "inconclusive",
)
BENEFIT_VERDICTS = (
    "improved",
    "no_improvement",
    "regressed",
    "INCONCLUSIVE",
    "UNVERIFIED",
)
_LINEAGE_KEYS = (
    "dataset_digest",
    "source_digest",
    "base_checkpoint_id",
    "base_run_id",
)
_REPRO_TO_DISCOVERY_STATUS = {
    "reproduced": "reproduced",
    "partially_reproduced": "partial",
    "not_reproduced": "failed",
    "inconclusive": "not_started",
}
_DEFAULT_BUDGET_LIMIT: dict[str, Any] = {
    "max_runtime_seconds": 60.0,
    "max_output_bytes": 131_072,
    "max_cost_usd": 0.0,
}


class PaperPipelineError(ValueError):
    """Fail-closed validation, stage, approval, budget, or isolation error."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def _safe_id(value: str, label: str = "id") -> str:
    try:
        cleaned = check_id(value)
    except ValueError as exc:
        raise PaperPipelineError("invalid_input", f"Invalid {label}: {value!r}") from exc
    if ".." in cleaned or cleaned.lower() == ".secrets":
        raise PaperPipelineError("invalid_input", f"Unsafe {label}: {value!r}")
    return cleaned


def _require_non_empty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or "\0" in value or not value.strip():
        raise PaperPipelineError("invalid_input", f"{label} must be a non-empty string")
    return value.strip()


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _valid_sha256_hex(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value)


def _validate_http_url(raw: str) -> str:
    cleaned = _require_non_empty_str(raw, "external_code_url")
    try:
        parts = urlsplit(cleaned)
    except ValueError as exc:
        raise PaperPipelineError("invalid_input", f"Invalid external_code_url: {raw!r}") from exc
    if (
        parts.scheme not in ("http", "https")
        or not (parts.hostname or "")
        or "." not in (parts.hostname or "")
        or parts.username is not None
        or parts.password is not None
        or any(ch.isspace() or ch == "\\" for ch in cleaned)
    ):
        raise PaperPipelineError("invalid_input", f"Invalid external_code_url: {raw!r}")
    return cleaned


def _validate_budget_limit(budget_limit: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(budget_limit, Mapping):
        raise PaperPipelineError("invalid_input", "budget_limit must be a mapping with finite caps")
    raw_runtime = budget_limit.get("max_runtime_seconds")
    raw_output = budget_limit.get("max_output_bytes")
    raw_cost = budget_limit.get("max_cost_usd")
    if not _is_finite_number(raw_runtime) or float(raw_runtime) <= 0.0:
        raise PaperPipelineError(
            "invalid_input", "budget_limit.max_runtime_seconds must be a finite number > 0"
        )
    if isinstance(raw_output, bool) or type(raw_output) is not int or raw_output <= 0:
        raise PaperPipelineError(
            "invalid_input", "budget_limit.max_output_bytes must be a positive integer"
        )
    if not _is_finite_number(raw_cost) or float(raw_cost) < 0.0:
        raise PaperPipelineError(
            "invalid_input", "budget_limit.max_cost_usd must be a finite number >= 0"
        )
    normalized: dict[str, Any] = {
        "max_runtime_seconds": float(raw_runtime),
        "max_output_bytes": int(raw_output),
        "max_cost_usd": float(raw_cost),
    }
    for key, val in sorted(budget_limit.items()):
        if key in normalized:
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise PaperPipelineError(
                "invalid_input", f"budget_limit.{key} must be a finite numeric cap"
            )
        if float(val) < 0.0:
            raise PaperPipelineError(
                "invalid_input", f"budget_limit.{key} must be non-negative"
            )
        normalized[str(key)] = float(val) if isinstance(val, float) else int(val)
    return normalized


def _normalize_claims(claims: list[Any]) -> list[dict[str, Any]]:
    if not isinstance(claims, list) or not claims:
        raise PaperPipelineError("invalid_input", "claims must be a non-empty list")
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(claims):
        if isinstance(item, str):
            text = _require_non_empty_str(item, f"claims[{idx}]")
            normalized.append({"id": f"claim-{idx + 1}", "statement": text})
        elif isinstance(item, Mapping):
            cid = _safe_id(str(item.get("id") or f"claim-{idx + 1}"), f"claims[{idx}].id")
            statement = _require_non_empty_str(item.get("statement") or item.get("text"), f"claims[{idx}].statement")
            entry = dict(item)
            entry["id"] = cid
            entry["statement"] = statement
            normalized.append(entry)
        else:
            raise PaperPipelineError("invalid_input", f"claims[{idx}] must be a string or mapping")
    return normalized


def _normalize_evidence_refs(evidence_refs: list[Any] | None, label: str = "evidence_refs") -> list[dict[str, Any]]:
    if evidence_refs is None:
        return []
    if not isinstance(evidence_refs, list):
        raise PaperPipelineError("invalid_input", f"{label} must be a list")
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(evidence_refs):
        if not isinstance(item, Mapping):
            raise PaperPipelineError("invalid_input", f"{label}[{idx}] must be a mapping")
        ev_id = _require_non_empty_str(item.get("id"), f"{label}[{idx}].id")
        kind = _require_non_empty_str(item.get("kind"), f"{label}[{idx}].kind")
        sha = str(item.get("sha256") or "")
        if not _valid_sha256_hex(sha):
            raise PaperPipelineError(
                "invalid_input",
                f"{label}[{idx}].sha256 must be a 64-character lowercase hex digest",
            )
        entry: dict[str, Any] = {"id": ev_id, "kind": kind, "sha256": sha}
        if item.get("path") is not None:
            entry["path"] = _require_non_empty_str(item["path"], f"{label}[{idx}].path")
        normalized.append(entry)
    return normalized


def _normalize_required_inputs(required_inputs: list[Any] | None) -> list[dict[str, Any]]:
    if required_inputs is None:
        return []
    if not isinstance(required_inputs, list):
        raise PaperPipelineError("invalid_input", "required_inputs must be a list")
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(required_inputs):
        if isinstance(item, str):
            normalized.append({"name": _require_non_empty_str(item, f"required_inputs[{idx}]")})
        elif isinstance(item, Mapping):
            normalized.append(dict(item))
        else:
            raise PaperPipelineError(
                "invalid_input", f"required_inputs[{idx}] must be a string or mapping"
            )
    return normalized


def _normalize_versions(
    raw_versions: Mapping[str, Any] | None,
    defaults: Mapping[str, Any],
) -> tuple[dict[str, str], list[str]]:
    extra_not_checked: list[str] = []
    merged: dict[str, str] = {}
    source = dict(defaults)
    if raw_versions is not None:
        if not isinstance(raw_versions, Mapping):
            raise PaperPipelineError("invalid_input", "versions must be a mapping")
        source.update({str(k): v for k, v in raw_versions.items() if v is not None})
    for key in REQUIRED_VERSION_KEYS:
        val = source.get(key)
        if key == "model_sha256":
            if not _valid_sha256_hex(val):
                model_label = str(source.get("model_id") or "unspecified-model")
                merged[key] = _sha256_text(f"unspecified-model:{model_label}")
                extra_not_checked.append("model_sha256_unspecified")
            else:
                merged[key] = val
        else:
            if isinstance(val, str) and val.strip():
                merged[key] = val.strip()
            else:
                merged[key] = f"unspecified-{key}"
                extra_not_checked.append(f"{key}_unspecified")
    for key, val in source.items():
        if key not in merged and isinstance(val, str) and val.strip():
            merged[key] = val.strip()
    return merged, extra_not_checked


def _normalize_source_lineage(
    raw: Mapping[str, Any] | None,
    *,
    label: str = "source_lineage",
) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise PaperPipelineError("invalid_input", f"{label} must be a mapping")
    normalized: dict[str, str] = {}
    for key, value in sorted(raw.items()):
        key_str = str(key)
        if key_str == "versions":
            continue
        if value is None:
            continue
        cleaned = _require_non_empty_str(value, f"{label}.{key_str}")
        if (
            key_str in ("dataset_digest", "source_digest")
            or key_str.endswith(("_sha256", "_digest"))
        ) and not _valid_sha256_hex(cleaned):
            raise PaperPipelineError(
                "invalid_input",
                f"{label}.{key_str} must be a 64-character lowercase hex digest",
            )
        normalized[key_str] = cleaned
    return normalized


def _merge_source_lineage(
    *sources: Mapping[str, str],
) -> dict[str, str]:
    merged: dict[str, str] = {}
    for src in sources:
        for key, value in src.items():
            if key in merged and merged[key] != value:
                raise PaperPipelineError(
                    "lineage_mismatch",
                    f"Conflicting source_lineage for {key!r}: {merged[key]!r} != {value!r}",
                )
            merged[key] = value
    return merged


def _validate_held_out_artifact(
    artifact: Mapping[str, Any],
    *,
    expected_eval_id: str,
    expected_eval_digest: str | None,
    caller_baseline: float | None,
    caller_candidate: float | None,
    caller_improved: int | None,
    caller_regressed: int | None,
    caller_unchanged: int,
) -> dict[str, Any]:
    if not isinstance(artifact, Mapping):
        raise PaperPipelineError("invalid_input", "held_out_artifact must be a mapping")

    art_eval_id = artifact.get("held_out_eval_id")
    if art_eval_id is not None and str(art_eval_id).strip() != expected_eval_id:
        raise PaperPipelineError(
            "digest_mismatch",
            f"held_out_artifact.held_out_eval_id {art_eval_id!r} != {expected_eval_id!r}",
        )

    art_eval_digest = artifact.get("eval_digest")
    resolved_eval_digest = expected_eval_digest
    if art_eval_digest is not None:
        if not isinstance(art_eval_digest, str) or not _valid_sha256_hex(art_eval_digest.strip()):
            raise PaperPipelineError(
                "digest_mismatch",
                "held_out_artifact.eval_digest must be a 64-character lowercase hex digest",
            )
        clean_art_digest = art_eval_digest.strip()
        if resolved_eval_digest is not None and clean_art_digest != resolved_eval_digest:
            raise PaperPipelineError(
                "digest_mismatch",
                f"held_out_artifact.eval_digest {clean_art_digest!r} != {resolved_eval_digest!r}",
            )
        resolved_eval_digest = clean_art_digest

    digest_keys = ("content_sha256", "artifact_sha256")
    canonical_body = {k: v for k, v in artifact.items() if k not in digest_keys}
    computed_artifact_digest = _sha256_obj(canonical_body)
    for dkey in digest_keys:
        if artifact.get(dkey) is not None:
            claimed = str(artifact[dkey]).strip()
            if not _valid_sha256_hex(claimed) or claimed != computed_artifact_digest:
                raise PaperPipelineError(
                    "digest_mismatch",
                    f"held_out_artifact.{dkey} mismatch against canonical payload",
                )

    def _resolve_score(field: str, caller_val: float | None) -> float | None:
        art_val = artifact.get(field)
        if art_val is not None:
            if not _is_finite_number(art_val):
                raise PaperPipelineError(
                    "invalid_input", f"held_out_artifact.{field} must be a finite number"
                )
            if caller_val is not None:
                if not _is_finite_number(caller_val):
                    raise PaperPipelineError(
                        "invalid_input", f"{field} must be a finite number"
                    )
                if abs(float(art_val) - float(caller_val)) > 1e-12:
                    raise PaperPipelineError(
                        "digest_mismatch",
                        f"{field} ({caller_val}) does not match held_out_artifact.{field} ({art_val})",
                    )
            return float(art_val)
        return float(caller_val) if caller_val is not None and _is_finite_number(caller_val) else None

    def _resolve_count(field: str, caller_val: int | None, *, default_zero: bool = False) -> int | None:
        art_val = artifact.get(field)
        if art_val is not None:
            if isinstance(art_val, bool) or type(art_val) is not int or art_val < 0:
                raise PaperPipelineError(
                    "invalid_input", f"held_out_artifact.{field} must be a non-negative integer"
                )
            if caller_val is not None and (not default_zero or caller_val != 0) and int(caller_val) != art_val:
                raise PaperPipelineError(
                    "digest_mismatch",
                    f"{field} ({caller_val}) does not match held_out_artifact.{field} ({art_val})",
                )
            return art_val
        return caller_val

    raw_lineage = artifact.get("source_lineage")
    top_lineage = {k: artifact[k] for k in _LINEAGE_KEYS if artifact.get(k) is not None}
    art_lineage = _merge_source_lineage(
        _normalize_source_lineage(top_lineage, label="held_out_artifact"),
        _normalize_source_lineage(
            raw_lineage if isinstance(raw_lineage, Mapping) else None,
            label="held_out_artifact.source_lineage",
        ),
    )

    art_cost = artifact.get("cost_summary")
    if art_cost is not None and not isinstance(art_cost, Mapping):
        raise PaperPipelineError(
            "invalid_input", "held_out_artifact.cost_summary must be a mapping"
        )

    return {
        "eval_digest": resolved_eval_digest,
        "artifact_digest": computed_artifact_digest,
        "baseline_score": _resolve_score("baseline_score", caller_baseline),
        "candidate_score": _resolve_score("candidate_score", caller_candidate),
        "improved_count": _resolve_count("improved_count", caller_improved),
        "regressed_count": _resolve_count("regressed_count", caller_regressed),
        "unchanged_count": _resolve_count("unchanged_count", caller_unchanged, default_zero=True) or 0,
        "cost_summary": dict(art_cost or {}),
        "source_lineage": art_lineage,
    }


def _cross_check_prior_run_lineage(
    *,
    current_lineage: Mapping[str, str],
    current_versions: Mapping[str, str],
    current_eval_id: str,
    current_eval_digest: str | None,
    prior_pipeline_id: str | None,
    prior_pipeline: Mapping[str, Any] | None,
    prior_run_lineage: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if prior_pipeline is None and prior_run_lineage is None:
        return {
            "checked": False,
            "status": "not_provided",
            "prior_pipeline_id": prior_pipeline_id,
            "prior_run_id": None,
            "current_lineage": dict(current_lineage),
            "prior_lineage": {},
            "mismatches": [],
        }

    prior_benefit = (
        prior_pipeline.get("benefit")
        if isinstance(prior_pipeline, Mapping) and isinstance(prior_pipeline.get("benefit"), Mapping)
        else {}
    )
    prior_lineage_raw: dict[str, Any] = {}
    if isinstance(prior_pipeline, Mapping) and isinstance(prior_pipeline.get("source_lineage"), Mapping):
        prior_lineage_raw.update(prior_pipeline["source_lineage"])
    if isinstance(prior_benefit.get("source_lineage"), Mapping):
        prior_lineage_raw.update(prior_benefit["source_lineage"])
    prior_versions_raw: dict[str, Any] = {}
    if isinstance(prior_pipeline, Mapping) and isinstance(prior_pipeline.get("versions"), Mapping):
        prior_versions_raw.update(prior_pipeline["versions"])
    prior_eval_id = (
        str(prior_benefit["held_out_eval_id"]).strip()
        if prior_benefit.get("held_out_eval_id")
        else None
    )
    prior_eval_digest = (
        str(prior_benefit["eval_digest"]).strip()
        if prior_benefit.get("eval_digest")
        else None
    )
    prior_run_id: str | None = None

    if prior_run_lineage is not None:
        if not isinstance(prior_run_lineage, Mapping):
            raise PaperPipelineError("invalid_input", "prior_run_lineage must be a mapping")
        if prior_run_lineage.get("run_id") is not None:
            prior_run_id = _require_non_empty_str(prior_run_lineage["run_id"], "prior_run_lineage.run_id")
        if prior_run_lineage.get("held_out_eval_id") is not None:
            prior_eval_id = _require_non_empty_str(
                prior_run_lineage["held_out_eval_id"], "prior_run_lineage.held_out_eval_id"
            )
        if prior_run_lineage.get("eval_digest") is not None:
            ed = _require_non_empty_str(prior_run_lineage["eval_digest"], "prior_run_lineage.eval_digest")
            if not _valid_sha256_hex(ed):
                raise PaperPipelineError(
                    "invalid_input",
                    "prior_run_lineage.eval_digest must be a 64-character lowercase hex digest",
                )
            prior_eval_digest = ed
        if isinstance(prior_run_lineage.get("versions"), Mapping):
            prior_versions_raw.update(prior_run_lineage["versions"])
        for k, v in prior_run_lineage.items():
            if k in ("run_id", "held_out_eval_id", "eval_digest", "versions"):
                continue
            prior_lineage_raw[k] = v

    prior_lineage = _normalize_source_lineage(prior_lineage_raw, label="prior_run_lineage")
    mismatches: list[str] = []

    for key in sorted(set(prior_lineage.keys()) | set(_LINEAGE_KEYS)):
        if key in prior_lineage:
            if key not in current_lineage:
                mismatches.append(f"{key}:missing_in_current")
            elif current_lineage[key] != prior_lineage[key]:
                mismatches.append(f"{key}:diverged")

    for vkey in ("model_sha256", "dataset_version", "evaluator_version"):
        pval = prior_versions_raw.get(vkey)
        if not isinstance(pval, str) or not pval.strip() or pval.startswith("unspecified-"):
            continue
        if current_versions.get(vkey) != pval.strip():
            mismatches.append(f"versions.{vkey}:diverged")

    if prior_eval_id is not None and prior_eval_id != current_eval_id:
        mismatches.append("held_out_eval_id:diverged")

    if prior_eval_digest is not None:
        if current_eval_digest is None:
            mismatches.append("eval_digest:missing_in_current")
        elif current_eval_digest != prior_eval_digest:
            mismatches.append("eval_digest:diverged")

    return {
        "checked": True,
        "status": "diverged" if mismatches else "matched",
        "prior_pipeline_id": prior_pipeline_id,
        "prior_run_id": prior_run_id,
        "current_lineage": dict(current_lineage),
        "prior_lineage": dict(prior_lineage),
        "mismatches": mismatches,
    }


def _check_workspace_root(workspace_root: Path | str | None) -> Path:
    if workspace_root is None:
        raise PaperPipelineError("project_required", "workspace_root is required")
    raw = str(workspace_root)
    if not raw.strip() or "\0" in raw:
        raise PaperPipelineError("project_required", "workspace_root must be a non-empty path")
    candidate = Path(raw)
    if candidate.is_symlink():
        raise PaperPipelineError("project_required", "Unsafe symlink workspace_root")
    return candidate.resolve()


def _check_no_symlinks(root: Path, relative: Path) -> Path:
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise PaperPipelineError("invalid_input", f"Unsafe symlink in pipeline path: {part}")
    return workspace_path(relative, root)


def _pipeline_dir(workspace_root: Path | str, project_id: str) -> Path:
    pid = _safe_id(project_id, "project_id")
    root = _check_workspace_root(workspace_root)
    rel = Path("research_map") / "paper_pipelines" / pid
    return _check_no_symlinks(root, rel)


def _pipeline_path(workspace_root: Path | str, project_id: str, pipeline_id: str) -> Path:
    pid = _safe_id(project_id, "project_id")
    plid = _safe_id(pipeline_id, "pipeline_id")
    root = _check_workspace_root(workspace_root)
    rel = Path("research_map") / "paper_pipelines" / pid / f"{plid}.json"
    return _check_no_symlinks(root, rel)


@contextmanager
def _pipeline_lock(workspace_root: Path | str, project_id: str, pipeline_id: str):
    pid = _safe_id(project_id, "project_id")
    plid = _safe_id(pipeline_id, "pipeline_id")
    root = _check_workspace_root(workspace_root)
    directory = _pipeline_dir(root, pid)
    directory.mkdir(parents=True, exist_ok=True)
    lock_rel = Path("research_map") / "paper_pipelines" / pid / f"{plid}.lock"
    lock_path = _check_no_symlinks(root, lock_rel)
    with LocalFileLock(lock_path, timeout=10):
        yield


def _write_pipeline(workspace_root: Path | str, pipeline: dict[str, Any]) -> Path:
    path = _pipeline_path(workspace_root, pipeline["project_id"], pipeline["pipeline_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path,
        json.dumps(pipeline, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True),
    )
    return path


def _load_pipeline_unlocked(
    workspace_root: Path | str, project_id: str, pipeline_id: str
) -> dict[str, Any]:
    pid = _safe_id(project_id, "project_id")
    plid = _safe_id(pipeline_id, "pipeline_id")
    path = _pipeline_path(workspace_root, pid, plid)
    if not path.is_file():
        raise FileNotFoundError(f"Unknown paper pipeline: {plid}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise PaperPipelineError("invalid_input", "Corrupted paper pipeline JSON")
    if data.get("project_id") != pid:
        raise PaperPipelineError(
            "project_mismatch",
            f"Pipeline project_id {data.get('project_id')!r} does not match caller {pid!r}",
        )
    if data.get("pipeline_id") != plid:
        raise PaperPipelineError("invalid_input", "Corrupted paper pipeline_id metadata")
    return data


def _check_revision(pipeline: dict[str, Any], expected_revision: int | None) -> None:
    if expected_revision is not None and int(pipeline.get("revision", 0)) != expected_revision:
        raise RevisionConflictError(
            f"Expected revision {expected_revision}, found {pipeline.get('revision')}"
        )


def _find_idempotent_entry(
    pipeline: dict[str, Any], stage: str, idempotency_key: str | None
) -> dict[str, Any] | None:
    if not idempotency_key:
        return None
    log = pipeline.get("idempotency_log") or {}
    entry = log.get(idempotency_key)
    if isinstance(entry, dict):
        if entry.get("stage") != stage:
            raise PaperPipelineError(
                "invalid_input",
                f"idempotency_key {idempotency_key!r} already used for stage {entry.get('stage')!r}",
            )
        return entry
    return None


def _record_idempotency(
    pipeline: dict[str, Any], stage: str, idempotency_key: str | None
) -> None:
    if not idempotency_key:
        return
    clean_key = _require_non_empty_str(idempotency_key, "idempotency_key")
    log = pipeline.setdefault("idempotency_log", {})
    log[clean_key] = {
        "stage": stage,
        "recorded_at": _now_iso(),
        "revision": pipeline["revision"],
        "state": pipeline["state"],
    }


def _append_history(
    pipeline: dict[str, Any],
    stage: str,
    status: str,
    detail: dict[str, Any] | None = None,
) -> None:
    history = pipeline.setdefault("history", [])
    history.append(
        {
            "stage": stage,
            "status": status,
            "at": _now_iso(),
            "revision": pipeline["revision"],
            "detail": detail or {},
        }
    )


def compute_pipeline_bundle_digest(
    *,
    project_id: str,
    pipeline_id: str,
    compile_artifact_id: str,
    compile_bundle_sha256: str,
    method: Mapping[str, Any],
    budget_limit: Mapping[str, Any],
) -> str:
    """Compute canonical SHA-256 over extracted method, compiled bundle, and budget."""
    payload = {
        "schema": "dataforge.paper2exec.pipeline_bundle.v1",
        "project_id": project_id,
        "pipeline_id": pipeline_id,
        "compile_artifact_id": compile_artifact_id,
        "compile_bundle_sha256": compile_bundle_sha256,
        "method": dict(method),
        "budget_limit": dict(budget_limit),
    }
    return _sha256_obj(payload)


def _verify_pipeline_and_compile_approval(
    workspace_root: Path | str,
    pipeline: dict[str, Any],
    project_id: str,
) -> tuple[bool, str, dict[str, Any] | None]:
    approval = pipeline.get("approval")
    if not isinstance(approval, dict):
        return False, "unapproved_pipeline", None
    if approval.get("actor_kind") != "human" or not _is_valid_human_actor(
        str(approval.get("actor_id") or "")
    ):
        return False, "invalid_approval_actor", None
    if approval.get("project_id") != project_id or approval.get("pipeline_id") != pipeline.get("pipeline_id"):
        return False, "mismatched_approval_target", None
    if not verify_broker_receipt(workspace_root, approval):
        return False, "invalid_approval_signature", None

    compile_artifact_id = str(pipeline.get("compile_artifact_id") or "")
    try:
        artifact = load_compile_artifact(workspace_root, project_id, compile_artifact_id)
    except (FileNotFoundError, ValueError):
        return False, "compile_artifact_missing_or_mismatched", None

    ok, reason = verify_approval_active(workspace_root, artifact)
    if not ok:
        return False, reason, artifact

    if artifact.get("bundle_sha256") != pipeline.get("compile_bundle_sha256"):
        return False, "stale_compile_bundle_digest", artifact

    try:
        current_digest = compute_pipeline_bundle_digest(
            project_id=project_id,
            pipeline_id=pipeline["pipeline_id"],
            compile_artifact_id=compile_artifact_id,
            compile_bundle_sha256=artifact["bundle_sha256"],
            method=pipeline["method"],
            budget_limit=pipeline["budget_limit"],
        )
    except (KeyError, TypeError, ValueError):
        return False, "digest_mismatch", artifact

    if (
        approval.get("bundle_digest") != current_digest
        or pipeline.get("bundle_digest") != current_digest
    ):
        return False, "digest_mismatch", artifact

    return True, "ok", artifact


def _check_budget_within_limit(
    budget_limit: Mapping[str, Any],
    *,
    runtime_seconds: float | None = None,
    output_bytes: int | None = None,
    cost_usd: float | None = None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    if runtime_seconds is not None:
        if not _is_finite_number(runtime_seconds) or float(runtime_seconds) < 0.0:
            raise PaperPipelineError("invalid_input", "runtime_seconds must be a finite number >= 0")
        if float(runtime_seconds) > float(budget_limit["max_runtime_seconds"]):
            raise PaperPipelineError(
                "budget_exceeded",
                f"runtime_seconds {runtime_seconds} exceeds approved limit {budget_limit['max_runtime_seconds']}",
            )
    if output_bytes is not None:
        if isinstance(output_bytes, bool) or type(output_bytes) is not int or output_bytes < 0:
            raise PaperPipelineError("invalid_input", "output_bytes must be a non-negative integer")
        if output_bytes > int(budget_limit["max_output_bytes"]):
            raise PaperPipelineError(
                "budget_exceeded",
                f"output_bytes {output_bytes} exceeds approved limit {budget_limit['max_output_bytes']}",
            )
    if cost_usd is not None:
        if not _is_finite_number(cost_usd) or float(cost_usd) < 0.0:
            raise PaperPipelineError("invalid_input", "cost_usd must be a finite number >= 0")
        if float(cost_usd) > float(budget_limit["max_cost_usd"]):
            raise PaperPipelineError(
                "budget_exceeded",
                f"cost_usd {cost_usd} exceeds approved limit {budget_limit['max_cost_usd']}",
            )
    if extra is not None:
        for key, raw_val in extra.items():
            if key in ("runtime_seconds", "output_bytes", "cost_usd"):
                continue
            cap = budget_limit.get(key)
            if cap is None:
                continue
            if not _is_finite_number(raw_val) or float(raw_val) < 0.0:
                raise PaperPipelineError("invalid_input", f"{key} must be a finite number >= 0")
            if float(raw_val) > float(cap):
                raise PaperPipelineError(
                    "budget_exceeded",
                    f"{key} {raw_val} exceeds approved limit {cap}",
                )


def extract_method_stage(
    workspace_root: Path | str,
    project_id: str,
    pipeline_id: str,
    *,
    paper_id: str,
    paper_title: str,
    claims: list[Any],
    target_metric: str,
    script_text: str,
    test_text: str = "",
    evidence_refs: list[dict[str, Any]] | None = None,
    required_inputs: list[Any] | None = None,
    symbol_bindings: list[dict[str, Any]] | None = None,
    contract_payload: dict[str, Any] | None = None,
    verification_plan_payload: dict[str, Any] | None = None,
    external_code_url: str | None = None,
    has_external_code: bool = False,
    auto_execute_external_code: bool = False,
    budget_limit: Mapping[str, Any] | None = None,
    compile_artifact_id: str | None = None,
    paper_baseline_metric: float | None = None,
    versions: Mapping[str, Any] | None = None,
    source_lineage: Mapping[str, Any] | None = None,
    prior_pipeline_id: str | None = None,
    idempotency_key: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Stage 1: record structured method extraction and compile bundle without executing code."""
    if auto_execute_external_code:
        raise PaperPipelineError(
            "external_code_blocked",
            "Automatic external code execution is forbidden during extraction",
        )
    pid = _safe_id(project_id, "project_id")
    plid = _safe_id(pipeline_id, "pipeline_id")
    clean_paper_id = _safe_id(paper_id, "paper_id")
    clean_title = _require_non_empty_str(paper_title, "paper_title")
    clean_metric = _require_non_empty_str(target_metric, "target_metric")
    if not isinstance(script_text, str) or not script_text.strip():
        raise PaperPipelineError("invalid_input", "script_text must be a non-empty Python source string")
    if not isinstance(test_text, str):
        raise PaperPipelineError("invalid_input", "test_text must be a string")
    clean_claims = _normalize_claims(claims)
    clean_evidence = _normalize_evidence_refs(evidence_refs)
    clean_inputs = _normalize_required_inputs(required_inputs)
    clean_url = _validate_http_url(external_code_url) if external_code_url else None
    external_flag = bool(has_external_code or clean_url)
    clean_budget = _validate_budget_limit(
        _DEFAULT_BUDGET_LIMIT if budget_limit is None else budget_limit
    )
    if paper_baseline_metric is not None and not _is_finite_number(paper_baseline_metric):
        raise PaperPipelineError("invalid_input", "paper_baseline_metric must be a finite number")
    artifact_id = _safe_id(compile_artifact_id or f"p2e-{plid}", "compile_artifact_id")
    clean_versions, _ = _normalize_versions(
        versions,
        {
            "app_version": "dataforge",
            "model_id": f"paper:{clean_paper_id}",
            "dataset_version": "paper-extracted",
            "evaluator_version": "paper-pipeline-v1",
        },
    )
    clean_lineage = _normalize_source_lineage(source_lineage)
    clean_prior_id = (
        _safe_id(prior_pipeline_id, "prior_pipeline_id")
        if prior_pipeline_id is not None
        else None
    )

    with _pipeline_lock(workspace_root, pid, plid):
        path = _pipeline_path(workspace_root, pid, plid)
        if path.is_file():
            existing = _load_pipeline_unlocked(workspace_root, pid, plid)
            if _find_idempotent_entry(existing, "extract", idempotency_key) is not None:
                return existing
            raise PaperPipelineError(
                "stage_violation",
                f"Pipeline {plid} already exists in state {existing.get('state')!r}",
            )
        if expected_revision is not None and expected_revision != 0:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found 0 (pipeline does not exist)"
            )

        method = {
            "paper_id": clean_paper_id,
            "paper_title": clean_title,
            "claims": clean_claims,
            "evidence_refs": clean_evidence,
            "target_metric": clean_metric,
            "paper_baseline_metric": (
                float(paper_baseline_metric) if paper_baseline_metric is not None else None
            ),
            "required_inputs": clean_inputs,
            "has_external_code": external_flag,
            "external_code_url": clean_url,
            "external_code_fetched": False,
            "executed_during_extract": False,
        }
        claim_ids = [item["id"] for item in clean_claims]
        merged_contract = {
            **dict(contract_payload or {}),
            "pipeline_id": plid,
            "paper_id": clean_paper_id,
            "target_metric": clean_metric,
            "has_external_code": external_flag,
            "external_code_url": clean_url,
            "budget_limit": clean_budget,
        }
        merged_plan = {
            "profile": "algo.deterministic",
            "required_checks": ["golden"],
            **dict(verification_plan_payload or {}),
            "pipeline_id": plid,
            "allow_network": False,
            "auto_execute_external_code": False,
        }

        submit_compile_plan(
            workspace_root,
            pid,
            {
                "artifact_id": artifact_id,
                "claim_ids": claim_ids,
                "plan": {
                    "paper_id": clean_paper_id,
                    "paper_title": clean_title,
                    "target_metric": clean_metric,
                },
                "contract_payload": merged_contract,
                "verification_plan_payload": merged_plan,
                "symbol_bindings": list(symbol_bindings or []),
            },
        )
        submit_compile_analysis(
            workspace_root,
            pid,
            artifact_id,
            {
                "analysis": {
                    "claims": clean_claims,
                    "evidence_refs": clean_evidence,
                    "required_inputs": clean_inputs,
                },
                "contract_payload": merged_contract,
                "verification_plan_payload": merged_plan,
            },
        )
        artifact = submit_compile_codegen(
            workspace_root,
            pid,
            artifact_id,
            {
                "script_text": script_text,
                "test_text": test_text,
                "symbol_bindings": list(symbol_bindings or []),
                "contract_payload": merged_contract,
                "verification_plan_payload": merged_plan,
            },
        )
        compile_bundle_sha = artifact["bundle_sha256"]
        bundle_digest = compute_pipeline_bundle_digest(
            project_id=pid,
            pipeline_id=plid,
            compile_artifact_id=artifact_id,
            compile_bundle_sha256=compile_bundle_sha,
            method=method,
            budget_limit=clean_budget,
        )

        pipeline: dict[str, Any] = {
            "schema_version": PIPELINE_SCHEMA_VERSION,
            "project_id": pid,
            "pipeline_id": plid,
            "state": "awaiting_approval",
            "reason_code": "awaiting_human_approval",
            "revision": 1,
            "created_at": _now_iso(),
            "updated_at": _now_iso(),
            "compile_artifact_id": artifact_id,
            "compile_bundle_sha256": compile_bundle_sha,
            "bundle_digest": bundle_digest,
            "method": method,
            "budget_limit": clean_budget,
            "versions": clean_versions,
            "source_lineage": clean_lineage,
            "prior_pipeline_id": clean_prior_id,
            "approval": None,
            "isolated_run": None,
            "reproduction": None,
            "benefit": None,
            "cancelled": False,
            "cancel_reason": None,
            "executed_external_code": False,
            "network_allowed": False,
            "model_swap_triggered": False,
            "weights_merged": False,
            "history": [],
            "idempotency_log": {},
        }
        _append_history(
            pipeline,
            "extract",
            "awaiting_approval",
            {
                "paper_id": clean_paper_id,
                "compile_artifact_id": artifact_id,
                "bundle_digest": bundle_digest,
                "has_external_code": external_flag,
                "executed_external_code": False,
            },
        )
        _record_idempotency(pipeline, "extract", idempotency_key)
        _write_pipeline(workspace_root, pipeline)
        return pipeline


def approve_paper_pipeline(
    workspace_root: Path | str,
    project_id: str,
    pipeline_id: str,
    *,
    expected_bundle_digest: str,
    actor_id: str,
    actor_kind: str,
    budget_limit: Mapping[str, Any],
    approve_external_code: bool = False,
    via_mcp: bool = False,
    note: str = "",
    idempotency_key: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Stage 2: require explicit human actor, exact bundle digest, and finite budget caps."""
    if via_mcp:
        raise PermissionError("Paper pipeline approval cannot be granted via MCP")
    if actor_kind != "human":
        raise PermissionError(
            f"Human approval required; actor_kind={actor_kind!r} is rejected fail-closed"
        )
    if not _is_valid_human_actor(actor_id):
        raise PermissionError(
            f"A non-agent human actor_id is required; got {actor_id!r}"
        )
    clean_budget = _validate_budget_limit(budget_limit)
    pid = _safe_id(project_id, "project_id")
    plid = _safe_id(pipeline_id, "pipeline_id")

    with _pipeline_lock(workspace_root, pid, plid):
        pipeline = _load_pipeline_unlocked(workspace_root, pid, plid)
        if _find_idempotent_entry(pipeline, "approve", idempotency_key) is not None:
            return pipeline
        _check_revision(pipeline, expected_revision)
        if pipeline.get("cancelled"):
            raise PaperPipelineError("cancelled", f"Pipeline {plid} is cancelled")
        if pipeline.get("state") != "awaiting_approval":
            raise PaperPipelineError(
                "stage_violation",
                f"Cannot approve pipeline in state {pipeline.get('state')!r}",
            )
        if clean_budget != pipeline["budget_limit"]:
            raise PaperPipelineError(
                "digest_mismatch",
                "Approved budget_limit does not match extracted bundle budget_limit",
            )

        artifact_id = pipeline["compile_artifact_id"]
        artifact = load_compile_artifact(workspace_root, pid, artifact_id)
        actual_bundle_digest = compute_pipeline_bundle_digest(
            project_id=pid,
            pipeline_id=plid,
            compile_artifact_id=artifact_id,
            compile_bundle_sha256=artifact["bundle_sha256"],
            method=pipeline["method"],
            budget_limit=pipeline["budget_limit"],
        )
        if (
            expected_bundle_digest != actual_bundle_digest
            or actual_bundle_digest != pipeline.get("bundle_digest")
            or artifact["bundle_sha256"] != pipeline.get("compile_bundle_sha256")
        ):
            pipeline["state"] = "approval_invalidated"
            pipeline["reason_code"] = "digest_mismatch"
            pipeline["revision"] = int(pipeline["revision"]) + 1
            pipeline["updated_at"] = _now_iso()
            _append_history(pipeline, "approve", "digest_mismatch", {})
            _write_pipeline(workspace_root, pipeline)
            raise PaperPipelineError(
                "digest_mismatch",
                "expected_bundle_digest does not match current extracted method, code, and budget",
            )

        record_human_approval(
            workspace_root,
            pid,
            artifact_id,
            artifact["bundle_sha256"],
            actor_id.strip(),
            via_mcp=via_mcp,
        )
        signed_approval = sign_broker_receipt(
            workspace_root,
            {
                "schema": "dataforge.paper2exec.pipeline_approval.v1",
                "project_id": pid,
                "pipeline_id": plid,
                "compile_artifact_id": artifact_id,
                "compile_bundle_sha256": artifact["bundle_sha256"],
                "bundle_digest": actual_bundle_digest,
                "actor_id": actor_id.strip(),
                "actor_kind": "human",
                "budget_limit": clean_budget,
                "approve_external_code": bool(approve_external_code),
                "note": str(note or "").strip(),
                "approved_at": _now_iso(),
            },
        )
        pipeline["approval"] = signed_approval
        pipeline["state"] = "approved"
        pipeline["reason_code"] = "human_approved"
        pipeline["revision"] = int(pipeline["revision"]) + 1
        pipeline["updated_at"] = _now_iso()
        _append_history(
            pipeline,
            "approve",
            "approved",
            {
                "actor_id": actor_id.strip(),
                "actor_kind": "human",
                "bundle_digest": actual_bundle_digest,
                "approve_external_code": bool(approve_external_code),
            },
        )
        _record_idempotency(pipeline, "approve", idempotency_key)
        _write_pipeline(workspace_root, pipeline)
        return pipeline


def run_isolated_stage(
    workspace_root: Path | str,
    project_id: str,
    pipeline_id: str,
    *,
    allow_network: bool = False,
    auto_execute_external_code: bool = False,
    requested_budget: Mapping[str, Any] | None = None,
    runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    timeout_s: float | None = None,
    max_output_bytes: int | None = None,
    determinism_class: str = "exact_deterministic",
    idempotency_key: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Stage 3: execute strictly offline inside an isolated sandbox after verifying approval."""
    if allow_network is not False:
        raise PaperPipelineError(
            "network_forbidden", "Isolated execution must run with allow_network=False"
        )
    if auto_execute_external_code is not False:
        raise PaperPipelineError(
            "external_code_blocked",
            "auto_execute_external_code must remain False; explicit human approval is required",
        )
    pid = _safe_id(project_id, "project_id")
    plid = _safe_id(pipeline_id, "pipeline_id")

    with _pipeline_lock(workspace_root, pid, plid):
        pipeline = _load_pipeline_unlocked(workspace_root, pid, plid)
        if _find_idempotent_entry(pipeline, "run_isolated", idempotency_key) is not None:
            return pipeline
        _check_revision(pipeline, expected_revision)
        if pipeline.get("cancelled"):
            raise PaperPipelineError("cancelled", f"Pipeline {plid} is cancelled")
        if pipeline.get("state") == "approval_invalidated":
            raise PaperPipelineError(
                "approval_invalidated",
                f"Execution blocked: approval invalidated ({pipeline.get('reason_code')})",
            )
        if pipeline.get("state") == "awaiting_approval":
            can_auto = (
                runner is None
                and not bool(pipeline["method"].get("has_external_code"))
                and float(pipeline["budget_limit"].get("max_cost_usd", 0)) == 0.0
            )
            if can_auto:
                budget_limit = pipeline["budget_limit"]
                eff_timeout_chk = (
                    float(budget_limit["max_runtime_seconds"]) if timeout_s is None else float(timeout_s)
                )
                eff_max_output_chk = (
                    int(budget_limit["max_output_bytes"]) if max_output_bytes is None else int(max_output_bytes)
                )
                policy_ok, _policy_reason, active_policy = verify_sandbox_auto_policy(
                    workspace_root,
                    pid,
                    timeout_s=eff_timeout_chk,
                    max_output_bytes=eff_max_output_chk,
                )
                if policy_ok and active_policy is not None:
                    artifact_id = pipeline["compile_artifact_id"]
                    artifact = load_compile_artifact(workspace_root, pid, artifact_id)
                    actual_bundle_digest = compute_pipeline_bundle_digest(
                        project_id=pid,
                        pipeline_id=plid,
                        compile_artifact_id=artifact_id,
                        compile_bundle_sha256=artifact["bundle_sha256"],
                        method=pipeline["method"],
                        budget_limit=budget_limit,
                    )
                    if (
                        actual_bundle_digest != pipeline.get("bundle_digest")
                        or artifact["bundle_sha256"] != pipeline.get("compile_bundle_sha256")
                    ):
                        pipeline["state"] = "approval_invalidated"
                        pipeline["reason_code"] = "digest_mismatch"
                        pipeline["revision"] = int(pipeline["revision"]) + 1
                        pipeline["updated_at"] = _now_iso()
                        _append_history(pipeline, "run_isolated", "digest_mismatch", {})
                        _write_pipeline(workspace_root, pipeline)
                        raise PaperPipelineError(
                            "digest_mismatch",
                            "Pipeline bundle digest does not match current extracted method, code, and budget",
                        )
                    record_policy_approval(
                        workspace_root, pid, artifact_id, policy=active_policy
                    )
                    pipeline["approval"] = sign_broker_receipt(
                        workspace_root,
                        {
                            "schema": "dataforge.paper2exec.pipeline_approval.v1",
                            "approval_mode": "workspace_sandbox_auto",
                            "policy_id": active_policy["policy_id"],
                            "project_id": pid,
                            "pipeline_id": plid,
                            "compile_artifact_id": artifact_id,
                            "compile_bundle_sha256": artifact["bundle_sha256"],
                            "bundle_digest": actual_bundle_digest,
                            "actor_id": str(active_policy["granted_by"]).strip(),
                            "actor_kind": "human",
                            "budget_limit": dict(budget_limit),
                            "approve_external_code": False,
                            "note": "Auto-approved under active workspace sandbox_auto policy",
                            "approved_at": _now_iso(),
                        },
                    )
                    pipeline["state"] = "approved"
                    pipeline["reason_code"] = "policy_auto_approved"
                    pipeline["revision"] = int(pipeline["revision"]) + 1
                    pipeline["updated_at"] = _now_iso()
                    _append_history(
                        pipeline,
                        "approve",
                        "policy_auto_approved",
                        {
                            "actor_id": str(active_policy["granted_by"]).strip(),
                            "actor_kind": "human",
                            "approval_mode": "workspace_sandbox_auto",
                            "policy_id": active_policy["policy_id"],
                            "bundle_digest": actual_bundle_digest,
                            "approve_external_code": False,
                        },
                    )
                    _write_pipeline(workspace_root, pipeline)
        if pipeline.get("state") != "approved":
            raise PaperPipelineError(
                "stage_violation",
                f"Cannot run isolated stage from state {pipeline.get('state')!r}; human approval is required",
            )

        approved_ok, reason, artifact = _verify_pipeline_and_compile_approval(
            workspace_root, pipeline, pid
        )
        if not approved_ok or artifact is None:
            pipeline["state"] = "approval_invalidated"
            pipeline["reason_code"] = reason
            pipeline["revision"] = int(pipeline["revision"]) + 1
            pipeline["updated_at"] = _now_iso()
            _append_history(pipeline, "run_isolated", "approval_invalidated", {"reason": reason})
            _write_pipeline(workspace_root, pipeline)
            raise PaperPipelineError(
                "approval_invalidated",
                f"Execution blocked: {reason}",
            )

        approval = pipeline["approval"]
        has_external = bool(pipeline["method"].get("has_external_code"))
        external_approved = bool(approval.get("approve_external_code"))
        if has_external and not external_approved:
            raise PaperPipelineError(
                "external_code_blocked",
                "Pipeline references external code without explicit human sandbox approval",
            )

        budget_limit = pipeline["budget_limit"]
        eff_timeout = (
            float(budget_limit["max_runtime_seconds"]) if timeout_s is None else float(timeout_s)
        )
        eff_max_output = (
            int(budget_limit["max_output_bytes"]) if max_output_bytes is None else int(max_output_bytes)
        )
        _check_budget_within_limit(
            budget_limit,
            runtime_seconds=eff_timeout,
            output_bytes=eff_max_output,
        )
        if requested_budget is not None:
            if not isinstance(requested_budget, Mapping):
                raise PaperPipelineError("invalid_input", "requested_budget must be a mapping")
            _check_budget_within_limit(
                budget_limit,
                runtime_seconds=requested_budget.get("runtime_seconds"),
                output_bytes=requested_budget.get("output_bytes"),
                cost_usd=requested_budget.get("cost_usd"),
                extra=requested_budget,
            )

        exec_context = {
            "project_id": pid,
            "pipeline_id": plid,
            "compile_artifact_id": pipeline["compile_artifact_id"],
            "script_text": artifact["script_text"],
            "test_text": artifact.get("test_text", ""),
            "bundle_digest": pipeline["bundle_digest"],
            "allow_network": False,
            "timeout_s": eff_timeout,
            "max_output_bytes": eff_max_output,
            "budget_limit": dict(budget_limit),
            "determinism_class": determinism_class,
            "external_code_approved": has_external and external_approved,
        }

        if runner is not None:
            raw_result = runner(exec_context)
            runner_kind = "injected_isolated_runner"
        else:
            sbx = SandboxedResearchRunner(workspace_root)
            raw_result = sbx.execute_verified_artifact(
                pid,
                pipeline["compile_artifact_id"],
                timeout_s=eff_timeout,
                max_output_bytes=eff_max_output,
                determinism_class=determinism_class,
            )
            runner_kind = "os_sandbox_bridge"

        if not isinstance(raw_result, Mapping):
            raise PaperPipelineError("invalid_input", "Isolated runner must return a mapping")

        cost_summary = dict(raw_result.get("cost_summary") or {})
        observed_runtime = raw_result.get("runtime_seconds", cost_summary.get("runtime_seconds"))
        observed_output_bytes = raw_result.get(
            "output_bytes", raw_result.get("stdout_byte_len")
        )
        observed_cost = raw_result.get("cost_usd", cost_summary.get("cost_usd"))
        try:
            _check_budget_within_limit(
                budget_limit,
                runtime_seconds=observed_runtime,
                output_bytes=observed_output_bytes,
                cost_usd=observed_cost,
                extra=cost_summary,
            )
        except PaperPipelineError as exc:
            pipeline["state"] = "failed"
            pipeline["reason_code"] = exc.code
            pipeline["revision"] = int(pipeline["revision"]) + 1
            pipeline["updated_at"] = _now_iso()
            _append_history(
                pipeline,
                "run_isolated",
                "budget_exceeded",
                {"detail": str(exc)},
            )
            _write_pipeline(workspace_root, pipeline)
            raise

        executed_external = bool(
            has_external and external_approved and raw_result.get("executed_external_code", True)
        )
        parsed_output = raw_result.get("parsed_output")
        observed_metric = raw_result.get("observed_metric")
        if observed_metric is None and isinstance(parsed_output, Mapping):
            observed_metric = parsed_output.get("metric")
        if observed_metric is not None and not _is_finite_number(observed_metric):
            observed_metric = None

        stdout_sha = str(raw_result.get("stdout_sha256") or "")
        if not _valid_sha256_hex(stdout_sha):
            stdout_sha = _sha256_obj(
                {
                    "runner_kind": runner_kind,
                    "verified": bool(raw_result.get("verified")),
                    "exit_code": raw_result.get("exit_code"),
                    "observed_metric": observed_metric,
                }
            )

        receipt = raw_result.get("receipt")
        receipt_id = receipt.get("id") if isinstance(receipt, Mapping) else None
        run_record = {
            "runner_kind": runner_kind,
            "verified": bool(raw_result.get("verified")),
            "exit_code": raw_result.get("exit_code"),
            "reason_code": str(raw_result.get("reason_code") or ""),
            "network_allowed": False,
            "executed_external_code": executed_external,
            "observed_metric": float(observed_metric) if observed_metric is not None else None,
            "stdout_sha256": stdout_sha,
            "output_bytes": observed_output_bytes,
            "runtime_seconds": float(observed_runtime) if _is_finite_number(observed_runtime) else None,
            "cost_summary": cost_summary,
            "env_fingerprint": dict(raw_result.get("env_fingerprint") or {}),
            "receipt_id": receipt_id,
            "completed_at": _now_iso(),
        }

        pipeline["isolated_run"] = run_record
        pipeline["executed_external_code"] = executed_external
        pipeline["state"] = "ran_isolated"
        pipeline["reason_code"] = "isolated_run_completed"
        pipeline["revision"] = int(pipeline["revision"]) + 1
        pipeline["updated_at"] = _now_iso()
        _append_history(
            pipeline,
            "run_isolated",
            "ran_isolated",
            {
                "runner_kind": runner_kind,
                "verified": run_record["verified"],
                "executed_external_code": executed_external,
                "stdout_sha256": stdout_sha,
            },
        )
        _record_idempotency(pipeline, "run_isolated", idempotency_key)
        _write_pipeline(workspace_root, pipeline)
        return pipeline


def record_reproduction_stage(
    workspace_root: Path | str,
    project_id: str,
    pipeline_id: str,
    *,
    paper_baseline: float | None,
    candidate_metric: float | None,
    tolerance: float,
    partial_tolerance: float | None = None,
    metric_name: str | None = None,
    higher_is_better: bool = True,
    sample_count: int = 0,
    split: str = "paper_benchmark",
    holdout_isolated: bool = False,
    assumptions: list[str] | None = None,
    not_checked: list[str] | None = None,
    versions: Mapping[str, Any] | None = None,
    evidence_refs: list[dict[str, Any]] | None = None,
    verification_method: str = "differential_check",
    inconclusive_reason: str | None = None,
    idempotency_key: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Stage 4: compare candidate metric against paper baseline and attach DF-126 scope."""
    if not _is_finite_number(tolerance) or float(tolerance) < 0.0:
        raise PaperPipelineError("invalid_input", "tolerance must be a finite number >= 0")
    tol = float(tolerance)
    part_tol: float | None = None
    if partial_tolerance is not None:
        if not _is_finite_number(partial_tolerance) or float(partial_tolerance) < tol:
            raise PaperPipelineError(
                "invalid_input",
                "partial_tolerance must be a finite number >= tolerance",
            )
        part_tol = float(partial_tolerance)
    if type(sample_count) is not int or sample_count < 0:
        raise PaperPipelineError("invalid_input", "sample_count must be a non-negative integer")
    if type(holdout_isolated) is not bool:
        raise PaperPipelineError("invalid_input", "holdout_isolated must be a boolean")

    pid = _safe_id(project_id, "project_id")
    plid = _safe_id(pipeline_id, "pipeline_id")

    with _pipeline_lock(workspace_root, pid, plid):
        pipeline = _load_pipeline_unlocked(workspace_root, pid, plid)
        if _find_idempotent_entry(pipeline, "reproduce", idempotency_key) is not None:
            return pipeline
        _check_revision(pipeline, expected_revision)
        if pipeline.get("cancelled"):
            raise PaperPipelineError("cancelled", f"Pipeline {plid} is cancelled")
        if pipeline.get("state") != "ran_isolated":
            raise PaperPipelineError(
                "stage_violation",
                f"Cannot record reproduction from state {pipeline.get('state')!r}; isolated run is required",
            )

        base_ok = paper_baseline is not None and _is_finite_number(paper_baseline)
        cand_ok = candidate_metric is not None and _is_finite_number(candidate_metric)
        abs_diff: float | None = None
        signed_delta: float | None = None
        if inconclusive_reason or not base_ok or not cand_ok:
            status = "inconclusive"
            scope_verdict = "INCONCLUSIVE" if inconclusive_reason else "UNVERIFIED"
            reason = inconclusive_reason or "missing_baseline_or_candidate_metric"
        else:
            b_val = float(paper_baseline)
            c_val = float(candidate_metric)
            abs_diff = abs(c_val - b_val)
            signed_delta = (c_val - b_val) if higher_is_better else (b_val - c_val)
            if abs_diff <= tol:
                status = "reproduced"
                scope_verdict = "PASS"
                reason = "within_tolerance"
            elif part_tol is not None and abs_diff <= part_tol:
                status = "partially_reproduced"
                scope_verdict = "INCONCLUSIVE"
                reason = "within_partial_tolerance"
            else:
                status = "not_reproduced"
                scope_verdict = "FAIL"
                reason = "exceeds_tolerance"

        isolated_run = pipeline["isolated_run"]
        normalized_versions, ver_not_checked = _normalize_versions(
            versions, pipeline.get("versions") or {}
        )
        all_not_checked = [
            "held_out_project_benefit_not_yet_measured",
            *ver_not_checked,
            *(not_checked or []),
        ]
        if not pipeline.get("executed_external_code"):
            all_not_checked.append("external_code_not_executed")
        all_assumptions = [
            "offline_isolated_execution_no_network",
            *(assumptions or []),
        ]
        combined_evidence = [
            {
                "id": f"isolated-run:{plid}",
                "kind": "sandbox_execution",
                "sha256": isolated_run["stdout_sha256"],
            },
            *_normalize_evidence_refs(evidence_refs),
        ]
        scope_inputs = [
            {
                "role": "approval_bundle",
                "path_or_id": pipeline["compile_artifact_id"],
                "sha256": pipeline["bundle_digest"],
            },
            {
                "role": "compile_bundle",
                "path_or_id": pipeline["compile_artifact_id"],
                "sha256": pipeline["compile_bundle_sha256"],
            },
        ]
        scope = build_verification_scope(
            method=verification_method,
            inputs=scope_inputs,
            versions=normalized_versions,
            assumptions=all_assumptions,
            sample_count=sample_count,
            split=split,
            holdout_isolated=holdout_isolated,
            not_checked=all_not_checked,
            verdict=scope_verdict,
            evidence_refs=combined_evidence,
        )
        validate_verification_scope(scope, verify_digest=True)

        pipeline["reproduction"] = {
            "metric_name": metric_name or pipeline["method"]["target_metric"],
            "paper_baseline": float(paper_baseline) if base_ok else None,
            "candidate_metric": float(candidate_metric) if cand_ok else None,
            "tolerance": tol,
            "partial_tolerance": part_tol,
            "abs_diff": abs_diff,
            "signed_delta": signed_delta,
            "higher_is_better": bool(higher_is_better),
            "status": status,
            "reason_code": reason,
            "verification_scope": scope,
            "recorded_at": _now_iso(),
        }
        pipeline["state"] = "reproduction_recorded"
        pipeline["reason_code"] = f"reproduction_{status}"
        pipeline["revision"] = int(pipeline["revision"]) + 1
        pipeline["updated_at"] = _now_iso()
        _append_history(
            pipeline,
            "reproduce",
            status,
            {
                "abs_diff": abs_diff,
                "tolerance": tol,
                "scope_sha256": scope["content_sha256"],
            },
        )
        _record_idempotency(pipeline, "reproduce", idempotency_key)
        _write_pipeline(workspace_root, pipeline)
        return pipeline


def record_project_benefit_stage(
    workspace_root: Path | str,
    project_id: str,
    pipeline_id: str,
    *,
    held_out_eval_id: str,
    eval_digest: str | None,
    baseline_score: float | None,
    candidate_score: float | None,
    improved_count: int | None = None,
    regressed_count: int | None = None,
    unchanged_count: int = 0,
    higher_is_better: bool = True,
    cost_summary: Mapping[str, Any] | None = None,
    assumptions: list[str] | None = None,
    not_checked: list[str] | None = None,
    versions: Mapping[str, Any] | None = None,
    evidence_refs: list[dict[str, Any]] | None = None,
    held_out_artifact: Mapping[str, Any] | None = None,
    source_lineage: Mapping[str, Any] | None = None,
    prior_pipeline_id: str | None = None,
    prior_run_lineage: Mapping[str, Any] | None = None,
    idempotency_key: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Stage 5: measure held-out project benefit and auto-record negative results."""
    clean_eval_id = _require_non_empty_str(held_out_eval_id, "held_out_eval_id")
    for label, count in (
        ("improved_count", improved_count),
        ("regressed_count", regressed_count),
        ("unchanged_count", unchanged_count),
    ):
        if count is not None and (isinstance(count, bool) or type(count) is not int or count < 0):
            raise PaperPipelineError("invalid_input", f"{label} must be a non-negative integer")

    pid = _safe_id(project_id, "project_id")
    plid = _safe_id(pipeline_id, "pipeline_id")

    with _pipeline_lock(workspace_root, pid, plid):
        pipeline = _load_pipeline_unlocked(workspace_root, pid, plid)
        if _find_idempotent_entry(pipeline, "measure_benefit", idempotency_key) is not None:
            return pipeline
        _check_revision(pipeline, expected_revision)
        if pipeline.get("cancelled"):
            raise PaperPipelineError("cancelled", f"Pipeline {plid} is cancelled")
        if pipeline.get("state") != "reproduction_recorded":
            raise PaperPipelineError(
                "stage_violation",
                f"Cannot measure project benefit from state {pipeline.get('state')!r}; reproduction check is required",
            )

        repro = pipeline["reproduction"]
        repro_status = repro["status"]
        clean_eval_digest = (
            eval_digest.strip() if isinstance(eval_digest, str) and eval_digest.strip() else None
        )
        if clean_eval_digest is not None and not _valid_sha256_hex(clean_eval_digest):
            raise PaperPipelineError(
                "invalid_input",
                "eval_digest must be a 64-character lowercase hex SHA-256 digest",
            )

        held_out_source = "caller_supplied"
        held_out_artifact_digest: str | None = None
        artifact_lineage: dict[str, str] = {}
        eff_baseline = baseline_score
        eff_candidate = candidate_score
        eff_improved = improved_count
        eff_regressed = regressed_count
        eff_unchanged = unchanged_count
        eff_cost = dict(cost_summary or {})

        if held_out_artifact is not None:
            validated_art = _validate_held_out_artifact(
                held_out_artifact,
                expected_eval_id=clean_eval_id,
                expected_eval_digest=clean_eval_digest,
                caller_baseline=baseline_score,
                caller_candidate=candidate_score,
                caller_improved=improved_count,
                caller_regressed=regressed_count,
                caller_unchanged=unchanged_count,
            )
            held_out_source = "direct_artifact"
            held_out_artifact_digest = validated_art["artifact_digest"]
            clean_eval_digest = validated_art["eval_digest"]
            eff_baseline = validated_art["baseline_score"]
            eff_candidate = validated_art["candidate_score"]
            eff_improved = validated_art["improved_count"]
            eff_regressed = validated_art["regressed_count"]
            eff_unchanged = validated_art["unchanged_count"]
            if not eff_cost:
                eff_cost = validated_art["cost_summary"]
            artifact_lineage = validated_art["source_lineage"]

        base_ok = eff_baseline is not None and _is_finite_number(eff_baseline)
        cand_ok = eff_candidate is not None and _is_finite_number(eff_candidate)

        counts_supplied = eff_improved is not None or eff_regressed is not None
        imp = int(eff_improved or 0)
        reg = int(eff_regressed or 0)
        unch = int(eff_unchanged)
        sample_count = imp + reg + unch

        normalized_versions, ver_not_checked = _normalize_versions(
            versions, pipeline.get("versions") or {}
        )
        current_lineage = _merge_source_lineage(
            _normalize_source_lineage(pipeline.get("source_lineage"), label="pipeline.source_lineage"),
            artifact_lineage,
            _normalize_source_lineage(source_lineage, label="source_lineage"),
        )
        eff_prior_id = (
            _safe_id(prior_pipeline_id, "prior_pipeline_id")
            if prior_pipeline_id is not None
            else pipeline.get("prior_pipeline_id")
        )
        prior_pipeline_doc: dict[str, Any] | None = None
        if eff_prior_id is not None:
            try:
                prior_pipeline_doc = _load_pipeline_unlocked(workspace_root, pid, eff_prior_id)
            except FileNotFoundError as exc:
                raise PaperPipelineError(
                    "lineage_mismatch",
                    f"Prior pipeline {eff_prior_id!r} not found in project {pid!r}",
                ) from exc

        lineage_check = _cross_check_prior_run_lineage(
            current_lineage=current_lineage,
            current_versions=normalized_versions,
            current_eval_id=clean_eval_id,
            current_eval_digest=clean_eval_digest,
            prior_pipeline_id=eff_prior_id,
            prior_pipeline=prior_pipeline_doc,
            prior_run_lineage=prior_run_lineage,
        )

        all_not_checked = [*ver_not_checked, *(not_checked or [])]
        if not counts_supplied:
            all_not_checked.append("per_item_counts_not_supplied")
        if not pipeline.get("executed_external_code"):
            all_not_checked.append("external_code_not_executed")

        negative_record_dict: dict[str, Any] | None = None
        delta: float | None = None
        if not base_ok or not cand_ok or clean_eval_digest is None:
            benefit_verdict = "UNVERIFIED"
            scope_verdict = "UNVERIFIED"
            reason = "missing_paired_held_out_measurements"
            all_not_checked.append("held_out_measurements_missing")
            eval_sha = _sha256_text(f"missing-eval:{clean_eval_id}")
        else:
            b_val = float(eff_baseline)
            c_val = float(eff_candidate)
            delta = (c_val - b_val) if higher_is_better else (b_val - c_val)
            eval_sha = clean_eval_digest
            if lineage_check["status"] == "diverged":
                benefit_verdict = "INCONCLUSIVE"
                scope_verdict = "INCONCLUSIVE"
                reason = "prior_run_lineage_mismatch"
                all_not_checked.append("prior_run_lineage_mismatch")
                neg_outcome = ""
            elif delta < 0.0 or reg > imp:
                benefit_verdict = "regressed"
                scope_verdict = "FAIL"
                reason = "project_benefit_regressed"
                neg_outcome = "refuted"
            elif delta == 0.0 or repro_status == "not_reproduced":
                benefit_verdict = "no_improvement"
                scope_verdict = "FAIL" if repro_status == "not_reproduced" else "INCONCLUSIVE"
                reason = (
                    "reproduction_failed"
                    if repro_status == "not_reproduced"
                    else "no_held_out_improvement"
                )
                neg_outcome = "null_result"
            else:
                benefit_verdict = "improved"
                scope_verdict = "PASS"
                reason = "held_out_improvement_verified"
                neg_outcome = ""

            if benefit_verdict in ("no_improvement", "regressed"):
                first_claim_id = pipeline["method"]["claims"][0]["id"]
                neg_record = NegativeResultRecord(
                    id=f"neg-{plid}-r{pipeline['revision']}",
                    claim_id=first_claim_id,
                    hypothesis_id=plid,
                    summary=(
                        f"Paper {pipeline['method']['paper_id']} yielded {benefit_verdict} "
                        f"on held-out eval {clean_eval_id} "
                        f"(baseline={b_val}, candidate={c_val}, delta={delta:.6g}, "
                        f"improved={imp}, regressed={reg}, reproduction={repro_status})."
                    ),
                    reason_code=reason,
                    metrics={
                        "baseline_score": b_val,
                        "candidate_score": c_val,
                        "delta": delta,
                        "improved_count": imp,
                        "regressed_count": reg,
                        "unchanged_count": unch,
                        "held_out_eval_id": clean_eval_id,
                        "eval_digest": clean_eval_digest,
                        "reproduction_status": repro_status,
                        "cost_summary": eff_cost,
                    },
                    reproduction_status=_REPRO_TO_DISCOVERY_STATUS.get(repro_status, "failed"),
                    scientific_outcome=neg_outcome,
                )
                negative_record_dict = append_negative_result(workspace_root, pid, neg_record)

        combined_evidence = [
            {
                "id": f"held-out-eval:{clean_eval_id}",
                "kind": "held_out_evaluation",
                "sha256": eval_sha,
            },
            *_normalize_evidence_refs(evidence_refs),
        ]
        if held_out_artifact_digest is not None:
            combined_evidence.append(
                {
                    "id": f"held-out-artifact:{clean_eval_id}",
                    "kind": "held_out_artifact",
                    "sha256": held_out_artifact_digest,
                }
            )
        if lineage_check["checked"]:
            combined_evidence.append(
                {
                    "id": f"prior-run-lineage:{eff_prior_id or lineage_check['prior_run_id'] or 'external'}",
                    "kind": "prior_run_lineage_check",
                    "sha256": _sha256_obj(lineage_check),
                }
            )
        scope = build_verification_scope(
            method="paired_eval",
            inputs=[
                {
                    "role": "held_out_eval",
                    "path_or_id": clean_eval_id,
                    "sha256": eval_sha,
                },
                {
                    "role": "approval_bundle",
                    "path_or_id": pipeline["compile_artifact_id"],
                    "sha256": pipeline["bundle_digest"],
                },
            ],
            versions=normalized_versions,
            assumptions=[
                "paired_held_out_project_evaluation",
                "no_auto_model_swap_or_weight_merge",
                *(assumptions or []),
            ],
            sample_count=sample_count,
            split="held_out",
            holdout_isolated=bool(clean_eval_digest),
            not_checked=all_not_checked,
            verdict=scope_verdict,
            evidence_refs=combined_evidence,
        )
        validate_verification_scope(scope, verify_digest=True)

        pipeline["benefit"] = {
            "held_out_eval_id": clean_eval_id,
            "eval_digest": clean_eval_digest,
            "held_out_source": held_out_source,
            "held_out_artifact_digest": held_out_artifact_digest,
            "baseline_score": float(eff_baseline) if base_ok else None,
            "candidate_score": float(eff_candidate) if cand_ok else None,
            "delta": delta,
            "higher_is_better": bool(higher_is_better),
            "improved_count": imp if counts_supplied else None,
            "regressed_count": reg if counts_supplied else None,
            "unchanged_count": unch,
            "cost_summary": eff_cost,
            "source_lineage": current_lineage,
            "lineage_check": lineage_check,
            "benefit_verdict": benefit_verdict,
            "reason_code": reason,
            "negative_result_id": (
                negative_record_dict["id"] if negative_record_dict is not None else None
            ),
            "negative_result_recorded": negative_record_dict is not None,
            "model_swap_triggered": False,
            "weights_merged": False,
            "verification_scope": scope,
            "recorded_at": _now_iso(),
        }
        pipeline["model_swap_triggered"] = False
        pipeline["weights_merged"] = False
        pipeline["state"] = "benefit_measured"
        pipeline["reason_code"] = f"benefit_{benefit_verdict}"
        pipeline["revision"] = int(pipeline["revision"]) + 1
        pipeline["updated_at"] = _now_iso()
        _append_history(
            pipeline,
            "measure_benefit",
            benefit_verdict,
            {
                "held_out_eval_id": clean_eval_id,
                "held_out_source": held_out_source,
                "lineage_status": lineage_check["status"],
                "negative_result_id": (
                    negative_record_dict["id"] if negative_record_dict is not None else None
                ),
                "scope_sha256": scope["content_sha256"],
            },
        )
        _record_idempotency(pipeline, "measure_benefit", idempotency_key)
        _write_pipeline(workspace_root, pipeline)
        return pipeline


def cancel_paper_pipeline(
    workspace_root: Path | str,
    project_id: str,
    pipeline_id: str,
    *,
    reason: str = "user_cancelled",
    actor_id: str = "user",
    idempotency_key: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Cancel a pipeline while preserving its audit trail and all prior stage artifacts."""
    pid = _safe_id(project_id, "project_id")
    plid = _safe_id(pipeline_id, "pipeline_id")
    clean_reason = _require_non_empty_str(reason, "reason")
    clean_actor = _require_non_empty_str(actor_id, "actor_id")

    with _pipeline_lock(workspace_root, pid, plid):
        pipeline = _load_pipeline_unlocked(workspace_root, pid, plid)
        if _find_idempotent_entry(pipeline, "cancel", idempotency_key) is not None:
            return pipeline
        _check_revision(pipeline, expected_revision)
        if pipeline.get("cancelled"):
            return pipeline
        prior_state = pipeline.get("state")
        pipeline["cancelled"] = True
        pipeline["cancel_reason"] = clean_reason
        pipeline["cancelled_by"] = clean_actor
        pipeline["cancelled_at"] = _now_iso()
        pipeline["state"] = "cancelled"
        pipeline["reason_code"] = "cancelled"
        pipeline["revision"] = int(pipeline["revision"]) + 1
        pipeline["updated_at"] = _now_iso()
        _append_history(
            pipeline,
            "cancel",
            "cancelled",
            {
                "prior_state": prior_state,
                "reason": clean_reason,
                "actor_id": clean_actor,
            },
        )
        _record_idempotency(pipeline, "cancel", idempotency_key)
        _write_pipeline(workspace_root, pipeline)
        return pipeline


def get_paper_pipeline(
    workspace_root: Path | str,
    project_id: str,
    pipeline_id: str,
) -> dict[str, Any]:
    """Read-only fetch of a single paper pipeline snapshot."""
    return _load_pipeline_unlocked(workspace_root, project_id, pipeline_id)


def list_paper_pipelines(
    workspace_root: Path | str,
    project_id: str,
) -> list[dict[str, Any]]:
    """Read-only listing of all paper pipelines inside project_id (no silent truncation)."""
    pid = _safe_id(project_id, "project_id")
    directory = _pipeline_dir(workspace_root, pid)
    if not directory.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for entry in sorted(directory.glob("*.json")):
        if entry.is_symlink() or not entry.is_file():
            continue
        data = json.loads(entry.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("project_id") == pid:
            items.append(data)
    return items


def build_studio_handoff_for_pipeline(
    workspace_root: Path | str,
    project_id: str,
    pipeline_id: str,
    project: dict[str, Any],
    branch_id: str,
    *,
    target: str = "local_ssh",
    smoke_check_report: dict[str, Any] | None = None,
    draft: bool = False,
    merge_method: str | None = None,
    merge_recipe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Studio/GPU handoff spec via studio_bridge only after benefit passes (or as draft)."""
    pid = _safe_id(project_id, "project_id")
    if not isinstance(project, dict) or project.get("id") != pid:
        raise PaperPipelineError(
            "project_mismatch",
            f"Studio project id {project.get('id') if isinstance(project, dict) else None!r} != {pid!r}",
        )
    if target not in VALID_HANDOFF_TARGETS:
        raise PaperPipelineError("invalid_input", f"Unsupported handoff target: {target}")

    pipeline = get_paper_pipeline(workspace_root, pid, pipeline_id)
    benefit = pipeline.get("benefit") or {}
    benefit_verdict = benefit.get("benefit_verdict")

    if not draft:
        if pipeline.get("cancelled"):
            raise PaperPipelineError("cancelled", f"Pipeline {pipeline_id} is cancelled")
        if pipeline.get("state") != "benefit_measured" or benefit_verdict != "improved":
            raise PaperPipelineError(
                "stage_violation",
                f"Studio handoff requires benefit_measured/improved; got state={pipeline.get('state')!r}, verdict={benefit_verdict!r}",
            )
        lineage_check = benefit.get("lineage_check") or {}
        if lineage_check.get("status") == "diverged":
            raise PaperPipelineError(
                "lineage_mismatch",
                "Studio handoff blocked: source/run lineage diverged from prior run",
            )
        spec = build_studio_handoff_spec(
            project,
            branch_id,
            target=target,
            smoke_check_report=smoke_check_report or {},
            merge_method=merge_method,
            merge_recipe=merge_recipe,
        )
        return {
            **spec,
            "pipeline_id": pipeline["pipeline_id"],
            "pipeline_revision": pipeline["revision"],
            "benefit_verdict": benefit_verdict,
            "evidence_verified": True,
            "is_draft": False,
        }

    if isinstance(smoke_check_report, dict) and smoke_check_report.get("all_passed") is True:
        spec = build_studio_handoff_spec(
            project,
            branch_id,
            target=target,
            smoke_check_report=smoke_check_report,
            merge_method=merge_method,
            merge_recipe=merge_recipe,
        )
        return {
            **spec,
            "pipeline_id": pipeline["pipeline_id"],
            "pipeline_revision": pipeline["revision"],
            "benefit_verdict": benefit_verdict,
            "evidence_verified": False,
            "is_draft": True,
        }

    branches = project.get("branches")
    if not isinstance(branches, dict) or branch_id not in branches:
        raise ValueError(f"Unknown branch: {branch_id}")
    branch = branches[branch_id]
    draft_spec: dict[str, Any] = {
        "schema": "dataforge.paper2exec.studio_handoff.v1",
        "project_id": project["id"],
        "project_revision": project.get("revision"),
        "pipeline_id": pipeline["pipeline_id"],
        "pipeline_revision": pipeline["revision"],
        "branch_id": branch_id,
        "branch_name": branch.get("name"),
        "target": target,
        "merge_method": merge_method,
        "merge_recipe": dict(merge_recipe or {}) if merge_method else None,
        "parameters": dict(branch.get("parameters") or {}),
        "smoke_check_verified": False,
        "requires_explicit_user_launch": True,
        "contains_secrets": False,
        "benefit_verdict": benefit_verdict,
        "evidence_verified": False,
        "is_draft": True,
    }
    draft_spec["handoff_digest"] = _sha256_obj(draft_spec)
    return draft_spec


__all__ = [
    "BENEFIT_VERDICTS",
    "PIPELINE_SCHEMA_VERSION",
    "PIPELINE_STATES",
    "REPRODUCTION_CLASSIFICATIONS",
    "PaperPipelineError",
    "approve_paper_pipeline",
    "build_studio_handoff_for_pipeline",
    "cancel_paper_pipeline",
    "compute_pipeline_bundle_digest",
    "extract_method_stage",
    "get_paper_pipeline",
    "list_paper_pipelines",
    "record_project_benefit_stage",
    "record_reproduction_stage",
    "run_isolated_stage",
]
