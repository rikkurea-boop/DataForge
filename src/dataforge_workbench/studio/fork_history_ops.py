"""Shared deterministic Fork & Full History operations (DF-150).

Usable by Desktop IPC, CLI, and MCP without creating a competing checkpoint store:
- ``ModelGitStore`` (``.dataforge/model_git.sqlite``) is the single source of truth
  for immutable checkpoints, branches, lineage, and idempotency.
- ``.dataforge/fork_history_ops.json`` persists only the monotonic fencing token
  and optional active serving checkpoint pointer metadata.
- All operations enforce ``verify_project_target`` (DF-123) and fail closed on
  cross-project targets, stale fencing tokens, cancelled confirmations, or
  missing/invalid swap evidence (DF-127).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from dataforge_workbench.labs.model_git import (
    _UNSET,
    DuplicateBranchError,
    HeadConflictError,
    IdempotencyConflictError,
    ModelGitStore,
    ProjectScopeError,
)
from dataforge_workbench.security.paths import is_link_metadata, reject_link_ancestors
from dataforge_workbench.security.project_gate import verify_project_target
from dataforge_workbench.state.locks import LocalFileLock

from .model_swap import ModelSwapController, _validate_swap_evidence
from .models import StudioError, utc_now_iso
from .runner_protocol import atomic_write_json
from .swap_evidence import SwapErrorCode, SwapEvidenceError

MODEL_GIT_DB_RELATIVE = Path(".dataforge") / "model_git.sqlite"
FORK_HISTORY_STATE_RELATIVE = Path(".dataforge") / "fork_history_ops.json"
FORK_HISTORY_LOCK_RELATIVE = Path(".dataforge") / "fork_history_ops.lock"
FORK_HISTORY_STATE_SCHEMA = "dataforge.studio.fork_history_ops.v1"

_MAX_BRANCH_NAME_LEN = 128
_SAFE_STATE_MAX_BYTES = 2 * 1024 * 1024
_IDEMPOTENCY_RECORD_CAP = 200
_WHITESPACE_RE = re.compile(r"\s+")


class ForkHistoryError(StudioError):
    """Structured fail-closed error for DF-150 fork history operations."""

    def __init__(
        self,
        reason: str,
        message: str,
        *,
        code: str = "DF618",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(code, message)
        self.reason = reason
        self.details: dict[str, Any] = dict(details or {})

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "reason": self.reason,
            "message": self.message,
            "details": dict(self.details),
        }


def resolve_model_git_db_path(workspace: str | Path) -> Path:
    """Return the canonical project-scoped ModelGitStore SQLite path."""
    return Path(workspace).resolve(strict=True) / MODEL_GIT_DB_RELATIVE


def _state_paths(workspace: Path) -> tuple[Path, Path]:
    return workspace / FORK_HISTORY_STATE_RELATIVE, workspace / FORK_HISTORY_LOCK_RELATIVE


def _default_state(project_id: str) -> dict[str, Any]:
    return {
        "schema_version": FORK_HISTORY_STATE_SCHEMA,
        "project_id": project_id,
        "fencing_token": 0,
        "serving_checkpoint_id": None,
        "updated_at": None,
        "fork_replays": {},
    }


def _read_state_unlocked(state_path: Path, project_id: str) -> dict[str, Any]:
    if not state_path.exists() and not state_path.is_symlink():
        return _default_state(project_id)
    meta = state_path.lstat()
    if is_link_metadata(meta) or not state_path.is_file():
        raise ForkHistoryError("state_corrupted", "Fork history state path is not a regular file.")
    reject_link_ancestors(state_path)
    raw_bytes = state_path.read_bytes()
    if len(raw_bytes) > _SAFE_STATE_MAX_BYTES:
        raise ForkHistoryError("state_corrupted", "Fork history state exceeds maximum allowed size.")
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ForkHistoryError("state_corrupted", f"Fork history state is unreadable: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema_version") != FORK_HISTORY_STATE_SCHEMA:
        raise ForkHistoryError("state_corrupted", "Fork history state schema is invalid.")
    if doc.get("project_id") != project_id:
        raise ForkHistoryError(
            "project_mismatch",
            "Fork history state belongs to a different project_id.",
            details={"expected_project_id": project_id, "actual_project_id": doc.get("project_id")},
        )
    token = doc.get("fencing_token")
    if isinstance(token, bool) or not isinstance(token, int) or token < 0:
        raise ForkHistoryError("state_corrupted", "Fork history fencing_token is invalid.")
    replays = doc.get("fork_replays")
    if not isinstance(replays, dict):
        replays = {}
    return {
        "schema_version": FORK_HISTORY_STATE_SCHEMA,
        "project_id": project_id,
        "fencing_token": token,
        "serving_checkpoint_id": (
            doc["serving_checkpoint_id"]
            if isinstance(doc.get("serving_checkpoint_id"), str) and doc["serving_checkpoint_id"]
            else None
        ),
        "updated_at": doc.get("updated_at") if isinstance(doc.get("updated_at"), str) else None,
        "fork_replays": dict(replays),
    }


def _write_state_unlocked(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    reject_link_ancestors(state_path.parent)
    replays = state.get("fork_replays")
    if isinstance(replays, dict) and len(replays) > _IDEMPOTENCY_RECORD_CAP:
        keys = list(replays.keys())[-_IDEMPOTENCY_RECORD_CAP:]
        state = {**state, "fork_replays": {k: replays[k] for k in keys}}
    atomic_write_json(state_path, state)


def _validate_branch_name(name: str) -> str:
    if not isinstance(name, str):
        raise ForkHistoryError("invalid_branch_name", "new_branch_name must be a string.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise ForkHistoryError("invalid_branch_name", "new_branch_name contains control characters.")
    cleaned = name.strip()
    if not cleaned or len(cleaned) > _MAX_BRANCH_NAME_LEN:
        raise ForkHistoryError(
            "invalid_branch_name",
            f"new_branch_name must be 1..{_MAX_BRANCH_NAME_LEN} non-whitespace characters.",
        )
    if ".." in cleaned or cleaned.startswith("/") or cleaned.endswith("/"):
        raise ForkHistoryError("invalid_branch_name", "new_branch_name contains forbidden path tokens.")
    return cleaned


def _validate_project_workspace(workspace: str | Path, project_id: str) -> Path:
    verify_project_target(
        workspace,
        expected_project_id=project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    root = Path(workspace).resolve(strict=True)
    db = root / MODEL_GIT_DB_RELATIVE
    if db.is_symlink() or db.exists():
        if is_link_metadata(db.lstat()) or not db.is_file():
            raise ForkHistoryError("invalid_store", "Model history must be a regular file.")
        reject_link_ancestors(db)
    return root


def _safe_source_label(ckpt: Mapping[str, Any]) -> str:
    dataset = ckpt.get("dataset") if isinstance(ckpt.get("dataset"), Mapping) else {}
    base = ckpt.get("base_model") if isinstance(ckpt.get("base_model"), Mapping) else {}
    parts: list[str] = []
    ds_name = str(dataset.get("name") or "").strip()
    ds_ver = str(dataset.get("version") or "").strip()
    if ds_name and ds_ver:
        parts.append(f"{ds_name}@{ds_ver}")
    elif ds_name or ds_ver:
        parts.append(ds_name or ds_ver)
    base_id = str(base.get("model_id") or base.get("name") or "").strip()
    if base_id:
        parts.append(base_id)
    return " · ".join(parts) if parts else "unknown source"


def _compute_config_diff(
    from_cfg: Mapping[str, Any],
    to_cfg: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str], dict[str, dict[str, Any]]]:
    added = {k: to_cfg[k] for k in sorted(to_cfg) if k not in from_cfg}
    removed = sorted(k for k in from_cfg if k not in to_cfg)
    changed = {
        k: {"from": from_cfg[k], "to": to_cfg[k]}
        for k in sorted(set(from_cfg) & set(to_cfg))
        if from_cfg[k] != to_cfg[k]
    }
    return added, removed, changed


def _format_delta_summary(
    ckpt: Mapping[str, Any],
    parent: Mapping[str, Any] | None,
) -> str:
    if parent is None:
        return "Initial milestone"
    deltas: list[str] = []
    ds_now = ckpt.get("dataset") if isinstance(ckpt.get("dataset"), Mapping) else {}
    ds_prev = parent.get("dataset") if isinstance(parent.get("dataset"), Mapping) else {}
    if ds_now.get("sha256") != ds_prev.get("sha256") or ds_now.get("version") != ds_prev.get("version"):
        deltas.append(f"dataset→{ds_now.get('version') or 'updated'}")
    bm_now = ckpt.get("base_model") if isinstance(ckpt.get("base_model"), Mapping) else {}
    bm_prev = parent.get("base_model") if isinstance(parent.get("base_model"), Mapping) else {}
    if bm_now.get("sha256") != bm_prev.get("sha256") or bm_now.get("model_id") != bm_prev.get("model_id"):
        deltas.append(f"base→{bm_now.get('model_id') or 'updated'}")
    ad_now = ckpt.get("adapter_ref") if isinstance(ckpt.get("adapter_ref"), Mapping) else {}
    ad_prev = parent.get("adapter_ref") if isinstance(parent.get("adapter_ref"), Mapping) else {}
    if ad_now.get("sha256") != ad_prev.get("sha256"):
        deltas.append("adapter updated")
    added, removed, changed = _compute_config_diff(
        parent.get("config") if isinstance(parent.get("config"), Mapping) else {},
        ckpt.get("config") if isinstance(ckpt.get("config"), Mapping) else {},
    )
    cfg_parts = list(changed.keys()) + [f"+{k}" for k in added] + [f"-{k}" for k in removed]
    if cfg_parts:
        deltas.append("config: " + ", ".join(cfg_parts[:4]) + ("…" if len(cfg_parts) > 4 else ""))
    if not deltas:
        return "No material delta from parent"
    return "; ".join(deltas)


def _format_eval_summary(ckpt: Mapping[str, Any]) -> str | None:
    ev = ckpt.get("eval_evidence_ref")
    if not isinstance(ev, Mapping):
        return None
    name = str(ev.get("metric_name") or "").strip()
    val = ev.get("metric_value")
    if name and isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{name}={val}"
    if name:
        return name
    return None


def _extract_note(ckpt: Mapping[str, Any]) -> str:
    for container_key in ("config", "environment"):
        container = ckpt.get(container_key)
        if isinstance(container, Mapping):
            raw = container.get("note")
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    return ""


def _enrich_milestone(
    ckpt: Mapping[str, Any],
    *,
    by_id: Mapping[str, Mapping[str, Any]],
    branch_names_by_id: Mapping[str, str],
    heads_by_ckpt: Mapping[str, list[str]],
    serving_checkpoint_id: str | None,
) -> dict[str, Any]:
    ckpt_id = str(ckpt["checkpoint_id"])
    parent_id = ckpt.get("parent_checkpoint_id")
    parent = by_id.get(parent_id) if isinstance(parent_id, str) else None
    branch_id = str(ckpt.get("branch_id") or "")
    branch_name = branch_names_by_id.get(branch_id, branch_id or "detached")
    dataset = ckpt.get("dataset") if isinstance(ckpt.get("dataset"), Mapping) else {}
    base = ckpt.get("base_model") if isinstance(ckpt.get("base_model"), Mapping) else {}
    note = _extract_note(ckpt)
    eval_summary = _format_eval_summary(ckpt)
    config = dict(ckpt.get("config") or {}) if isinstance(ckpt.get("config"), Mapping) else {}
    return {
        "checkpoint_id": ckpt_id,
        "name": str(ckpt.get("name") or ckpt_id),
        "branch_id": branch_id,
        "branch_name": branch_name,
        "branch_heads": list(heads_by_ckpt.get(ckpt_id, ())),
        "parent_checkpoint_id": parent_id,
        "commit_id": ckpt.get("commit_id"),
        "run_id": ckpt.get("run_id"),
        "is_draft": bool(ckpt.get("is_draft", False)),
        "is_serving": serving_checkpoint_id is not None and ckpt_id == serving_checkpoint_id,
        "created_at": str(ckpt.get("created_at") or ""),
        "content_digest": str(ckpt.get("content_digest") or ""),
        "config_digest": str(ckpt.get("config_digest") or ""),
        "dataset_sha256": dataset.get("sha256"),
        "dataset_name": str(dataset.get("name") or ""),
        "dataset_version": str(dataset.get("version") or ""),
        "base_model_id": str(base.get("model_id") or ""),
        "note": note,
        "source_label": _safe_source_label(ckpt),
        "delta_summary": _format_delta_summary(ckpt, parent),
        "eval_summary": eval_summary,
        "evidence_present": isinstance(ckpt.get("eval_evidence_ref"), Mapping)
        and bool(ckpt.get("eval_evidence_ref")),
        "config_summary": config,
    }


def _matches_query(item: Mapping[str, Any], norm_query: str) -> bool:
    if not norm_query:
        return True
    haystack = " ".join(
        str(item.get(key) or "")
        for key in (
            "checkpoint_id",
            "name",
            "branch_name",
            "note",
            "run_id",
            "source_label",
            "delta_summary",
            "dataset_name",
            "dataset_version",
            "base_model_id",
        )
    )
    if item.get("branch_heads"):
        haystack += " " + " ".join(str(b) for b in item["branch_heads"])
    haystack = _WHITESPACE_RE.sub(" ", haystack).lower()
    return norm_query in haystack


def get_fencing_token(workspace: str | Path, project_id: str) -> int:
    """Read the current monotonic fencing token for ``project_id``."""
    root = _validate_project_workspace(workspace, project_id)
    state_path, _ = _state_paths(root)
    return int(_read_state_unlocked(state_path, project_id)["fencing_token"])


def list_all_milestones(
    workspace: str | Path,
    project_id: str,
    *,
    query: str = "",
    branch: str | None = None,
    limit: int | None = None,
    include_drafts: bool = True,
) -> dict[str, Any]:
    """Return ALL valid project-scoped milestones (never capped at 8 by default)."""
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ForkHistoryError("invalid_limit", "limit must be a positive integer or None.")
    root = _validate_project_workspace(workspace, project_id)
    state_path, _ = _state_paths(root)
    state = _read_state_unlocked(state_path, project_id)
    db_path = root / MODEL_GIT_DB_RELATIVE
    if not db_path.exists():
        return {
            "project_id": project_id,
            "milestones": [],
            "total": 0,
            "all_count": 0,
            "returned": 0,
            "truncated": False,
            "branches": [],
            "serving_checkpoint_id": state["serving_checkpoint_id"],
            "fencing_token": state["fencing_token"],
        }

    with ModelGitStore(db_path) as store:
        branches = store.list_branches(project_id)
        branch_names_by_id = {b["branch_id"]: b["branch_name"] for b in branches}
        heads_by_ckpt: dict[str, list[str]] = {}
        for br in branches:
            head_id = br.get("head_checkpoint_id")
            if isinstance(head_id, str) and head_id:
                heads_by_ckpt.setdefault(head_id, []).append(br["branch_name"])
        for names in heads_by_ckpt.values():
            names.sort()

        all_raw = store.list_checkpoints(project_id, include_drafts=include_drafts)
        by_id = {str(c["checkpoint_id"]): c for c in all_raw}
        scoped_raw = (
            store.list_checkpoints(project_id, branch_name=branch, include_drafts=include_drafts)
            if branch is not None
            else all_raw
        )

    enriched = [
        _enrich_milestone(
            ckpt,
            by_id=by_id,
            branch_names_by_id=branch_names_by_id,
            heads_by_ckpt=heads_by_ckpt,
            serving_checkpoint_id=state["serving_checkpoint_id"],
        )
        for ckpt in scoped_raw
    ]
    norm_query = _WHITESPACE_RE.sub(" ", (query or "").strip()).lower()
    matched = [item for item in enriched if _matches_query(item, norm_query)]
    selected = matched[:limit] if limit is not None else matched
    return {
        "project_id": project_id,
        "milestones": selected,
        "total": len(matched),
        "all_count": len(all_raw),
        "returned": len(selected),
        "truncated": limit is not None and len(matched) > len(selected),
        "branches": [
            {
                "branch_id": b["branch_id"],
                "branch_name": b["branch_name"],
                "head_checkpoint_id": b["head_checkpoint_id"],
                "forked_from_checkpoint_id": b["forked_from_checkpoint_id"],
            }
            for b in branches
        ],
        "serving_checkpoint_id": state["serving_checkpoint_id"],
        "fencing_token": state["fencing_token"],
    }


def _determine_ancestry_relation(
    store: ModelGitStore,
    project_id: str,
    from_id: str,
    to_id: str,
) -> str:
    if from_id == to_id:
        return "same"
    to_ancestors = {c["checkpoint_id"] for c in store.trace_checkpoint_ancestry(project_id, to_id)}
    if from_id in to_ancestors:
        return "to_descends_from_from"
    from_ancestors = {c["checkpoint_id"] for c in store.trace_checkpoint_ancestry(project_id, from_id)}
    if to_id in from_ancestors:
        return "from_descends_from_to"
    return "diverged"


def preview_milestone_diff(
    workspace: str | Path,
    project_id: str,
    from_id: str,
    to_id: str,
) -> dict[str, Any]:
    """Read-only comparison between two milestones scoped to ``project_id``."""
    root = _validate_project_workspace(workspace, project_id)
    db_path = root / MODEL_GIT_DB_RELATIVE
    if not db_path.exists():
        raise ForkHistoryError("store_missing", f"No model history store found for project '{project_id}'.")

    with ModelGitStore(db_path) as store:
        try:
            src = store.get_checkpoint(project_id, from_id)
            dst = store.get_checkpoint(project_id, to_id)
        except ProjectScopeError as exc:
            raise ForkHistoryError("project_scope_violation", str(exc)) from exc
        except KeyError as exc:
            raise ForkHistoryError("checkpoint_not_found", str(exc)) from exc
        relation = _determine_ancestry_relation(store, project_id, from_id, to_id)

    cfg_added, cfg_removed, cfg_changed = _compute_config_diff(
        src.get("config") if isinstance(src.get("config"), Mapping) else {},
        dst.get("config") if isinstance(dst.get("config"), Mapping) else {},
    )
    src_ds = src.get("dataset") if isinstance(src.get("dataset"), Mapping) else {}
    dst_ds = dst.get("dataset") if isinstance(dst.get("dataset"), Mapping) else {}
    src_bm = src.get("base_model") if isinstance(src.get("base_model"), Mapping) else {}
    dst_bm = dst.get("base_model") if isinstance(dst.get("base_model"), Mapping) else {}
    src_ad = src.get("adapter_ref") if isinstance(src.get("adapter_ref"), Mapping) else {}
    dst_ad = dst.get("adapter_ref") if isinstance(dst.get("adapter_ref"), Mapping) else {}
    src_rs = src.get("resumable_state_ref") if isinstance(src.get("resumable_state_ref"), Mapping) else {}
    dst_rs = dst.get("resumable_state_ref") if isinstance(dst.get("resumable_state_ref"), Mapping) else {}

    eval_delta: dict[str, Any] | None = None
    src_ev = src.get("eval_evidence_ref") if isinstance(src.get("eval_evidence_ref"), Mapping) else None
    dst_ev = dst.get("eval_evidence_ref") if isinstance(dst.get("eval_evidence_ref"), Mapping) else None
    if (
        src_ev
        and dst_ev
        and src_ev.get("metric_name") == dst_ev.get("metric_name")
        and isinstance(src_ev.get("metric_value"), (int, float))
        and not isinstance(src_ev.get("metric_value"), bool)
        and isinstance(dst_ev.get("metric_value"), (int, float))
        and not isinstance(dst_ev.get("metric_value"), bool)
    ):
        eval_delta = {
            "metric_name": str(src_ev["metric_name"]),
            "from": float(src_ev["metric_value"]),
            "to": float(dst_ev["metric_value"]),
            "delta": round(float(dst_ev["metric_value"]) - float(src_ev["metric_value"]), 6),
        }

    return {
        "project_id": project_id,
        "from_checkpoint_id": from_id,
        "to_checkpoint_id": to_id,
        "from_name": str(src.get("name") or from_id),
        "to_name": str(dst.get("name") or to_id),
        "ancestry_relation": relation,
        "same_content": src.get("content_digest") == dst.get("content_digest"),
        "dataset_changed": (
            src_ds.get("sha256") != dst_ds.get("sha256")
            or src_ds.get("version") != dst_ds.get("version")
        ),
        "base_model_changed": (
            src_bm.get("sha256") != dst_bm.get("sha256")
            or src_bm.get("model_id") != dst_bm.get("model_id")
        ),
        "adapter_changed": src_ad.get("sha256") != dst_ad.get("sha256"),
        "resumable_state_changed": src_rs.get("sha256") != dst_rs.get("sha256"),
        "config_added": cfg_added,
        "config_removed": cfg_removed,
        "config_changed": cfg_changed,
        "eval_delta": eval_delta,
        "source_label": _safe_source_label(dst),
        "delta_summary": _format_delta_summary(dst, src),
        "read_only": True,
        "serving_model_changed": False,
    }


def revert_and_fork_branch(
    workspace: str | Path,
    project_id: str,
    checkpoint_id: str,
    new_branch_name: str,
    *,
    expected_fencing_token: int | None = None,
    idempotency_key: str | None = None,
    create_draft: bool = False,
    draft_name: str | None = None,
    draft_config_patch: Mapping[str, Any] | None = None,
    source_branch_name: str | None = None,
    expected_source_head_checkpoint_id: Any = _UNSET,
) -> dict[str, Any]:
    """Create a new project-scoped branch from any valid milestone.

    Never changes the serving model (``serving_model_changed`` is always ``False``).
    Rejects stale fencing tokens and replays matching idempotent requests safely.
    """
    root = _validate_project_workspace(workspace, project_id)
    branch_name = _validate_branch_name(new_branch_name)
    if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
        raise ForkHistoryError("invalid_checkpoint_id", "checkpoint_id is required.")
    ckpt_id = checkpoint_id.strip()

    if expected_fencing_token is not None and (
        isinstance(expected_fencing_token, bool)
        or not isinstance(expected_fencing_token, int)
        or expected_fencing_token < 0
    ):
        raise ForkHistoryError(
            "invalid_fencing_token",
            "expected_fencing_token must be a non-negative integer.",
        )

    db_path = root / MODEL_GIT_DB_RELATIVE
    if not db_path.exists():
        raise ForkHistoryError("store_missing", f"No model history store found for project '{project_id}'.")

    state_path, lock_path = _state_paths(root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with LocalFileLock(lock_path, timeout=10):
        state = _read_state_unlocked(state_path, project_id)
        current_token = int(state["fencing_token"])

        # Handle idempotent retry of the exact same fork command before fencing check
        # so network/UI retries carrying the original token replay deterministically.
        if idempotency_key is not None and idempotency_key in state["fork_replays"]:
            saved = state["fork_replays"][idempotency_key]
            expected_sig = {
                "checkpoint_id": ckpt_id,
                "new_branch_name": branch_name,
                "expected_fencing_token": expected_fencing_token,
                "create_draft": bool(create_draft),
            }
            if isinstance(saved, Mapping) and saved.get("signature") == expected_sig:
                response = dict(saved["response"])
                response["idempotent_replay"] = True
                response["serving_model_changed"] = False
                return response
            raise ForkHistoryError(
                "idempotency_conflict",
                f"Idempotency key '{idempotency_key}' was already used with a different request.",
            )

        if expected_fencing_token is not None and expected_fencing_token != current_token:
            raise ForkHistoryError(
                "stale_fencing_token",
                f"Stale fencing token (expected {expected_fencing_token}, current {current_token}); "
                "refusing late branch mutation.",
                details={
                    "expected_fencing_token": expected_fencing_token,
                    "current_fencing_token": current_token,
                },
            )

        with ModelGitStore(db_path) as store:
            try:
                fork_res = store.fork_branch(
                    project_id,
                    branch_name,
                    ckpt_id,
                    idempotency_key=idempotency_key,
                    create_draft=create_draft,
                    draft_name=draft_name,
                    draft_config_patch=draft_config_patch,
                    source_branch_name=source_branch_name,
                    expected_source_head_checkpoint_id=expected_source_head_checkpoint_id,
                )
            except ProjectScopeError as exc:
                raise ForkHistoryError("project_scope_violation", str(exc)) from exc
            except DuplicateBranchError as exc:
                raise ForkHistoryError("duplicate_branch", str(exc)) from exc
            except HeadConflictError as exc:
                raise ForkHistoryError("head_conflict", str(exc)) from exc
            except IdempotencyConflictError as exc:
                raise ForkHistoryError("idempotency_conflict", str(exc)) from exc
            except KeyError as exc:
                raise ForkHistoryError("checkpoint_not_found", str(exc)) from exc

        is_replay = bool(fork_res.get("idempotent_replay", False))
        new_token = current_token if is_replay else current_token + 1
        response = {
            "status": "forked",
            "action": "revert_and_fork_branch",
            "project_id": project_id,
            "branch_id": fork_res["branch_id"],
            "branch_name": fork_res["branch_name"],
            "forked_from_checkpoint_id": ckpt_id,
            "head_checkpoint_id": fork_res["head_checkpoint_id"],
            "draft_checkpoint_id": fork_res.get("draft_checkpoint_id"),
            "serving_model_changed": False,
            "serving_checkpoint_id": state["serving_checkpoint_id"],
            "fencing_token": new_token,
            "idempotent_replay": is_replay,
            "incremental_bytes_written": int(fork_res.get("incremental_bytes_written", 0)),
        }
        state["fencing_token"] = new_token
        state["updated_at"] = utc_now_iso()
        if idempotency_key is not None:
            state["fork_replays"][idempotency_key] = {
                "signature": {
                    "checkpoint_id": ckpt_id,
                    "new_branch_name": branch_name,
                    "expected_fencing_token": expected_fencing_token,
                    "create_draft": bool(create_draft),
                },
                "response": dict(response),
            }
        _write_state_unlocked(state_path, state)
        return response


def request_serve_milestone(
    workspace: str | Path,
    project_id: str,
    checkpoint_id: str,
    *,
    confirmed: bool = False,
    evidence_present: bool = False,
    model_swap_callback: Callable[[dict[str, Any]], Any] | None = None,
    comparison: Mapping[str, Any] | None = None,
    api_model_id: str = "local-serve",
    active_sha256: str | None = None,
    candidate_sha256: str | None = None,
    served_sha256_fn: Callable[[], str] | None = None,
    apply_swap_fn: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    """Explicitly promote a milestone to the serving model (separate from Fork).

    Fail-closed invariants:
    - If ``confirmed`` is not ``True``, returns ``status='cancelled'`` with zero swap.
    - If ``evidence_present`` is not ``True``, returns ``status='blocked'`` with
      ``SwapErrorCode.EVIDENCE_MISSING`` and zero swap.
    - Never triggers weight merging, GitHub pushes, or cross-project transfer.
    """
    root = _validate_project_workspace(workspace, project_id)
    db_path = root / MODEL_GIT_DB_RELATIVE
    if not db_path.exists():
        raise ForkHistoryError("store_missing", f"No model history store found for project '{project_id}'.")

    with ModelGitStore(db_path) as store:
        try:
            target_ckpt = store.get_checkpoint(project_id, checkpoint_id)
        except ProjectScopeError as exc:
            raise ForkHistoryError("project_scope_violation", str(exc)) from exc
        except KeyError as exc:
            raise ForkHistoryError("checkpoint_not_found", str(exc)) from exc

    state_path, lock_path = _state_paths(root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with LocalFileLock(lock_path, timeout=10):
        state = _read_state_unlocked(state_path, project_id)
        prev_serving = state["serving_checkpoint_id"]
        base_response: dict[str, Any] = {
            "action": "request_serve_milestone",
            "project_id": project_id,
            "checkpoint_id": checkpoint_id,
            "previous_serving_checkpoint_id": prev_serving,
            "serving_checkpoint_id": prev_serving,
            "serving_model_changed": False,
            "weight_merge_triggered": False,
            "github_push_triggered": False,
            "cross_project_transfer": False,
            "fencing_token": state["fencing_token"],
        }

        if confirmed is not True:
            return {
                **base_response,
                "status": "cancelled",
                "reason": SwapErrorCode.CONFIRMATION_REQUIRED.value,
                "message": "Serve request cancelled; active serving model was left unchanged.",
            }

        if evidence_present is not True:
            return {
                **base_response,
                "status": "blocked",
                "reason": SwapErrorCode.EVIDENCE_MISSING.value,
                "message": "Verified evaluation evidence is required before changing the served model.",
            }

        if prev_serving is not None and prev_serving == checkpoint_id:
            return {
                **base_response,
                "status": "blocked",
                "reason": SwapErrorCode.NO_DISTINCT_TARGET.value,
                "message": "Requested milestone is already the active serving model.",
            }

        swap_receipt: dict[str, Any] | None = None
        if served_sha256_fn is not None and active_sha256 and candidate_sha256:
            controller = ModelSwapController(api_model_id=api_model_id, active_sha256=active_sha256)
            try:
                swap_receipt = controller.swap(
                    candidate_sha256,
                    confirmed=True,
                    served_sha256_fn=served_sha256_fn,
                    candidate_artifact_ref=checkpoint_id,
                    comparison=comparison,
                    require_live_eval=comparison is not None,
                    apply_swap_fn=apply_swap_fn,
                )
            except SwapEvidenceError as exc:
                return {
                    **base_response,
                    "status": "blocked",
                    "reason": exc.reason_code.value,
                    "message": exc.message,
                }
            except StudioError as exc:
                return {
                    **base_response,
                    "status": "blocked",
                    "reason": SwapErrorCode.COMPARISON_REJECTED.value,
                    "message": exc.message,
                }
        elif comparison is not None:
            if not active_sha256 or not candidate_sha256:
                return {
                    **base_response,
                    "status": "blocked",
                    "reason": SwapErrorCode.INVALID_DIGEST.value,
                    "message": "active_sha256 and candidate_sha256 are required to verify swap comparison.",
                }
            try:
                _validate_swap_evidence(
                    active_sha256=active_sha256,
                    target_sha256=candidate_sha256,
                    comparison=comparison,
                    require_live_eval=True,
                    release_artifact_sha256=None,
                    aa_noise_band=None,
                )
            except StudioError as exc:
                return {
                    **base_response,
                    "status": "blocked",
                    "reason": SwapErrorCode.COMPARISON_REJECTED.value,
                    "message": exc.message,
                }

        if model_swap_callback is not None:
            try:
                callback_result = model_swap_callback(dict(target_ckpt))
            except Exception as exc:  # noqa: BLE001 — fail-closed boundary for serving adapter errors
                return {
                    **base_response,
                    "status": "failed",
                    "reason": SwapErrorCode.LOAD_FAILED.value,
                    "message": f"Serving model swap failed; previous serving model retained: {exc}",
                }
            if isinstance(callback_result, Mapping):
                swap_receipt = dict(callback_result)
        elif swap_receipt is None:
            return {
                **base_response,
                "status": "blocked",
                "reason": SwapErrorCode.LOAD_FAILED.value,
                "message": "No model swap executor configured; serving model was left unchanged.",
            }

        new_token = int(state["fencing_token"]) + 1
        state["fencing_token"] = new_token
        state["serving_checkpoint_id"] = checkpoint_id
        state["updated_at"] = utc_now_iso()
        _write_state_unlocked(state_path, state)

        result: dict[str, Any] = {
            **base_response,
            "status": "served",
            "serving_checkpoint_id": checkpoint_id,
            "serving_model_changed": True,
            "fencing_token": new_token,
        }
        if swap_receipt is not None:
            result["swap_receipt"] = swap_receipt
        return result


def check_fork_promotion(
    workspace: Path, project_id: str, checkpoint_id: str, *,
    active_sha256: str, fencing_token: int, confirmed: bool,
) -> dict[str, str]:
    """Prepare a native GGUF load. Only the Desktop owner can actually publish the worker."""
    import hashlib

    from .swap_evidence import SwapAuthorization, SwapMode, verify_swap_evidence_binding

    root = _validate_project_workspace(workspace, project_id)
    db = resolve_model_git_db_path(root)
    if confirmed is not True or not db.is_file() or get_fencing_token(root, project_id) != fencing_token:
        raise ForkHistoryError("approval_invalid", "Missing approval, project history or current revision.")
    with ModelGitStore(db) as store:
        checkpoint = store.get_checkpoint(project_id, checkpoint_id)
        if checkpoint["is_draft"] or not store.verify_checkpoint_integrity(project_id, checkpoint_id)["ok"]:
            raise ForkHistoryError("invalid_checkpoint", "Expected an intact, non-draft checkpoint.")
    ev = checkpoint.get("eval_evidence_ref") or {}
    scope = ev.get("verification_scope") or {}
    snapshot = ev.get("snapshot_id")
    candidate = (scope.get("versions") or {}).get("model_sha256")
    outputs = [out.get("sha256") for out in checkpoint["output_artifacts"]]
    if not checkpoint.get("adapter_ref"):
        outputs.append(checkpoint["base_model"].get("sha256"))
    if (
        not isinstance(snapshot, str) or not re.fullmatch("[0-9a-f]{64}", snapshot)
        or not candidate or candidate not in outputs or candidate == active_sha256
        or scope.get("method") != "paired_eval"
    ):
        raise ForkHistoryError("invalid_candidate", "Expected a verified GGUF snapshot and paired evaluation.")
    refs = scope.get("evidence_refs") or []
    if len(refs) != 1 or refs[0].get("kind") != "paired_eval_report":
        raise ForkHistoryError("missing_report", "A paired evaluation report is required.")
    ref = refs[0]
    path = root / ref["path"]
    reject_link_ancestors(path)
    if not path.resolve(strict=True).is_relative_to(root) or not path.is_file() or path.is_symlink():
        raise ForkHistoryError("invalid_report", "Report must be a regular project file.")
    with path.open("rb") as stream:
        raw = stream.read(_SAFE_STATE_MAX_BYTES + 1)
    digest = hashlib.sha256(raw).hexdigest()
    if len(raw) > _SAFE_STATE_MAX_BYTES or digest != ref.get("sha256"):
        raise ForkHistoryError("invalid_report", "Report changed or exceeds the size limit.")
    comparison = json.loads(raw)
    summary = comparison.get("summary") or {}
    graded = summary.get("holdout_graded")
    if type(graded) is not int or graded <= 0 or graded != summary.get("holdout_total") or graded != scope.get("sample_count"):
        raise ForkHistoryError("missing_samples", "Incomplete holdout evaluation.")
    _validate_swap_evidence(
        active_sha256=active_sha256, target_sha256=candidate, comparison=comparison,
        require_live_eval=True, release_artifact_sha256=candidate, aa_noise_band=None,
    )
    inputs = scope.get("inputs") or []
    if len(inputs) != 2 or {item.get("role") for item in inputs} != {"baseline", "candidate"}:
        raise ForkHistoryError("invalid_inputs", "Expected a baseline and a complete candidate model.")
    verify_swap_evidence_binding(
        api_model_id="local-serve", active_sha256=active_sha256, candidate_sha256=candidate,
        swap_mode=SwapMode.POLICY_GATED,
        authorization=SwapAuthorization(
            caller_id="desktop", role="human_operator", permissions=frozenset({"swap:promote"}),
            target_sha256=candidate, approved=confirmed,
        ),
        verification_scope=scope, comparison=comparison,
        artifact_hashes={item["path_or_id"]: active_sha256 if item["role"] == "baseline" else candidate
                         for item in inputs},
        evidence_hashes={ref["id"]: digest},
    )
    return {"project_id": project_id, "checkpoint_id": checkpoint_id,
            "snapshot_id": snapshot, "candidate_sha256": candidate}
