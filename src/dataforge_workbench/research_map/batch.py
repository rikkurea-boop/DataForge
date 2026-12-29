"""Multi-source Paper2Exec batch tracking inside one workspace/project.

Offline-only: reads files as bytes/text, never imports or executes source code,
rejects symlinks and `.secrets` paths, never overwrites single-paper projects,
and never merges distinct papers solely by matching title.
"""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..state.locks import LocalFileLock
from ..state.project_identity import inspect_project_identity
from ..studio.models import atomic_write_text
from .compatibility import invalidate_compatibility_for_item
from .ingest import ingest_paper_source
from .schema import workspace_path
from .store import RevisionConflictError

BATCH_SCHEMA_VERSION = "1.0"
_SAFE_ID_RE = re.compile(r"[\w-][\w.-]*")
_VALID_ATTACHMENT_KINDS = frozenset({"pdf", "code_repo", "appendix", "note", "other"})
_VALID_URL_SCHEMES = frozenset({"http", "https"})
_MAX_BATCH_SOURCES = 200
_MAX_HASH_FILE_BYTES = 128 * 1024 * 1024


def _now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _check_id(project_id: str) -> str:
    if (
        not isinstance(project_id, str)
        or not _SAFE_ID_RE.fullmatch(project_id)
        or ".." in project_id
    ):
        raise ValueError("Invalid project ID")
    return project_id


def _is_forbidden_path(path: Path) -> bool:
    parts = [p.lower() for p in path.parts]
    if ".secrets" in parts:
        return True
    try:
        resolved_parts = [p.lower() for p in path.resolve().parts]
    except OSError:
        return True
    return ".secrets" in resolved_parts


def _valid_http_url(raw: str) -> bool:
    try:
        parts = urlsplit(raw)
        host = parts.hostname or ""
        return (
            parts.scheme in _VALID_URL_SCHEMES
            and parts.username is None
            and parts.password is None
            and "." in host
            and parts.port != 0
            and not re.search(r"[\s\\]", raw)
        )
    except ValueError:
        return False


def _sha256_file(path: Path) -> str:
    h = sha256()
    total = 0
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            total += len(chunk)
            if total > _MAX_HASH_FILE_BYTES:
                raise ValueError("Source file exceeds 128 MiB limit")
            h.update(chunk)
    return h.hexdigest()


def _sha256_directory(root: Path) -> str:
    h = sha256()
    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(
            d for d in dirs if not d.startswith(".") and d != "node_modules"
        )
        for name in sorted(files):
            if name.startswith("."):
                continue
            entry = Path(directory) / name
            if entry.is_symlink() or not entry.is_file() or _is_forbidden_path(entry):
                continue
            rel = entry.relative_to(root).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\x00")
            h.update(_sha256_file(entry).encode("ascii"))
            h.update(b"\n")
    return h.hexdigest()


def _stable_item_id(project_id: str, source_key: str) -> str:
    return sha256(f"{project_id}:{source_key}".encode()).hexdigest()[:16]


def _normalize_title(title: str | None) -> str:
    if not title:
        return ""
    return re.sub(r"\s+", " ", title.strip()).lower()


def _batch_dir(workspace_root: Path) -> Path:
    root = Path(workspace_root).resolve()
    directory = root / "research_map" / "batches"
    if directory.parent.is_symlink() or directory.is_symlink():
        raise ValueError("Symlink in batch directory")
    return workspace_path(directory, root)


def _batch_path(workspace_root: Path, project_id: str, suffix: str = ".json") -> Path:
    pid = _check_id(project_id)
    root = Path(workspace_root).resolve()
    target = _batch_dir(root) / f"{pid}{suffix}"
    if target.is_symlink():
        raise ValueError("Symlink in batch file path")
    return workspace_path(target, root)


def _detect_dataforge_project_id(workspace_root: Path) -> str | None:
    try:
        info = inspect_project_identity(workspace_root)
    except (OSError, ValueError):
        return None
    if getattr(info, "status", None) in {"missing", "invalid"}:
        return None
    return getattr(info, "project_id", None)


def _empty_batch(project_id: str, dataforge_project_id: str | None) -> dict[str, Any]:
    return {
        "schema_version": BATCH_SCHEMA_VERSION,
        "project_id": project_id,
        "dataforge_project_id": dataforge_project_id,
        "revision": 0,
        "updated_at": _now_iso(),
        "items": [],
    }


def _summarize(batch: dict[str, Any]) -> dict[str, Any]:
    counts: dict[str, int] = {
        "total": 0,
        "ingested": 0,
        "pending_fetch": 0,
        "duplicate": 0,
        "unreadable": 0,
        "corrupt": 0,
        "skipped": 0,
        "failed": 0,
        "needs_review": 0,
    }
    for item in batch.get("items", []):
        counts["total"] += 1
        st = item.get("status")
        if st in counts:
            counts[st] += 1
        if item.get("group_status") == "needs_review":
            counts["needs_review"] += 1
    return {**batch, "summary": counts}


def _load_batch_unlocked(path: Path, project_id: str) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != BATCH_SCHEMA_VERSION
        or data.get("project_id") != project_id
        or not isinstance(data.get("items"), list)
    ):
        raise ValueError("Unsupported batch schema or mismatched project ID")
    return data


def _write_batch(path: Path, batch: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path,
        json.dumps(batch, ensure_ascii=False, allow_nan=False, indent=2),
    )


def _normalize_source_entry(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {"source": "", "kind": "invalid", "error": "Empty source"}
        if re.match(r"^https?://", stripped, re.IGNORECASE):
            return {"source": stripped, "kind": "url"}
        return {"source": stripped, "kind": "path"}
    if isinstance(raw, dict):
        if raw.get("kind") == "note" or ("text" in raw and not raw.get("path") and not raw.get("source")):
            return {
                "kind": "note",
                "source": str(raw.get("url") or raw.get("source") or raw.get("title") or "inline-note").strip(),
                "title": raw.get("title"),
                "text": raw.get("text", ""),
                "paper_id": raw.get("paper_id"),
                "attachments": raw.get("attachments") or [],
            }
        ref = str(raw.get("source") or raw.get("path") or raw.get("url") or "").strip()
        kind = str(raw.get("kind") or ("url" if re.match(r"^https?://", ref, re.IGNORECASE) else "path"))
        return {
            "kind": kind,
            "source": ref,
            "title": raw.get("title"),
            "text": raw.get("text"),
            "paper_id": raw.get("paper_id"),
            "attachments": raw.get("attachments") or [],
        }
    return {"source": "", "kind": "invalid", "error": f"Unsupported source entry type: {type(raw).__name__}"}


def _inspect_attachment(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        ref = raw.strip()
        kind = "other"
    elif isinstance(raw, dict):
        ref = str(raw.get("ref") or raw.get("path") or raw.get("url") or "").strip()
        kind = str(raw.get("kind") or "other")
    else:
        return {"kind": "other", "ref": "", "sha256": None, "status": "missing", "error": "Invalid attachment"}
    if kind not in _VALID_ATTACHMENT_KINDS:
        kind = "other"
    if not ref:
        return {"kind": kind, "ref": "", "sha256": None, "status": "missing", "error": "Empty attachment ref"}
    if re.match(r"^https?://", ref, re.IGNORECASE):
        if not _valid_http_url(ref):
            return {"kind": kind, "ref": ref, "sha256": None, "status": "unreadable", "error": "Invalid attachment URL"}
        return {"kind": kind, "ref": ref, "sha256": None, "status": "pending_fetch", "error": None}
    path = Path(ref)
    if _is_forbidden_path(path):
        return {"kind": kind, "ref": ref, "sha256": None, "status": "unreadable", "error": "Restricted path"}
    if path.is_symlink():
        return {"kind": kind, "ref": ref, "sha256": None, "status": "unreadable", "error": "Symlink rejected"}
    if not path.exists():
        return {"kind": kind, "ref": ref, "sha256": None, "status": "missing", "error": "Attachment not found"}
    try:
        digest = _sha256_directory(path) if path.is_dir() else _sha256_file(path)
    except (OSError, ValueError) as exc:
        return {"kind": kind, "ref": ref, "sha256": None, "status": "unreadable", "error": str(exc)}
    return {"kind": kind, "ref": str(path), "sha256": digest, "status": "ok", "error": None}


def _evaluate_source(project_id: str, entry: dict[str, Any]) -> dict[str, Any]:
    now = _now_iso()
    kind = entry.get("kind", "invalid")
    source_ref = str(entry.get("source") or "").strip()
    title = str(entry.get("title")).strip() if entry.get("title") else None
    attachments = [_inspect_attachment(a) for a in (entry.get("attachments") or [])]

    base: dict[str, Any] = {
        "source_ref": source_ref,
        "display_name": title or (Path(source_ref).name if source_ref and kind != "url" else source_ref) or "untitled",
        "title": title,
        "content_sha256": None,
        "attachments": attachments,
        "text_extracted": False,
        "warnings": [],
        "error": None,
        "source_kind": "local_file",
        "status": "failed",
        "checked_at": now,
    }

    if kind == "invalid" or not source_ref:
        base["error"] = entry.get("error") or "Missing or empty source"
        return base

    if kind == "url":
        base["source_kind"] = "url"
        base["display_name"] = title or source_ref
        if not _valid_http_url(source_ref):
            base["error"] = "Invalid HTTP/HTTPS URL"
            return base
        text = entry.get("text")
        if isinstance(text, str) and text.strip():
            rmap = ingest_paper_source(
                {"url": source_ref, "title": title, "text": text},
                project_id=f"{project_id}-check",
                title=title,
            )
            base["content_sha256"] = sha256(text.encode("utf-8")).hexdigest()
            base["text_extracted"] = bool(rmap.findings.get("text_extracted", True))
            base["warnings"] = list(rmap.findings.get("ingest_warnings") or [])
            base["status"] = "ingested" if base["text_extracted"] else "unreadable"
            return base
        base["status"] = "pending_fetch"
        base["warnings"] = [
            "External URL content has not been fetched offline; mark as pending_fetch rather than read."
        ]
        return base

    if kind == "note":
        base["source_kind"] = "note"
        text = entry.get("text")
        if not isinstance(text, str) or not text.strip():
            base["status"] = "unreadable"
            base["error"] = "Inline note text is empty"
            return base
        rmap = ingest_paper_source(
            {"url": source_ref if _valid_http_url(source_ref) else "", "title": title, "text": text},
            project_id=f"{project_id}-check",
            title=title,
        )
        base["content_sha256"] = sha256(text.encode("utf-8")).hexdigest()
        base["text_extracted"] = True
        base["status"] = "ingested"
        base["warnings"] = list(rmap.findings.get("ingest_warnings") or [])
        base["display_name"] = title or rmap.title or source_ref
        return base

    path = Path(source_ref)
    if _is_forbidden_path(path):
        base["status"] = "unreadable"
        base["error"] = "Restricted path (.secrets is forbidden)"
        return base
    if path.is_symlink():
        base["status"] = "unreadable"
        base["error"] = "Symlinks are forbidden in batch sources"
        return base
    if not path.exists():
        base["status"] = "failed"
        base["error"] = f"Source not found: {source_ref}"
        return base

    try:
        if path.is_dir():
            base["source_kind"] = "local_repo"
            digest = _sha256_directory(path)
            rmap = ingest_paper_source(
                title or path.name,
                project_id=f"{project_id}-check",
                repo_dir=path,
                title=title,
            )
            base["content_sha256"] = digest
            base["display_name"] = title or path.name
            base["title"] = title or rmap.title or path.name
            base["warnings"] = list(rmap.findings.get("ingest_warnings") or [])
            base["text_extracted"] = bool(rmap.findings.get("text_extracted", False))
            if rmap.findings.get("unreadable_files") and not base["text_extracted"]:
                base["status"] = "unreadable"
                base["error"] = "No readable text extracted from directory"
            elif base["text_extracted"]:
                base["status"] = "ingested"
            else:
                base["status"] = "unreadable"
                base["warnings"].append("No readable paper text was extracted from directory.")
            return base

        base["source_kind"] = "local_file"
        digest = _sha256_file(path)
        rmap = ingest_paper_source(
            str(path),
            project_id=f"{project_id}-check",
            title=title,
        )
        base["content_sha256"] = digest
        base["display_name"] = title or path.name
        base["title"] = title or (rmap.title if rmap.title != "Untitled" else path.stem)
        warnings = list(rmap.findings.get("ingest_warnings") or [])
        base["warnings"] = warnings
        unreadable = list(rmap.findings.get("unreadable_files") or [])
        text_extracted = bool(rmap.findings.get("text_extracted", False))
        base["text_extracted"] = text_extracted

        reasons = {u.get("reason", "") for u in unreadable}
        if any("corrupt" in r or "invalid_or_corrupt" in r for r in reasons):
            base["status"] = "corrupt"
            base["error"] = warnings[0] if warnings else "Corrupt or invalid file"
        elif not text_extracted:
            base["status"] = "unreadable"
            base["error"] = warnings[0] if warnings else "No readable text extracted"
        else:
            base["status"] = "ingested"
        return base
    except (OSError, ValueError, TypeError) as exc:
        base["status"] = "corrupt" if "pdf" in source_ref.lower() else "failed"
        base["error"] = str(exc)
        return base


def _merge_item(
    batch: dict[str, Any],
    project_id: str,
    evaluated: dict[str, Any],
    explicit_paper_id: str | None = None,
) -> tuple[dict[str, Any], str]:
    items: list[dict[str, Any]] = batch["items"]
    now = evaluated["checked_at"]
    ref_path = Path(evaluated["source_ref"]) if evaluated["source_ref"] else None
    source_key = (
        os.path.abspath(str(ref_path))
        if evaluated["source_kind"] in {"local_file", "local_repo"} and ref_path is not None and not ref_path.is_symlink()
        else evaluated["source_ref"]
    )
    item_id = _stable_item_id(project_id, source_key)
    digest = evaluated["content_sha256"]
    norm_title = _normalize_title(evaluated.get("title") or evaluated.get("display_name"))

    # 1. Existing entry for the exact same source_ref
    for existing in items:
        if existing["item_id"] == item_id:
            if digest is not None and existing.get("content_sha256") == digest and (
                existing.get("status") == evaluated["status"]
                or (existing.get("status") == "duplicate" and evaluated["status"] == "ingested")
            ):
                # Idempotent replay — no duplicate work, preserve attachments union
                existing_refs = {(a["kind"], a["ref"]) for a in existing.get("attachments", [])}
                for att in evaluated["attachments"]:
                    if (att["kind"], att["ref"]) not in existing_refs:
                        existing.setdefault("attachments", []).append(att)
                        existing_refs.add((att["kind"], att["ref"]))
                return existing, "unchanged"
            if digest is not None and existing.get("content_sha256") and existing.get("content_sha256") != digest:
                # Same filename/path updated with new content → bump version, keep history
                existing["version"] = int(existing.get("version", 1)) + 1
                existing.setdefault("revision_history", []).append(
                    {
                        "version": existing["version"],
                        "content_sha256": digest,
                        "recorded_at": now,
                        "source_ref": evaluated["source_ref"],
                    }
                )
                existing["content_sha256"] = digest
                action = "updated_version"
            else:
                action = "retried"
            for field in (
                "display_name",
                "title",
                "source_kind",
                "status",
                "text_extracted",
                "warnings",
                "error",
            ):
                existing[field] = evaluated[field]
            if evaluated["attachments"]:
                existing_refs = {(a["kind"], a["ref"]) for a in existing.get("attachments", [])}
                for att in evaluated["attachments"]:
                    if (att["kind"], att["ref"]) not in existing_refs:
                        existing.setdefault("attachments", []).append(att)
                        existing_refs.add((att["kind"], att["ref"]))
            existing["updated_at"] = now
            return existing, action

    # 2. Exact content duplicate under a different path/name
    duplicate_of = None
    if digest is not None:
        for existing in items:
            if existing.get("content_sha256") == digest and existing.get("status") != "duplicate":
                duplicate_of = existing["item_id"]
                break

    # 3. Same normalized title with different content → NEVER auto-merge!
    group_status = "standalone"
    group_note = None
    if not duplicate_of and norm_title:
        title_matches = [
            existing["item_id"]
            for existing in items
            if _normalize_title(existing.get("title") or existing.get("display_name")) == norm_title
            and existing.get("content_sha256") != digest
        ]
        if title_matches:
            group_status = "needs_review"
            group_note = (
                f"Shares title with {len(title_matches)} existing item(s) but has different content; "
                "not auto-merged by title alone."
            )

    paper_id = (
        explicit_paper_id.strip()
        if isinstance(explicit_paper_id, str) and _SAFE_ID_RE.fullmatch(explicit_paper_id.strip())
        else f"paper-{item_id[:8]}"
    )
    new_item: dict[str, Any] = {
        "item_id": item_id,
        "paper_id": paper_id,
        "source_kind": evaluated["source_kind"],
        "source_ref": evaluated["source_ref"],
        "display_name": evaluated["display_name"],
        "title": evaluated["title"],
        "content_sha256": digest,
        "version": 1,
        "revision_history": (
            [
                {
                    "version": 1,
                    "content_sha256": digest,
                    "recorded_at": now,
                    "source_ref": evaluated["source_ref"],
                }
            ]
            if digest
            else []
        ),
        "attachments": evaluated["attachments"],
        "group_status": "grouped" if evaluated["attachments"] and group_status == "standalone" else group_status,
        "group_note": group_note,
        "status": "duplicate" if duplicate_of else evaluated["status"],
        "duplicate_of": duplicate_of,
        "text_extracted": evaluated["text_extracted"],
        "warnings": list(evaluated["warnings"])
        + ([f"Exact content duplicate of item {duplicate_of}."] if duplicate_of else []),
        "error": evaluated["error"],
        "linked_research_project_id": None,
        "created_at": now,
        "updated_at": now,
    }
    items.append(new_item)
    return new_item, "duplicate" if duplicate_of else "added"


def ingest_batch_sources(
    workspace_root: Path | str,
    project_id: str,
    sources: list[Any],
    *,
    dataforge_project_id: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Ingest a batch of research sources into one project without dropping failures."""
    pid = _check_id(project_id)
    if not isinstance(sources, list):
        raise TypeError("sources must be a list")
    if len(sources) > _MAX_BATCH_SOURCES:
        raise ValueError(f"Batch exceeds maximum of {_MAX_BATCH_SOURCES} sources")

    root = Path(workspace_root).resolve()
    detected_df_pid = _detect_dataforge_project_id(root)
    if dataforge_project_id and detected_df_pid and dataforge_project_id != detected_df_pid:
        raise ValueError("Cross-project DataForge project_id mismatch")
    effective_df_pid = dataforge_project_id or detected_df_pid

    path = _batch_path(root, pid)
    lock_path = _batch_path(root, pid, ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    with LocalFileLock(lock_path, timeout=10):
        if path.exists():
            batch = _load_batch_unlocked(path, pid)
            existing_df_pid = batch.get("dataforge_project_id")
            if existing_df_pid and effective_df_pid and existing_df_pid != effective_df_pid:
                raise ValueError("Batch belongs to a different DataForge project")
            if existing_df_pid is None and effective_df_pid:
                batch["dataforge_project_id"] = effective_df_pid
        else:
            batch = _empty_batch(pid, effective_df_pid)

        if expected_revision is not None and batch["revision"] != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {batch['revision']}"
            )

        changed = False
        invalidated_items: list[tuple[str, int, str]] = []
        for raw in sources:
            entry = _normalize_source_entry(raw)
            evaluated = _evaluate_source(pid, entry)
            item, outcome = _merge_item(batch, pid, evaluated, entry.get("paper_id"))
            if outcome != "unchanged":
                changed = True
            if outcome == "updated_version" and item.get("content_sha256"):
                invalidated_items.append(
                    (item["item_id"], int(item["version"]), item["content_sha256"])
                )
            results.append(
                {
                    "item_id": item["item_id"],
                    "paper_id": item["paper_id"],
                    "display_name": item["display_name"],
                    "outcome": outcome,
                    "status": item["status"],
                    "version": item["version"],
                }
            )

        if changed or not path.exists():
            batch["revision"] = int(batch.get("revision", 0)) + 1
            batch["updated_at"] = _now_iso()
            _write_batch(path, batch)

    for inv_item_id, inv_ver, inv_sha in invalidated_items:
        invalidate_compatibility_for_item(
            root, pid, inv_item_id, new_version=inv_ver, new_sha256=inv_sha
        )

    return {**_summarize(batch), "results": results}


def list_batches(workspace_root: Path | str) -> dict[str, Any]:
    """List all batch manifests stored in this workspace."""
    root = Path(workspace_root).resolve()
    directory = _batch_dir(root)
    if not directory.exists():
        return {"batches": []}
    batches: list[dict[str, Any]] = []
    for entry in sorted(directory.glob("*.json")):
        if entry.is_symlink() or not entry.is_file():
            continue
        pid = entry.stem
        try:
            batch = _load_batch_unlocked(entry, pid)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        summarized = _summarize(batch)
        batches.append(
            {
                "project_id": pid,
                "dataforge_project_id": summarized.get("dataforge_project_id"),
                "revision": summarized["revision"],
                "updated_at": summarized["updated_at"],
                "summary": summarized["summary"],
            }
        )
    return {"batches": batches}


def get_batch(workspace_root: Path | str, project_id: str) -> dict[str, Any]:
    """Load one batch manifest with summary counts."""
    pid = _check_id(project_id)
    path = _batch_path(workspace_root, pid)
    if not path.exists():
        raise FileNotFoundError(f"Unknown batch project: {pid}")
    return _summarize(_load_batch_unlocked(path, pid))


def retry_batch_item(
    workspace_root: Path | str,
    project_id: str,
    item_id: str,
    *,
    source: Any = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Retry a single item in a batch without affecting or duplicating siblings."""
    pid = _check_id(project_id)
    if not isinstance(item_id, str) or not item_id.strip():
        raise ValueError("Invalid item_id")
    root = Path(workspace_root).resolve()
    path = _batch_path(root, pid)
    lock_path = _batch_path(root, pid, ".lock")
    with LocalFileLock(lock_path, timeout=10):
        batch = _load_batch_unlocked(path, pid)
        if expected_revision is not None and batch["revision"] != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {batch['revision']}"
            )
        target = next((item for item in batch["items"] if item["item_id"] == item_id), None)
        if target is None:
            raise KeyError(f"Unknown batch item: {item_id}")

        entry = (
            _normalize_source_entry(source)
            if source is not None
            else {
                "kind": "url" if target["source_kind"] == "url" else "path",
                "source": target["source_ref"],
                "title": target.get("title"),
                "attachments": target.get("attachments", []),
            }
        )
        evaluated = _evaluate_source(pid, entry)
        now = evaluated["checked_at"]
        old_digest = target.get("content_sha256")
        new_digest = evaluated["content_sha256"]
        if new_digest and old_digest and new_digest != old_digest:
            target["version"] = int(target.get("version", 1)) + 1
            target.setdefault("revision_history", []).append(
                {
                    "version": target["version"],
                    "content_sha256": new_digest,
                    "recorded_at": now,
                    "source_ref": evaluated["source_ref"],
                }
            )
        elif new_digest and not old_digest:
            target.setdefault("revision_history", []).append(
                {
                    "version": int(target.get("version", 1)),
                    "content_sha256": new_digest,
                    "recorded_at": now,
                    "source_ref": evaluated["source_ref"],
                }
            )
        for field in (
            "display_name",
            "title",
            "source_kind",
            "content_sha256",
            "status",
            "text_extracted",
            "warnings",
            "error",
        ):
            target[field] = evaluated[field]
        target["updated_at"] = now
        batch["revision"] = int(batch.get("revision", 0)) + 1
        batch["updated_at"] = now
        _write_batch(path, batch)
        inv_version = int(target.get("version", 1)) if new_digest and old_digest and new_digest != old_digest else None
        inv_sha = new_digest if inv_version is not None else None
    if inv_version is not None and inv_sha:
        invalidate_compatibility_for_item(
            root, pid, item_id, new_version=inv_version, new_sha256=inv_sha
        )
    return _summarize(batch)


def attach_batch_resource(
    workspace_root: Path | str,
    project_id: str,
    item_id: str,
    attachment: Any,
    *,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Explicitly attach a code repo, appendix, or note to one paper item."""
    pid = _check_id(project_id)
    root = Path(workspace_root).resolve()
    path = _batch_path(root, pid)
    lock_path = _batch_path(root, pid, ".lock")
    with LocalFileLock(lock_path, timeout=10):
        batch = _load_batch_unlocked(path, pid)
        if expected_revision is not None and batch["revision"] != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {batch['revision']}"
            )
        target = next((item for item in batch["items"] if item["item_id"] == item_id), None)
        if target is None:
            raise KeyError(f"Unknown batch item: {item_id}")
        inspected = _inspect_attachment(attachment)
        existing_refs = {(a["kind"], a["ref"]) for a in target.get("attachments", [])}
        if (inspected["kind"], inspected["ref"]) not in existing_refs:
            target.setdefault("attachments", []).append(inspected)
        if target.get("group_status") == "standalone":
            target["group_status"] = "grouped"
        target["updated_at"] = _now_iso()
        batch["revision"] = int(batch.get("revision", 0)) + 1
        batch["updated_at"] = target["updated_at"]
        _write_batch(path, batch)
    return _summarize(batch)
