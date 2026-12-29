"""On-demand Paper2Skill retrieval with SQLite FTS5 and progressive disclosure (DF-134).

Provides a pure-stdlib, locally scoped SQLite FTS5 skill index that enforces:
- Progressive disclosure: ``search_skills`` returns compact intro cards only,
  bounded deterministically to ``max_intro_tokens`` (default 500) using an
  explicit heuristic estimator (``approx_chars_div_4``). Full skill bodies are
  returned exclusively by ``fetch_skill``.
- Strict scoping and instant revocation: SQLite filters enforce project ownership
  and shared-library grant checks before rows leave the query layer.
  **Monotonic permission version policy:** a shared-library skill is accessible
  only when the caller holds a matching grant for ``(project_id, library_id)``
  with ``revoked=False`` and ``effective_permission_version >= skill.permission_version``.
  If any grant for the same ``(project_id, library_id)`` is marked revoked at a
  version greater than or equal to the highest active grant version, access is
  denied (fail-closed).
- Deterministic 10 / 1,000 / 10,000-skill benchmark harness reporting
  DataForge-supplied tokens only (``external_agent_cost="not_measured"``).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

from dataforge_workbench.security.paths import is_link_metadata, reject_link_ancestors
from dataforge_workbench.security.project_gate import verify_project_target

SkillScope = Literal["project", "shared_library"]

TOKEN_ESTIMATOR = "approx_chars_div_4"
DEFAULT_MAX_INTRO_TOKENS = 500
DEFAULT_SEARCH_LIMIT = 10
DEFAULT_BENCHMARK_SCALES: tuple[int, ...] = (10, 1000, 10000)
SKILL_INDEX_RELPATH = Path("research_map") / "skills" / "index.sqlite3"
EXTERNAL_AGENT_COST_NOT_MEASURED = "not_measured"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_QUERY_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_DESC_LINE_RE = re.compile(r"^description:\s*(.+)$", re.MULTILINE)
_MAX_QUERY_TOKENS = 32
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "with",
    }
)


class SkillAccessDeniedError(PermissionError):
    """Uniform fail-closed denial raised when a skill cannot be fetched.

    Uses a generic message and code so callers cannot probe whether a private
    ``skill_id`` exists in another project or has been revoked.
    """

    def __init__(self, skill_id: str, reason: str = "skill_not_accessible") -> None:
        self.code = "skill_access_denied"
        self.reason = reason
        self.skill_id = skill_id
        super().__init__(f"Skill '{skill_id}' is not accessible ({reason}).")


def estimate_tokens(text: str) -> int:
    """Estimate tokens using the explicit ``approx_chars_div_4`` heuristic.

    This is a deterministic upper-rounding character heuristic
    (``ceil(len(text) / 4)``), not an exact LLM tokenizer or billing count.
    """
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _validate_identifier(value: str, label: str) -> str:
    if (
        not isinstance(value, str)
        or not _SAFE_ID_RE.fullmatch(value)
        or ".." in value
        or ".secrets" in value.casefold()
    ):
        raise ValueError(f"Invalid {label} identifier")
    return value


def _sanitize_id(value: str, fallback: str = "skill") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value).strip()).strip(".-")
    cleaned = cleaned.replace("..", "-")
    if not cleaned or ".secrets" in cleaned.casefold():
        return fallback
    return cleaned[:128]


def _normalize_str_tuple(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in values:
        if not isinstance(raw, str):
            continue
        cleaned = " ".join(raw.split()).strip()
        if not cleaned or ".secrets" in cleaned.casefold():
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            out.append(cleaned)
    return tuple(out)


def _check_safe_db_path(path: Path) -> Path:
    candidate = path.absolute()
    if any(part == ".." or part.casefold() == ".secrets" for part in candidate.parts):
        raise ValueError("Unsafe skill index path")
    # Check existing ancestors and target for symlinks / reparse points.
    check_target = candidate
    while not check_target.exists() and not check_target.is_symlink():
        if check_target == check_target.parent:
            break
        check_target = check_target.parent
    reject_link_ancestors(check_target)
    if candidate.exists() or candidate.is_symlink():
        meta = candidate.lstat()
        if is_link_metadata(meta) or not candidate.is_file():
            raise ValueError("Skill index path must be a regular file")
    return candidate


@dataclass(frozen=True)
class SkillRecord:
    """Stored Paper2Skill entry in the local FTS5 skill index."""

    skill_id: str
    name: str
    summary: str
    body: str
    tags: tuple[str, ...] = ()
    triggers: tuple[str, ...] = ()
    scope: SkillScope = "project"
    owner_project_id: str | None = None
    library_id: str | None = None
    version: str = "1.0.0"
    source_bundle_id: str = ""
    permission_version: int = 1
    revoked: bool = False

    def __post_init__(self) -> None:
        _validate_identifier(self.skill_id, "skill_id")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Skill name must be a non-empty string")
        if not isinstance(self.summary, str):
            raise TypeError("Skill summary must be a string")
        if not isinstance(self.body, str):
            raise TypeError("Skill body must be a string")
        if self.scope not in ("project", "shared_library"):
            raise ValueError("scope must be 'project' or 'shared_library'")
        if self.scope == "project":
            if self.owner_project_id is None:
                raise ValueError("owner_project_id is required when scope == 'project'")
            _validate_identifier(self.owner_project_id, "owner_project_id")
            if self.library_id is not None:
                raise ValueError("library_id must be None when scope == 'project'")
        else:
            if self.library_id is None:
                raise ValueError("library_id is required when scope == 'shared_library'")
            _validate_identifier(self.library_id, "library_id")
            if self.owner_project_id is not None:
                raise ValueError("owner_project_id must be None when scope == 'shared_library'")
        if isinstance(self.permission_version, bool) or not isinstance(self.permission_version, int) or self.permission_version < 1:
            raise ValueError("permission_version must be an integer >= 1")
        if not isinstance(self.revoked, bool):
            raise TypeError("revoked must be a bool")
        object.__setattr__(self, "tags", _normalize_str_tuple(self.tags))
        object.__setattr__(self, "triggers", _normalize_str_tuple(self.triggers))


@dataclass(frozen=True)
class LibraryGrant:
    """Shared-library access grant scoped to a specific project.

    Monotonic semantics: a grant authorizes skills in ``library_id`` with
    ``skill.permission_version <= grant.permission_version`` while
    ``grant.revoked`` is ``False``.
    """

    library_id: str
    project_id: str
    permission_version: int = 1
    revoked: bool = False

    def __post_init__(self) -> None:
        _validate_identifier(self.library_id, "library_id")
        _validate_identifier(self.project_id, "project_id")
        if isinstance(self.permission_version, bool) or not isinstance(self.permission_version, int) or self.permission_version < 0:
            raise ValueError("permission_version must be an integer >= 0")
        if not isinstance(self.revoked, bool):
            raise TypeError("revoked must be a bool")


@dataclass(frozen=True)
class SkillIntro:
    """Compact progressive-disclosure card returned by ``search_skills``."""

    skill_id: str
    name: str
    summary: str
    scope: SkillScope
    version: str
    score: float
    intro_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "summary": self.summary,
            "scope": self.scope,
            "version": self.version,
            "score": round(self.score, 4),
            "intro_tokens": self.intro_tokens,
        }


@dataclass(frozen=True)
class SkillSearchResult:
    """Bounded progressive-disclosure search response."""

    query: str
    project_id: str
    results: tuple[SkillIntro, ...]
    total_intro_tokens: int
    max_intro_tokens: int
    truncated: bool
    total_matches: int = 0
    token_estimator: str = TOKEN_ESTIMATOR

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "project_id": self.project_id,
            "results": [item.to_dict() for item in self.results],
            "total_intro_tokens": self.total_intro_tokens,
            "max_intro_tokens": self.max_intro_tokens,
            "truncated": self.truncated,
            "total_matches": self.total_matches,
            "token_estimator": self.token_estimator,
        }


@dataclass(frozen=True)
class SkillDocument:
    """Full skill payload returned exclusively by ``fetch_skill``."""

    skill_id: str
    name: str
    summary: str
    body: str
    tags: tuple[str, ...]
    triggers: tuple[str, ...]
    scope: SkillScope
    owner_project_id: str | None
    library_id: str | None
    version: str
    source_bundle_id: str
    permission_version: int
    body_tokens: int
    token_estimator: str = TOKEN_ESTIMATOR


@dataclass(frozen=True)
class BenchmarkScaleResult:
    """Deterministic scale benchmark metrics for one corpus size."""

    scale: int
    index_build_ms: float
    avg_query_ms: float
    p95_query_ms: float
    recall_at_k: float
    avg_intro_tokens: float
    max_intro_tokens: int
    total_session_tokens: int
    query_count: int
    top_k: int
    intro_budget_tokens: int
    token_estimator: str = TOKEN_ESTIMATOR
    external_agent_cost: str = EXTERNAL_AGENT_COST_NOT_MEASURED

    def to_dict(self) -> dict[str, Any]:
        return {
            "scale": self.scale,
            "index_build_ms": round(self.index_build_ms, 3),
            "avg_query_ms": round(self.avg_query_ms, 3),
            "p95_query_ms": round(self.p95_query_ms, 3),
            "recall_at_k": round(self.recall_at_k, 4),
            "avg_intro_tokens": round(self.avg_intro_tokens, 2),
            "max_intro_tokens": self.max_intro_tokens,
            "total_session_tokens": self.total_session_tokens,
            "query_count": self.query_count,
            "top_k": self.top_k,
            "intro_budget_tokens": self.intro_budget_tokens,
            "token_estimator": self.token_estimator,
            "external_agent_cost": self.external_agent_cost,
        }


def _resolve_active_grants(
    project_id: str,
    grants: Sequence[LibraryGrant] | None,
) -> dict[str, int]:
    """Return ``{library_id: max_active_permission_version}`` for ``project_id``.

    Fail-closed revocation rule: if any grant for ``(project_id, library_id)``
    has ``revoked=True`` with ``permission_version >= highest_active_version``,
    that library is excluded completely.
    """
    if not grants:
        return {}
    highest_active: dict[str, int] = {}
    highest_revoked: dict[str, int] = {}
    for grant in grants:
        if grant.project_id != project_id:
            continue
        lib = grant.library_id
        if grant.revoked:
            prev = highest_revoked.get(lib)
            if prev is None or grant.permission_version > prev:
                highest_revoked[lib] = grant.permission_version
        else:
            prev = highest_active.get(lib)
            if prev is None or grant.permission_version > prev:
                highest_active[lib] = grant.permission_version
    resolved: dict[str, int] = {}
    for lib, active_ver in highest_active.items():
        revoked_ver = highest_revoked.get(lib)
        if revoked_ver is not None and revoked_ver >= active_ver:
            continue
        if active_ver >= 1:
            resolved[lib] = active_ver
    return resolved


def escape_fts5_query(query: str) -> str:
    """Convert raw user text into a safe FTS5 ``OR`` query string.

    Strips punctuation/syntax characters, caps term count, drops stopwords when
    content tokens exist, and double-quotes every token so operators like
    ``OR``, ``AND``, ``NOT``, ``NEAR``, ``-``, ``*``, and ``"`` are treated as
    plain literals. Returns ``""`` when no searchable tokens remain.
    """
    if not isinstance(query, str) or not query.strip():
        return ""
    raw_tokens = _QUERY_TOKEN_RE.findall(query.casefold())
    if not raw_tokens:
        return ""
    seen: set[str] = set()
    deduped: list[str] = []
    for tok in raw_tokens:
        if tok not in seen:
            seen.add(tok)
            deduped.append(tok)
    content = [tok for tok in deduped if tok not in _STOPWORDS]
    chosen = (content if content else deduped)[:_MAX_QUERY_TOKENS]
    return " OR ".join('"' + tok.replace('"', '""') + '"' for tok in chosen)


def _intro_payload_tokens(
    skill_id: str,
    name: str,
    summary: str,
    scope: SkillScope,
    version: str,
    score: float,
) -> int:
    payload = json.dumps(
        {
            "skill_id": skill_id,
            "name": name,
            "summary": summary,
            "scope": scope,
            "version": version,
            "score": round(score, 4),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return estimate_tokens(payload)


def _fit_single_intro(
    skill_id: str,
    name: str,
    summary: str,
    scope: SkillScope,
    version: str,
    score: float,
    budget: int,
) -> tuple[SkillIntro | None, bool]:
    """Fit the top-ranked card into ``budget`` by deterministically trimming summary."""
    tokens = _intro_payload_tokens(skill_id, name, summary, scope, version, score)
    if tokens <= budget:
        return SkillIntro(skill_id, name, summary, scope, version, score, tokens), False
    # Try shrinking summary with binary search for deterministic maximal prefix.
    if _intro_payload_tokens(skill_id, name, "", scope, version, score) > budget:
        return None, True
    lo, hi = 0, len(summary)
    best_summary = ""
    best_tokens = _intro_payload_tokens(skill_id, name, "", scope, version, score)
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = (summary[:mid].rstrip() + "…") if mid < len(summary) and mid > 0 else summary[:mid]
        cand_tokens = _intro_payload_tokens(skill_id, name, candidate, scope, version, score)
        if cand_tokens <= budget:
            best_summary = candidate
            best_tokens = cand_tokens
            lo = mid + 1
        else:
            hi = mid - 1
    return SkillIntro(skill_id, name, best_summary, scope, version, score, best_tokens), True


def _extract_frontmatter_description(skill_md: str) -> str:
    fm = _FRONTMATTER_RE.match(skill_md)
    if not fm:
        return ""
    desc_match = _DESC_LINE_RE.search(fm.group(1))
    if not desc_match:
        return ""
    raw = desc_match.group(1).strip()
    if raw.startswith('"') and raw.endswith('"'):
        try:
            decoded = json.loads(raw)
            if isinstance(decoded, str):
                return " ".join(decoded.split())
        except ValueError:
            pass
    return " ".join(raw.strip("'\"").split())


def skill_record_from_bundle(
    bundle: Mapping[str, str],
    *,
    scope: SkillScope = "project",
    owner_project_id: str | None = None,
    library_id: str | None = None,
    skill_id: str | None = None,
    tags: Sequence[str] = (),
    triggers: Sequence[str] = (),
    permission_version: int = 1,
    revoked: bool = False,
) -> SkillRecord:
    """Build a :class:`SkillRecord` directly from ``build_paper2skill_bundle`` output."""
    if not isinstance(bundle, Mapping):
        raise TypeError("Expected Paper2Skill bundle mapping")
    skill_md = bundle.get("SKILL.md")
    manifest_raw = bundle.get("paper2skill.manifest.json")
    if not isinstance(skill_md, str) or not skill_md.strip():
        raise ValueError("Paper2Skill bundle missing non-empty SKILL.md")
    if not isinstance(manifest_raw, str) or not manifest_raw.strip():
        raise ValueError("Paper2Skill bundle missing paper2skill.manifest.json")
    manifest = json.loads(manifest_raw)
    if not isinstance(manifest, dict):
        raise TypeError("paper2skill.manifest.json must decode to an object")

    manifest_pid = str(manifest.get("project_id") or "").strip()
    title = " ".join(str(manifest.get("title") or manifest_pid or "Paper2Skill").split())
    schema_version = str(manifest.get("schema_version") or "1.0").strip()
    revision = manifest.get("revision", 0)
    rev_int = int(revision) if isinstance(revision, (int, str)) and str(revision).isdigit() else 0
    profile = str(manifest.get("profile") or "").strip()

    resolved_owner = owner_project_id
    if scope == "project" and resolved_owner is None and manifest_pid:
        resolved_owner = _sanitize_id(manifest_pid, "project")
    resolved_skill_id = skill_id or _sanitize_id(
        f"paper2skill-{manifest_pid or title}-r{rev_int}",
        "paper2skill",
    )
    bundle_digest = hashlib.sha256(manifest_raw.encode("utf-8")).hexdigest()[:12]
    source_bundle_id = (
        f"{_sanitize_id(manifest_pid, 'bundle')}-r{rev_int}-{bundle_digest}"
        if manifest_pid
        else f"bundle-{bundle_digest}"
    )

    summary = _extract_frontmatter_description(skill_md)
    if not summary:
        summary = f"Paper2Skill distilled from {title}" + (f" ({profile})" if profile else "")

    derived_tags = list(tags) + ["paper2skill"]
    if profile:
        derived_tags.append(profile)
    for art in manifest.get("artifacts") or []:
        if isinstance(art, dict) and isinstance(art.get("artifact_id"), str):
            derived_tags.append(art["artifact_id"])

    derived_triggers = list(triggers) + [title]
    for cite in manifest.get("citations") or []:
        if isinstance(cite, dict):
            for field in ("title", "id"):
                val = cite.get(field)
                if isinstance(val, str) and val.strip():
                    derived_triggers.append(val)

    return SkillRecord(
        skill_id=resolved_skill_id,
        name=title,
        summary=summary,
        body=skill_md,
        tags=tuple(derived_tags),
        triggers=tuple(derived_triggers),
        scope=scope,
        owner_project_id=resolved_owner if scope == "project" else None,
        library_id=library_id if scope == "shared_library" else None,
        version=f"{schema_version}.r{rev_int}",
        source_bundle_id=source_bundle_id,
        permission_version=permission_version,
        revoked=revoked,
    )


class SkillIndex:
    """Local SQLite FTS5 store for Paper2Skill progressive-disclosure retrieval."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        workspace: str | Path | None = None,
        expected_project_id: str | None = None,
    ) -> None:
        if db_path is not None and workspace is not None:
            raise ValueError("Specify either db_path or workspace, not both.")
        self._workspace: Path | None = None
        self._bound_project_id: str | None = None
        self._db_target: str = ":memory:"

        if workspace is not None:
            ws = Path(workspace)
            if expected_project_id is not None:
                identity = verify_project_target(
                    ws,
                    expected_project_id=expected_project_id,
                    require_expected=True,
                    require_persisted_identity=True,
                )
                self._bound_project_id = identity.project_id
            else:
                reject_link_ancestors(ws)
            target = _check_safe_db_path(ws / SKILL_INDEX_RELPATH)
            target.parent.mkdir(parents=True, exist_ok=True)
            reject_link_ancestors(target.parent)
            self._workspace = ws
            self._db_target = str(target)
        elif db_path is not None and str(db_path) != ":memory:":
            target = _check_safe_db_path(Path(db_path))
            target.parent.mkdir(parents=True, exist_ok=True)
            reject_link_ancestors(target.parent)
            self._db_target = str(target)

        self._conn = sqlite3.connect(self._db_target)
        self._conn.row_factory = sqlite3.Row
        self._configure_and_init()

    def _configure_and_init(self) -> None:
        self._conn.execute("PRAGMA trusted_schema = OFF")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS skills (
                    rowid_id INTEGER PRIMARY KEY,
                    skill_id TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    body TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    triggers_json TEXT NOT NULL,
                    scope TEXT NOT NULL CHECK (scope IN ('project', 'shared_library')),
                    owner_project_id TEXT,
                    library_id TEXT,
                    version TEXT NOT NULL,
                    source_bundle_id TEXT NOT NULL,
                    permission_version INTEGER NOT NULL CHECK (permission_version >= 1),
                    revoked INTEGER NOT NULL CHECK (revoked IN (0, 1)) DEFAULT 0,
                    CHECK (
                        (scope = 'project' AND owner_project_id IS NOT NULL AND library_id IS NULL)
                        OR (scope = 'shared_library' AND library_id IS NOT NULL AND owner_project_id IS NULL)
                    )
                );
                CREATE INDEX IF NOT EXISTS idx_skills_project_scope
                    ON skills (scope, owner_project_id, revoked);
                CREATE INDEX IF NOT EXISTS idx_skills_library_scope
                    ON skills (scope, library_id, revoked, permission_version);
                CREATE VIRTUAL TABLE IF NOT EXISTS skills_fts USING fts5(
                    name,
                    summary,
                    tags_text,
                    triggers_text,
                    body,
                    tokenize='porter unicode61'
                );
                """
            )

    @property
    def db_path(self) -> str:
        return self._db_target

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _verify_access_workspace(self, project_id: str, workspace: str | Path | None) -> None:
        target_ws = workspace if workspace is not None else (
            self._workspace if self._bound_project_id is not None else None
        )
        if target_ws is not None:
            verify_project_target(
                target_ws,
                expected_project_id=project_id,
                require_expected=True,
                require_persisted_identity=True,
            )

    def upsert_skill(self, record: SkillRecord) -> None:
        """Insert or replace a single :class:`SkillRecord` and keep FTS5 in sync."""
        self.bulk_upsert_skills((record,))

    def bulk_upsert_skills(self, records: Iterable[SkillRecord]) -> int:
        """Insert or replace multiple skills inside a single SQLite transaction."""
        batch = list(records)
        if not batch:
            return 0
        # Deduplicate inside the batch (last write wins per skill_id).
        dedup: dict[str, SkillRecord] = {rec.skill_id: rec for rec in batch}
        unique_records = list(dedup.values())

        with self._conn:
            cur = self._conn.execute("SELECT COALESCE(MAX(rowid_id), 0) FROM skills")
            next_rowid = int(cur.fetchone()[0]) + 1

            # Remove any existing rows for colliding skill_ids to keep rowid alignment exact.
            existing_ids: list[tuple[str]] = [(rec.skill_id,) for rec in unique_records]
            old_rowids: list[int] = []
            for start in range(0, len(existing_ids), 500):
                chunk = [item[0] for item in existing_ids[start : start + 500]]
                placeholders = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"SELECT rowid_id FROM skills WHERE skill_id IN ({placeholders})",
                    chunk,
                ).fetchall()
                old_rowids.extend(int(r[0]) for r in rows)
            if old_rowids:
                self._conn.executemany(
                    "DELETE FROM skills_fts WHERE rowid = ?",
                    [(rid,) for rid in old_rowids],
                )
                self._conn.executemany(
                    "DELETE FROM skills WHERE rowid_id = ?",
                    [(rid,) for rid in old_rowids],
                )

            meta_rows: list[tuple[Any, ...]] = []
            fts_rows: list[tuple[Any, ...]] = []
            for offset, rec in enumerate(unique_records):
                rid = next_rowid + offset
                meta_rows.append(
                    (
                        rid,
                        rec.skill_id,
                        rec.name,
                        rec.summary,
                        rec.body,
                        json.dumps(list(rec.tags), ensure_ascii=False),
                        json.dumps(list(rec.triggers), ensure_ascii=False),
                        rec.scope,
                        rec.owner_project_id,
                        rec.library_id,
                        rec.version,
                        rec.source_bundle_id,
                        rec.permission_version,
                        1 if rec.revoked else 0,
                    )
                )
                fts_rows.append(
                    (
                        rid,
                        rec.name,
                        rec.summary,
                        " ".join(rec.tags),
                        " ".join(rec.triggers),
                        rec.body,
                    )
                )

            self._conn.executemany(
                """
                INSERT INTO skills (
                    rowid_id, skill_id, name, summary, body,
                    tags_json, triggers_json, scope, owner_project_id, library_id,
                    version, source_bundle_id, permission_version, revoked
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                meta_rows,
            )
            self._conn.executemany(
                """
                INSERT INTO skills_fts (rowid, name, summary, tags_text, triggers_text, body)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                fts_rows,
            )
        return len(unique_records)

    def ingest_paper2skill_bundle(
        self,
        bundle: Mapping[str, str],
        *,
        scope: SkillScope = "project",
        owner_project_id: str | None = None,
        library_id: str | None = None,
        skill_id: str | None = None,
        tags: Sequence[str] = (),
        triggers: Sequence[str] = (),
        permission_version: int = 1,
        revoked: bool = False,
    ) -> SkillRecord:
        """Convert a ``build_paper2skill_bundle`` mapping into a skill and index it."""
        record = skill_record_from_bundle(
            bundle,
            scope=scope,
            owner_project_id=owner_project_id,
            library_id=library_id,
            skill_id=skill_id,
            tags=tags,
            triggers=triggers,
            permission_version=permission_version,
            revoked=revoked,
        )
        self.upsert_skill(record)
        return record

    def revoke_skill(self, skill_id: str, *, bump_permission_version: bool = False) -> bool:
        """Immediately revoke a skill so it disappears from search and fetch."""
        _validate_identifier(skill_id, "skill_id")
        with self._conn:
            if bump_permission_version:
                cur = self._conn.execute(
                    """
                    UPDATE skills
                    SET revoked = 1, permission_version = permission_version + 1
                    WHERE skill_id = ?
                    """,
                    (skill_id,),
                )
            else:
                cur = self._conn.execute(
                    "UPDATE skills SET revoked = 1 WHERE skill_id = ?",
                    (skill_id,),
                )
        return cur.rowcount > 0

    def set_skill_permission_version(self, skill_id: str, permission_version: int) -> bool:
        """Update a skill's minimum required ``permission_version`` monotonically."""
        _validate_identifier(skill_id, "skill_id")
        if isinstance(permission_version, bool) or not isinstance(permission_version, int) or permission_version < 1:
            raise ValueError("permission_version must be an integer >= 1")
        with self._conn:
            cur = self._conn.execute(
                "UPDATE skills SET permission_version = ? WHERE skill_id = ?",
                (permission_version, skill_id),
            )
        return cur.rowcount > 0

    def count_skills(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM skills").fetchone()
        return int(row[0])

    def _scope_clause(
        self,
        project_id: str,
        active_grants: Mapping[str, int],
    ) -> tuple[str, list[Any]]:
        parts = ["(s.scope = 'project' AND s.owner_project_id = ?)"]
        params: list[Any] = [project_id]
        for lib_id, max_perm in sorted(active_grants.items()):
            parts.append(
                "(s.scope = 'shared_library' AND s.library_id = ? AND s.permission_version <= ?)"
            )
            params.extend([lib_id, max_perm])
        return "(" + " OR ".join(parts) + ")", params

    def search_skills(
        self,
        query: str,
        *,
        project_id: str,
        grants: Sequence[LibraryGrant] | None = None,
        limit: int = DEFAULT_SEARCH_LIMIT,
        max_intro_tokens: int = DEFAULT_MAX_INTRO_TOKENS,
        workspace: str | Path | None = None,
    ) -> SkillSearchResult:
        """Search authorized skills and return compact intro cards within budget.

        Never selects or returns full skill bodies.
        """
        _validate_identifier(project_id, "project_id")
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if max_intro_tokens < 1:
            raise ValueError("max_intro_tokens must be >= 1")
        self._verify_access_workspace(project_id, workspace)

        fts_query = escape_fts5_query(query)
        if not fts_query:
            return SkillSearchResult(
                query=query,
                project_id=project_id,
                results=(),
                total_intro_tokens=0,
                max_intro_tokens=max_intro_tokens,
                truncated=False,
                total_matches=0,
            )

        active_grants = _resolve_active_grants(project_id, grants)
        scope_sql, scope_params = self._scope_clause(project_id, active_grants)
        # Note: s.body is intentionally excluded from the SELECT projection.
        select_sql = f"""
            SELECT
                s.skill_id,
                s.name,
                s.summary,
                s.scope,
                s.version,
                -bm25(skills_fts, 4.0, 3.0, 2.5, 2.5, 1.0) AS rank_score
            FROM skills_fts
            JOIN skills AS s ON s.rowid_id = skills_fts.rowid
            WHERE skills_fts MATCH ?
              AND s.revoked = 0
              AND {scope_sql}
            ORDER BY rank_score DESC, s.skill_id ASC
            LIMIT ?
        """
        count_sql = f"""
            SELECT COUNT(*)
            FROM skills_fts
            JOIN skills AS s ON s.rowid_id = skills_fts.rowid
            WHERE skills_fts MATCH ?
              AND s.revoked = 0
              AND {scope_sql}
        """
        rows = self._conn.execute(
            select_sql,
            [fts_query, *scope_params, limit],
        ).fetchall()
        total_matches = int(
            self._conn.execute(count_sql, [fts_query, *scope_params]).fetchone()[0]
        )

        selected: list[SkillIntro] = []
        used_tokens = 0
        truncated = total_matches > len(rows)

        for row in rows:
            sid = str(row["skill_id"])
            name = str(row["name"])
            summary = str(row["summary"])
            scope: SkillScope = "project" if row["scope"] == "project" else "shared_library"
            version = str(row["version"])
            score = float(row["rank_score"])

            if not selected:
                card, clipped = _fit_single_intro(
                    sid, name, summary, scope, version, score, max_intro_tokens
                )
                if card is None:
                    truncated = True
                    break
                selected.append(card)
                used_tokens += card.intro_tokens
                if clipped:
                    truncated = True
            else:
                card_tokens = _intro_payload_tokens(sid, name, summary, scope, version, score)
                if used_tokens + card_tokens > max_intro_tokens:
                    truncated = True
                    break
                selected.append(
                    SkillIntro(
                        skill_id=sid,
                        name=name,
                        summary=summary,
                        scope=scope,
                        version=version,
                        score=score,
                        intro_tokens=card_tokens,
                    )
                )
                used_tokens += card_tokens

        return SkillSearchResult(
            query=query,
            project_id=project_id,
            results=tuple(selected),
            total_intro_tokens=used_tokens,
            max_intro_tokens=max_intro_tokens,
            truncated=truncated,
            total_matches=total_matches,
        )

    def fetch_skill(
        self,
        skill_id: str,
        *,
        project_id: str,
        grants: Sequence[LibraryGrant] | None = None,
        workspace: str | Path | None = None,
    ) -> SkillDocument:
        """Fetch the full body of a single authorized, non-revoked skill."""
        _validate_identifier(skill_id, "skill_id")
        _validate_identifier(project_id, "project_id")
        self._verify_access_workspace(project_id, workspace)

        active_grants = _resolve_active_grants(project_id, grants)
        scope_sql, scope_params = self._scope_clause(project_id, active_grants)
        row = self._conn.execute(
            f"""
            SELECT
                s.skill_id,
                s.name,
                s.summary,
                s.body,
                s.tags_json,
                s.triggers_json,
                s.scope,
                s.owner_project_id,
                s.library_id,
                s.version,
                s.source_bundle_id,
                s.permission_version
            FROM skills AS s
            WHERE s.skill_id = ?
              AND s.revoked = 0
              AND {scope_sql}
            LIMIT 1
            """,
            [skill_id, *scope_params],
        ).fetchone()
        if row is None:
            raise SkillAccessDeniedError(skill_id)
        body = str(row["body"])
        return SkillDocument(
            skill_id=str(row["skill_id"]),
            name=str(row["name"]),
            summary=str(row["summary"]),
            body=body,
            tags=tuple(json.loads(str(row["tags_json"]))),
            triggers=tuple(json.loads(str(row["triggers_json"]))),
            scope="project" if row["scope"] == "project" else "shared_library",
            owner_project_id=str(row["owner_project_id"]) if row["owner_project_id"] is not None else None,
            library_id=str(row["library_id"]) if row["library_id"] is not None else None,
            version=str(row["version"]),
            source_bundle_id=str(row["source_bundle_id"]),
            permission_version=int(row["permission_version"]),
            body_tokens=estimate_tokens(body),
        )


_BENCHMARK_TARGETS: tuple[dict[str, Any], ...] = (
    {
        "skill_id": "p2s-lora-rslora-scaling",
        "name": "Rank-Stabilized LoRA Scaling",
        "summary": "Replace alpha/r scaling with alpha/sqrt(r) to preserve gradient variance across large adapter ranks.",
        "tags": ("lora", "rslora", "adapter", "scaling"),
        "triggers": ("rank stabilized lora", "high rank adapter instability"),
        "scope": "project",
        "query": "rank stabilized lora alpha sqrt scaling gradient",
        "topic": "rsLoRA scaling factor invariance under rank doubling",
    },
    {
        "skill_id": "p2s-rope-ntk-context",
        "name": "NTK-Aware RoPE Context Extension",
        "summary": "Scale rotary base theta frequency non-linearly to extend sequence length without losing local resolution.",
        "tags": ("rope", "ntk", "context-extension", "rotary"),
        "triggers": ("long context rotary scaling", "rope base theta"),
        "scope": "shared_library",
        "query": "ntk aware rope rotary base frequency context extension",
        "topic": "NTK-aware rotary embedding base scaling law",
    },
    {
        "skill_id": "p2s-flash-online-softmax",
        "name": "FlashAttention Online Softmax Tiling",
        "summary": "Fuse tiled QK dot products with running max and logsumexp rescaling to avoid materializing N x N matrices.",
        "tags": ("flashattention", "softmax", "tiling", "sram"),
        "triggers": ("online softmax memory tiling", "fused attention kernel"),
        "scope": "project",
        "query": "online softmax tiling fused attention logsumexp",
        "topic": "exact online softmax running max accumulator",
    },
    {
        "skill_id": "p2s-dpo-beta-kl",
        "name": "DPO Beta KL Calibration",
        "summary": "Tune preference loss temperature beta against reference policy log-ratio drift to prevent reward overoptimization.",
        "tags": ("dpo", "preference", "beta", "kl-divergence"),
        "triggers": ("dpo log ratio margin", "reference policy kl calibration"),
        "scope": "shared_library",
        "query": "dpo preference beta reference log ratio kl drift",
        "topic": "implicit reward margin calibration in direct preference optimization",
    },
    {
        "skill_id": "p2s-qlora-nf4-double",
        "name": "QLoRA NF4 Double Quantization",
        "summary": "Store base weights in 4-bit NormalFloat bins and quantize the blockwise scaling constants to FP8.",
        "tags": ("qlora", "nf4", "quantization", "double-quant"),
        "triggers": ("normalfloat 4bit quantization", "fp8 scaling constants"),
        "scope": "project",
        "query": "qlora nf4 normalfloat double quantization fp8 constants",
        "topic": "information-theoretically optimal NormalFloat quantile buckets",
    },
    {
        "skill_id": "p2s-lisa-layerwise-sampling",
        "name": "LISA Layerwise Importance Sampling",
        "summary": "Freeze most transformer layers each step while sampling active intermediate blocks alongside embeddings and lm_head.",
        "tags": ("lisa", "layerwise", "memory", "fine-tuning"),
        "triggers": ("importance sampling middle layers", "low memory full tuning"),
        "scope": "shared_library",
        "query": "lisa layerwise importance sampling active intermediate blocks",
        "topic": "skewed layer gradient norm sampling schedule",
    },
    {
        "skill_id": "p2s-speculative-rejection",
        "name": "Speculative Decoding Rejection Sampling",
        "summary": "Verify draft tokens in parallel and resample from max(0, p - q) to preserve the exact target distribution.",
        "tags": ("speculative-decoding", "draft", "rejection-sampling"),
        "triggers": ("lossless draft verification", "residual distribution resampling"),
        "scope": "project",
        "query": "speculative decoding draft rejection sampling residual distribution",
        "topic": "unbiased acceptance probability min(1, p/q)",
    },
    {
        "skill_id": "p2s-adamw-decoupled-decay",
        "name": "Decoupled Weight Decay with Cosine Warmup",
        "summary": "Apply weight decay directly to weights outside adaptive moment scaling while annealing learning rate via cosine decay.",
        "tags": ("adamw", "weight-decay", "cosine", "warmup"),
        "triggers": ("decoupled decay schedule", "cosine lr warmup"),
        "scope": "shared_library",
        "query": "adamw decoupled weight decay cosine warmup schedule",
        "topic": "separating L2 penalty from adaptive second-moment preconditioner",
    },
    {
        "skill_id": "p2s-steering-actadd",
        "name": "Contrastive Steering Vector Extraction",
        "summary": "Compute mean-difference activation directions on paired prompts and inject scaled hooks at residual stream layers.",
        "tags": ("steering", "activation", "contrastive", "interpretability"),
        "triggers": ("residual stream steering hook", "mean difference direction"),
        "scope": "project",
        "query": "contrastive steering vector activation mean difference residual hook",
        "topic": "norm-bounded linear steering intervention stability",
    },
    {
        "skill_id": "p2s-formal-proof-receipt",
        "name": "Formal Proof Receipt Obligation Binding",
        "summary": "Bind broker-signed SMT or Lean theorem receipts to exact source SHA-256 digests and numeric domain assumptions.",
        "tags": ("formal-verification", "receipt", "lean4", "smt"),
        "triggers": ("proof obligation receipt binding", "theorem digest check"),
        "scope": "shared_library",
        "query": "formal proof receipt obligation sha256 lean4 smt binding",
        "topic": "fail-closed digest pinning between claim and proof artifact",
    },
)

_DISTRACTOR_DOMAINS = (
    "vision-transformer",
    "tabular-gbdt",
    "audio-conformer",
    "graph-mpnn",
    "retrieval-bm25",
    "speech-ctc",
    "diffusion-ddim",
    "reinforce-baseline",
    "token-bpe",
    "kalman-filter",
)
_DISTRACTOR_ACTIONS = (
    "normalization",
    "pruning",
    "distillation",
    "checkpointing",
    "clipping",
    "regularization",
    "bucketing",
    "curriculum",
    "augmentation",
    "caching",
)


def _build_benchmark_body(title: str, topic: str, idx: int) -> str:
    sections = [
        f"# Paper2Skill: {title}",
        "",
        "## Overview",
        f"Operational distillation for {topic} (entry #{idx}).",
        "",
        "## Procedure",
        "1. Verify input shapes, dtype precision, and seed determinism before modifying tensors.",
        "2. Apply the equation parameters recorded in the project manifest without inferring missing constants.",
        "3. Validate outputs against an exact reference oracle across boundary regimes and edge cases.",
        "4. Record fresh verification evidence and hash-pinned receipts before claiming completion.",
        "",
        "## Diagnostics & Failure Modes",
        "- Monitor gradient norm spikes, numerical overflow in half precision, and distribution shift across batches.",
        "- Confirm hyperparameters match the cited paper errata and flag any repository discrepancies explicitly.",
        "- Isolate sandbox execution and avoid persisting unverified checkpoints over baseline artifacts.",
    ]
    padding = (
        f"\nNote {idx}: Deterministic benchmark payload line for measuring full-body "
        "progressive-disclosure fetch tokens under constant intro budget."
    )
    body = "\n".join(sections)
    while len(body) < 1600:
        body += padding
    return body


def _generate_benchmark_corpus(
    scale: int,
    *,
    project_id: str,
    library_id: str,
) -> tuple[list[SkillRecord], list[tuple[str, str]]]:
    if scale < 1:
        raise ValueError("benchmark scale must be >= 1")
    target_count = min(scale, len(_BENCHMARK_TARGETS))
    records: list[SkillRecord] = []
    queries: list[tuple[str, str]] = []

    for idx in range(target_count):
        spec = _BENCHMARK_TARGETS[idx]
        scope: SkillScope = spec["scope"]
        records.append(
            SkillRecord(
                skill_id=spec["skill_id"],
                name=spec["name"],
                summary=spec["summary"],
                body=_build_benchmark_body(spec["name"], spec["topic"], idx),
                tags=spec["tags"],
                triggers=spec["triggers"],
                scope=scope,
                owner_project_id=project_id if scope == "project" else None,
                library_id=library_id if scope == "shared_library" else None,
                version="1.0.0",
                source_bundle_id=f"bench-target-{idx}",
                permission_version=1,
                revoked=False,
            )
        )
        queries.append((spec["query"], spec["skill_id"]))

    for idx in range(target_count, scale):
        dom = _DISTRACTOR_DOMAINS[idx % len(_DISTRACTOR_DOMAINS)]
        act = _DISTRACTOR_ACTIONS[(idx // len(_DISTRACTOR_DOMAINS)) % len(_DISTRACTOR_ACTIONS)]
        variant = idx // (len(_DISTRACTOR_DOMAINS) * len(_DISTRACTOR_ACTIONS))
        is_private_other = (idx % 10) == 9
        is_revoked = (idx % 25) == 24
        if is_private_other:
            scope = "project"
            owner: str | None = "bench-other-project"
            lib: str | None = None
        elif (idx % 2) == 0:
            scope = "project"
            owner = project_id
            lib = None
        else:
            scope = "shared_library"
            owner = None
            lib = library_id
        name = f"Distractor {dom.title()} {act.title()} V{variant}-{idx}"
        summary = (
            f"Background recipe for {dom} {act} pipeline variant {variant} "
            f"covering shard layout, evaluation cadence, and tensor diagnostics."
        )
        records.append(
            SkillRecord(
                skill_id=f"distractor-{idx:05d}",
                name=name,
                summary=summary,
                body=_build_benchmark_body(name, f"{dom} {act} variant {variant}", idx),
                tags=(dom, act, f"variant-{variant}"),
                triggers=(f"{dom} {act} helper", f"batch {variant} {act}"),
                scope=scope,
                owner_project_id=owner,
                library_id=lib,
                version="1.0.0",
                source_bundle_id=f"bench-dist-{idx}",
                permission_version=1,
                revoked=is_revoked,
            )
        )
    return records, queries


def _nearest_rank_p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[idx]


def benchmark_skill_retrieval(
    scales: Sequence[int] = DEFAULT_BENCHMARK_SCALES,
    *,
    top_k: int = 5,
    max_intro_tokens: int = DEFAULT_MAX_INTRO_TOKENS,
    project_id: str = "bench-project",
    library_id: str = "bench-shared-lib",
) -> tuple[BenchmarkScaleResult, ...]:
    """Run deterministic retrieval benchmarks across corpus sizes.

    Uses identical ground-truth queries at every scale and measures DataForge-
    supplied tokens only (intro cards + fetched target/top body). External
    agent reasoning/prompt costs are explicitly reported as ``"not_measured"``.
    """
    grants = (
        LibraryGrant(
            library_id=library_id,
            project_id=project_id,
            permission_version=1,
            revoked=False,
        ),
    )
    results: list[BenchmarkScaleResult] = []
    for scale in scales:
        records, queries = _generate_benchmark_corpus(
            scale, project_id=project_id, library_id=library_id
        )
        with SkillIndex() as index:
            build_start = time.perf_counter()
            index.bulk_upsert_skills(records)
            build_ms = (time.perf_counter() - build_start) * 1000.0

            latencies_ms: list[float] = []
            intro_token_counts: list[int] = []
            hits = 0
            total_session_tokens = 0

            for query_text, expected_id in queries:
                q_start = time.perf_counter()
                res = index.search_skills(
                    query_text,
                    project_id=project_id,
                    grants=grants,
                    limit=top_k,
                    max_intro_tokens=max_intro_tokens,
                )
                latencies_ms.append((time.perf_counter() - q_start) * 1000.0)
                intro_token_counts.append(res.total_intro_tokens)
                total_session_tokens += res.total_intro_tokens

                returned_ids = [item.skill_id for item in res.results]
                if expected_id in returned_ids:
                    hits += 1
                    selected_id = expected_id
                elif returned_ids:
                    selected_id = returned_ids[0]
                else:
                    selected_id = None
                if selected_id is not None:
                    doc = index.fetch_skill(selected_id, project_id=project_id, grants=grants)
                    total_session_tokens += doc.body_tokens

            q_count = len(queries)
            results.append(
                BenchmarkScaleResult(
                    scale=scale,
                    index_build_ms=build_ms,
                    avg_query_ms=(sum(latencies_ms) / q_count) if q_count else 0.0,
                    p95_query_ms=_nearest_rank_p95(latencies_ms),
                    recall_at_k=(hits / q_count) if q_count else 0.0,
                    avg_intro_tokens=(sum(intro_token_counts) / q_count) if q_count else 0.0,
                    max_intro_tokens=max(intro_token_counts) if intro_token_counts else 0,
                    total_session_tokens=total_session_tokens,
                    query_count=q_count,
                    top_k=top_k,
                    intro_budget_tokens=max_intro_tokens,
                    token_estimator=TOKEN_ESTIMATOR,
                    external_agent_cost=EXTERNAL_AGENT_COST_NOT_MEASURED,
                )
            )
    return tuple(results)
