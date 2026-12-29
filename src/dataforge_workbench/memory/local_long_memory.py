"""Local Long-Memory v1 built strictly from open prior-art techniques.

Design components (pure Python stdlib, zero AGPL/GPL dependencies):
1. Hot tier: bounded verbatim recent-turn window + deterministic rolling
   extractive/structured summary within a strict character budget.
2. Cold tier: local SQLite FTS5 (BM25) index over older turns with exact
   code/JSON token preservation and Vietnamese diacritic-aware + ASCII-folded
   indexing, plus a pure-Python BM25 fallback if SQLite was compiled without FTS5.
   All reads, summaries, and recalls are strictly scoped by ``(project_id, session_id)``.
3. Runtime descriptors: validated ``llama-server`` KV cache quantization flags
   (``f16``, ``q8_0``, ``q4_0``) with explicit ``requested`` vs ``effective``
   separation so unprobed runtimes never claim GPU savings or active quantization.
4. Benchmark harness: reproducible offline CPU retrieval/context comparison of
   ``full_kv``, ``sliding_window``, and ``hybrid_memory`` with per-task breakdowns
   and explicit ``not_measured`` markers for real LLM/GPU metrics.

This module intentionally uses only standard open prior-art information retrieval
and context-tiering methods. It does not implement or depend on any proprietary
or patent-pending KV/attention compression mechanism.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from dataforge_workbench.security.secrets import redact_secret_text
from dataforge_workbench.studio.runtime_telemetry import RequestedRuntime

MEMORY_STORE_SCHEMA = "dataforge.memory.store.v1"
MEMORY_BENCHMARK_SCHEMA = "dataforge.memory.benchmark.v1"
VALID_KV_CACHE_TYPES = ("f16", "q8_0", "q4_0")
_VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})
_KV_BYTES_RATIO_VS_F16 = {"f16": 1.0, "q8_0": 0.5, "q4_0": 0.25}
_EXTRA_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{12,}"),
)
# Token matcher keeps Unicode letters/digits (including Vietnamese diacritics) and underscores.
_TOKEN_RE = re.compile(r"[\w]+", flags=re.UNICODE)
# Structured key/value detector for rolling extractive summary prioritization.
_STRUCTURED_LINE_RE = re.compile(
    r"(?:"
    r"^\s*\{.*\}\s*$"
    r"|\b[A-Za-z_][A-Za-z0-9_.-]{1,40}\s*[:=]\s*\S+"
    r"|\"[A-Za-z0-9_.-]+\"\s*:"
    r")"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;\n])\s+")


def default_redact_text(text: str) -> str:
    """Redact common credentials before persistence. Never logs raw input."""
    cleaned = redact_secret_text(str(text or ""))
    for pattern in _EXTRA_SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED_TOKEN]", cleaned)
    return cleaned


def _fold_vietnamese(text: str) -> str:
    """Fold Unicode diacritics (including Vietnamese đ/Đ) to ASCII lowercase."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", replaced)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.lower()


def _extract_tokens(text: str) -> list[str]:
    """Extract normalized exact Unicode tokens (preserving underscores & diacritics)."""
    normalized = unicodedata.normalize("NFC", text).lower()
    return [tok for tok in _TOKEN_RE.findall(normalized) if tok]


def _tokenize_for_index(text: str) -> tuple[str, str]:
    """Build (exact_text, folded_text) strings for dual-column FTS5 BM25 indexing."""
    exact_tokens = _extract_tokens(text)
    folded_tokens = _extract_tokens(_fold_vietnamese(text))
    return " ".join(exact_tokens), " ".join(folded_tokens)


def _fts5_match_query(query: str) -> str:
    """Build an injection-safe FTS5 OR query from user text."""
    terms: list[str] = []
    seen: set[str] = set()
    for tok in _extract_tokens(query):
        if tok not in seen:
            seen.add(tok)
            terms.append(tok)
        folded = _fold_vietnamese(tok)
        if folded and folded not in seen:
            seen.add(folded)
            terms.append(folded)
    if not terms:
        return ""
    # Double-quoting every token prevents FTS5 operators (AND/OR/NOT/NEAR/*/^) injection.
    return " OR ".join('"' + term.replace('"', "") + '"' for term in terms)


def _supports_fts5(conn: sqlite3.Connection | None = None) -> bool:
    """Return True if the active Python sqlite3 build supports FTS5."""
    owned = conn is None
    probe = conn or sqlite3.connect(":memory:")
    try:
        probe.execute("CREATE VIRTUAL TABLE temp._fts5_probe USING fts5(x)")
        probe.execute("DROP TABLE temp._fts5_probe")
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        if owned:
            probe.close()


def _validate_scope_id(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _validate_role(role: str) -> str:
    if not isinstance(role, str):
        raise TypeError("role must be a string")
    key = role.strip().lower()
    if key not in _VALID_ROLES:
        raise ValueError(f"role must be one of {sorted(_VALID_ROLES)}")
    return key


def _estimate_tokens(text: str) -> int:
    """Simple ~4 chars/token heuristic for offline comparison (not model tokenizer)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _summarize_turn_extractively(turn_index: int, role: str, content: str, *, max_entry_chars: int = 240) -> str:
    """Extract compact structured/salient snippet from a single evicted turn."""
    tag = f"[t{turn_index}:{role}] "
    cleaned = content.strip()
    if not cleaned:
        return ""
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    structured = [line for line in lines if _STRUCTURED_LINE_RE.search(line)]
    if structured:
        candidate = " | ".join(structured)
    else:
        parts = _SENTENCE_SPLIT_RE.split(cleaned)
        candidate = parts[0].strip() if parts else cleaned
    candidate = re.sub(r"\s+", " ", candidate)
    budget = max(24, max_entry_chars - len(tag))
    if len(candidate) > budget:
        candidate = candidate[: budget - 1].rstrip() + "…"
    return tag + candidate


def _pack_rolling_summary(existing: str, new_entry: str, budget_chars: int) -> str:
    """Append an entry while keeping the rolling summary strictly <= budget_chars."""
    if budget_chars <= 0:
        return ""
    lines = [line for line in existing.splitlines() if line.strip() and line != "..."]
    if new_entry:
        lines.append(new_entry)
    if not lines:
        return ""
    joined = "\n".join(lines)
    if len(joined) <= budget_chars:
        return joined

    marker = "...\n"
    if budget_chars <= len(marker) + 12:
        # Very tight budget: keep the newest tail only.
        return joined[-budget_chars:]

    kept: list[str] = []
    used = len(marker)
    for line in reversed(lines):
        extra = len(line) + (1 if kept else 0)
        if used + extra > budget_chars:
            break
        kept.append(line)
        used += extra
    if not kept:
        tail_budget = budget_chars - len(marker)
        return marker + lines[-1][-tail_budget:]
    kept.reverse()
    return marker + "\n".join(kept)


def _python_bm25_scores(query_terms: list[str], docs: list[tuple[int, str, str]]) -> dict[int, float]:
    """Pure-Python BM25 fallback used when SQLite lacks FTS5."""
    if not query_terms or not docs:
        return {}
    k1 = 1.5
    b = 0.75
    tokenized: list[tuple[int, Counter[str], Counter[str], int]] = []
    df: Counter[str] = Counter()
    total_len = 0
    for turn_id, exact_text, folded_text in docs:
        exact_tokens = exact_text.split()
        folded_tokens = folded_text.split()
        ec = Counter(exact_tokens)
        fc = Counter(folded_tokens)
        dl = max(1, len(exact_tokens))
        total_len += dl
        tokenized.append((turn_id, ec, fc, dl))
        for term in set(exact_tokens) | set(folded_tokens):
            df[term] += 1
    n_docs = len(docs)
    avgdl = total_len / max(1, n_docs)
    scores: dict[int, float] = {}
    unique_query = list(dict.fromkeys(query_terms))
    for turn_id, ec, fc, dl in tokenized:
        score = 0.0
        for term in unique_query:
            n_q = df.get(term, 0)
            if n_q == 0:
                continue
            idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            # Weight exact tokens 2x over diacritic-folded tokens (matches FTS5 bm25 weights).
            tf = 2.0 * ec.get(term, 0) + 1.0 * fc.get(term, 0)
            if tf > 0:
                score += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl))
        if score > 0:
            scores[turn_id] = score
    return scores


@dataclass(frozen=True)
class MemoryTurn:
    turn_id: int
    project_id: str
    session_id: str
    turn_index: int
    role: str
    content: str
    content_sha256: str
    char_count: int
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at_ns: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RecalledTurn:
    turn: MemoryTurn
    score: float
    backend: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn.turn_id,
            "turn_index": self.turn.turn_index,
            "role": self.turn.role,
            "content": self.turn.content,
            "score": round(self.score, 6),
            "backend": self.backend,
        }


@dataclass(frozen=True)
class ContextPack:
    project_id: str
    session_id: str
    summary: str
    recalled: tuple[RecalledTurn, ...]
    hot_window: tuple[MemoryTurn, ...]
    rendered_text: str
    context_chars: int
    context_token_estimate: int
    recall_latency_ms: float
    provenance_turn_ids: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "session_id": self.session_id,
            "summary": self.summary,
            "recalled": [item.to_dict() for item in self.recalled],
            "hot_window_turn_ids": [turn.turn_id for turn in self.hot_window],
            "context_chars": self.context_chars,
            "context_token_estimate": self.context_token_estimate,
            "recall_latency_ms": round(self.recall_latency_ms, 4),
            "provenance_turn_ids": list(self.provenance_turn_ids),
        }


@dataclass(frozen=True)
class MemoryMetrics:
    project_id: str
    session_id: str
    turn_count: int
    hot_turn_count: int
    cold_turn_count: int
    resident_hot_bytes: int
    summary_bytes: int
    disk_db_bytes: int
    last_recall_latency_ms: float | None
    context_token_estimate: int
    search_backend: str
    redaction_enabled: bool
    redaction_notice: str
    schema: str = MEMORY_STORE_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LlamaKvCacheConfig:
    """Validated ``llama-server`` KV cache quantization descriptor.

    Explicitly separates ``requested`` flags from ``effective`` runtime observations
    so offline configs never claim measured GPU/VRAM savings.
    """

    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    cache_type_k_effective: str = "unknown"
    cache_type_v_effective: str = "unknown"
    effective_source: str = "not_probed"

    def __post_init__(self) -> None:
        norm_k = self._require_valid_dtype(self.cache_type_k, "cache_type_k")
        norm_v = self._require_valid_dtype(self.cache_type_v, "cache_type_v")
        eff_k = self._normalize_effective(self.cache_type_k_effective, "cache_type_k_effective")
        eff_v = self._normalize_effective(self.cache_type_v_effective, "cache_type_v_effective")
        if not isinstance(self.effective_source, str) or not self.effective_source.strip():
            raise ValueError("effective_source must be a non-empty string")
        object.__setattr__(self, "cache_type_k", norm_k)
        object.__setattr__(self, "cache_type_v", norm_v)
        object.__setattr__(self, "cache_type_k_effective", eff_k)
        object.__setattr__(self, "cache_type_v_effective", eff_v)
        object.__setattr__(self, "effective_source", self.effective_source.strip())

    @staticmethod
    def _require_valid_dtype(value: object, field_name: str) -> str:
        if not isinstance(value, str):
            raise TypeError(f"{field_name} must be one of {VALID_KV_CACHE_TYPES}")
        norm = value.strip().lower()
        if norm not in VALID_KV_CACHE_TYPES:
            raise ValueError(
                f"Invalid {field_name}={value!r}; expected one of {VALID_KV_CACHE_TYPES}"
            )
        return norm

    @staticmethod
    def _normalize_effective(value: object, field_name: str) -> str:
        if not isinstance(value, str):
            raise TypeError(f"{field_name} must be 'unknown' or one of {VALID_KV_CACHE_TYPES}")
        norm = value.strip().lower()
        if norm != "unknown" and norm not in VALID_KV_CACHE_TYPES:
            raise ValueError(
                f"Invalid {field_name}={value!r}; expected 'unknown' or one of {VALID_KV_CACHE_TYPES}"
            )
        return norm

    @property
    def fallback_detected(self) -> bool:
        """True only when an observed effective dtype differs from requested."""
        k_mismatch = self.cache_type_k_effective != "unknown" and self.cache_type_k_effective != self.cache_type_k
        v_mismatch = self.cache_type_v_effective != "unknown" and self.cache_type_v_effective != self.cache_type_v
        return k_mismatch or v_mismatch

    @property
    def theoretical_kv_bytes_ratio_vs_f16(self) -> float:
        """Theoretical element-width ratio vs f16 (NOT measured GPU VRAM)."""
        return round(
            0.5 * (_KV_BYTES_RATIO_VS_F16[self.cache_type_k] + _KV_BYTES_RATIO_VS_F16[self.cache_type_v]),
            4,
        )

    def to_cli_args(self) -> list[str]:
        """Return exact ``llama-server`` CLI flags without launching any runtime."""
        return [
            "--cache-type-k",
            self.cache_type_k,
            "--cache-type-v",
            self.cache_type_v,
        ]

    def to_requested_runtime(
        self,
        model_alias: str,
        *,
        gguf_sha256: str | None = None,
        context_requested: int | None = None,
    ) -> RequestedRuntime:
        """Project into Data-Forge's existing RequestedRuntime contract."""
        dtype_label = self.cache_type_k if self.cache_type_k == self.cache_type_v else "unknown"
        return RequestedRuntime(
            model_alias=model_alias,
            gguf_sha256=gguf_sha256,
            kv_cache_dtype_requested=dtype_label,
            context_requested=context_requested,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": {
                "cache_type_k": self.cache_type_k,
                "cache_type_v": self.cache_type_v,
                "cli_args": self.to_cli_args(),
            },
            "effective": {
                "cache_type_k": self.cache_type_k_effective,
                "cache_type_v": self.cache_type_v_effective,
                "source": self.effective_source,
                "status": (
                    "not_measured"
                    if self.cache_type_k_effective == "unknown" and self.cache_type_v_effective == "unknown"
                    else "measured"
                ),
            },
            "fallback_detected": self.fallback_detected,
            "theoretical_kv_bytes_ratio_vs_f16": self.theoretical_kv_bytes_ratio_vs_f16,
            "vram_measurement_status": "not_measured",
            "note": (
                "Theoretical ratio reflects bit-width only (f16/q8_0/q4_0); "
                "real GPU VRAM, speed, and perplexity require a probed llama-server run."
            ),
        }


class LocalLongMemoryStore:
    """Durable tiered local memory backed by SQLite FTS5 BM25 (with pure-Python fallback)."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        hot_window_turns: int = 8,
        summary_budget_chars: int = 1200,
        recall_top_k: int = 4,
        recall_budget_chars: int = 2400,
        project_id: str = "default",
        session_id: str = "default",
        redact_secrets: bool = True,
        redactor: Callable[[str], str] | None = None,
        use_fts5: bool | None = None,
    ) -> None:
        if type(hot_window_turns) is not int or hot_window_turns < 1:
            raise ValueError("hot_window_turns must be an integer >= 1")
        if type(summary_budget_chars) is not int or summary_budget_chars < 0:
            raise ValueError("summary_budget_chars must be an integer >= 0")
        if type(recall_top_k) is not int or recall_top_k < 0:
            raise ValueError("recall_top_k must be an integer >= 0")
        if type(recall_budget_chars) is not int or recall_budget_chars < 0:
            raise ValueError("recall_budget_chars must be an integer >= 0")

        self.db_path_str = str(db_path)
        self._is_memory_db = self.db_path_str == ":memory:"
        self.db_path: Path | None = None if self._is_memory_db else Path(self.db_path_str)
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.hot_window_turns = hot_window_turns
        self.summary_budget_chars = summary_budget_chars
        self.recall_top_k = recall_top_k
        self.recall_budget_chars = recall_budget_chars
        self.default_project_id = _validate_scope_id(project_id, "project_id")
        self.default_session_id = _validate_scope_id(session_id, "session_id")
        self.redact_secrets = bool(redact_secrets)
        self._redactor: Callable[[str], str] = redactor or default_redact_text
        self._last_recall_latency_ms: float | None = None
        self._last_context_token_estimate: int = 0

        self._conn = sqlite3.connect(self.db_path_str)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if not self._is_memory_db:
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")

        fts5_available = _supports_fts5(self._conn)
        self._use_fts5 = fts5_available if use_fts5 is None else (bool(use_fts5) and fts5_available)
        self.search_backend = "sqlite_fts5_bm25" if self._use_fts5 else "python_bm25_fallback"

        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    exact_text TEXT NOT NULL,
                    folded_text TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at_ns INTEGER NOT NULL,
                    UNIQUE(project_id, session_id, turn_index)
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_turns_scope
                ON turns(project_id, session_id, turn_index)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rolling_summaries (
                    project_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    summary_text TEXT NOT NULL,
                    summarized_through_index INTEGER NOT NULL,
                    updated_at_ns INTEGER NOT NULL,
                    PRIMARY KEY(project_id, session_id)
                )
                """
            )
            if self._use_fts5:
                self._conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
                        exact_text,
                        folded_text,
                        tokenize = "unicode61 remove_diacritics 0 tokenchars '_'"
                    )
                    """
                )
            self._conn.execute(
                "INSERT OR REPLACE INTO memory_meta(key, value) VALUES (?, ?)",
                ("schema", MEMORY_STORE_SCHEMA),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO memory_meta(key, value) VALUES (?, ?)",
                ("search_backend", self.search_backend),
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _scope(self, project_id: str | None, session_id: str | None) -> tuple[str, str]:
        pid = self.default_project_id if project_id is None else _validate_scope_id(project_id, "project_id")
        sid = self.default_session_id if session_id is None else _validate_scope_id(session_id, "session_id")
        return pid, sid

    @staticmethod
    def _row_to_turn(row: sqlite3.Row) -> MemoryTurn:
        try:
            meta = json.loads(row["metadata_json"] or "{}")
            if not isinstance(meta, dict):
                meta = {}
        except json.JSONDecodeError:
            meta = {}
        return MemoryTurn(
            turn_id=int(row["turn_id"]),
            project_id=str(row["project_id"]),
            session_id=str(row["session_id"]),
            turn_index=int(row["turn_index"]),
            role=str(row["role"]),
            content=str(row["content"]),
            content_sha256=str(row["content_sha256"]),
            char_count=int(row["char_count"]),
            metadata=meta,
            created_at_ns=int(row["created_at_ns"]),
        )

    def _sanitize_content(self, content: str) -> str:
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        text = content.replace("\0", "")
        if self.redact_secrets:
            text = self._redactor(text)
        return text

    def _sanitize_metadata(self, metadata: dict[str, Any] | None) -> str:
        if metadata is None:
            return "{}"
        if not isinstance(metadata, dict):
            raise TypeError("metadata must be a dict")
        cleaned = self._redact_obj(metadata) if self.redact_secrets else metadata
        return json.dumps(cleaned, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

    def _redact_obj(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self._redactor(obj)
        if isinstance(obj, dict):
            return {str(k): self._redact_obj(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._redact_obj(item) for item in obj]
        return obj

    def _update_rolling_summary_locked(self, project_id: str, session_id: str) -> None:
        if self.summary_budget_chars <= 0:
            return
        max_row = self._conn.execute(
            "SELECT MAX(turn_index) AS max_idx FROM turns WHERE project_id = ? AND session_id = ?",
            (project_id, session_id),
        ).fetchone()
        if max_row is None or max_row["max_idx"] is None:
            return
        max_idx = int(max_row["max_idx"])
        cold_cutoff = max_idx - self.hot_window_turns
        if cold_cutoff < 0:
            return

        sum_row = self._conn.execute(
            """
            SELECT summary_text, summarized_through_index
            FROM rolling_summaries
            WHERE project_id = ? AND session_id = ?
            """,
            (project_id, session_id),
        ).fetchone()
        summary_text = str(sum_row["summary_text"]) if sum_row else ""
        through = int(sum_row["summarized_through_index"]) if sum_row else -1
        if through >= cold_cutoff:
            return

        evicted = self._conn.execute(
            """
            SELECT turn_index, role, content
            FROM turns
            WHERE project_id = ? AND session_id = ?
              AND turn_index > ? AND turn_index <= ?
            ORDER BY turn_index ASC
            """,
            (project_id, session_id, through, cold_cutoff),
        ).fetchall()
        for row in evicted:
            snippet = _summarize_turn_extractively(
                int(row["turn_index"]),
                str(row["role"]),
                str(row["content"]),
            )
            summary_text = _pack_rolling_summary(summary_text, snippet, self.summary_budget_chars)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO rolling_summaries(
                project_id, session_id, summary_text, summarized_through_index, updated_at_ns
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (project_id, session_id, summary_text, cold_cutoff, time.time_ns()),
        )

    def append_turn(
        self,
        role: str,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
        project_id: str | None = None,
        session_id: str | None = None,
    ) -> MemoryTurn:
        """Persist a turn in SQLite, index for BM25 recall, and advance rolling summary."""
        pid, sid = self._scope(project_id, session_id)
        norm_role = _validate_role(role)
        safe_content = self._sanitize_content(content)
        exact_text, folded_text = _tokenize_for_index(safe_content)
        digest = hashlib.sha256(safe_content.encode("utf-8")).hexdigest()
        meta_json = self._sanitize_metadata(metadata)
        now_ns = time.time_ns()

        with self._conn:
            idx_row = self._conn.execute(
                "SELECT COALESCE(MAX(turn_index), -1) + 1 AS next_idx FROM turns WHERE project_id = ? AND session_id = ?",
                (pid, sid),
            ).fetchone()
            next_idx = int(idx_row["next_idx"])
            cur = self._conn.execute(
                """
                INSERT INTO turns(
                    project_id, session_id, turn_index, role, content,
                    exact_text, folded_text, content_sha256, char_count,
                    metadata_json, created_at_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    sid,
                    next_idx,
                    norm_role,
                    safe_content,
                    exact_text,
                    folded_text,
                    digest,
                    len(safe_content),
                    meta_json,
                    now_ns,
                ),
            )
            turn_id = int(cur.lastrowid)
            if self._use_fts5:
                self._conn.execute(
                    "INSERT INTO turns_fts(rowid, exact_text, folded_text) VALUES (?, ?, ?)",
                    (turn_id, exact_text, folded_text),
                )
            self._update_rolling_summary_locked(pid, sid)

        row = self._conn.execute("SELECT * FROM turns WHERE turn_id = ?", (turn_id,)).fetchone()
        return self._row_to_turn(row)

    def get_turns(
        self,
        *,
        project_id: str | None = None,
        session_id: str | None = None,
        limit: int | None = None,
    ) -> list[MemoryTurn]:
        """Return ordered turns strictly within ``(project_id, session_id)``."""
        pid, sid = self._scope(project_id, session_id)
        if limit is not None:
            if type(limit) is not int or limit < 0:
                raise ValueError("limit must be an integer >= 0")
            rows = self._conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM turns
                    WHERE project_id = ? AND session_id = ?
                    ORDER BY turn_index DESC
                    LIMIT ?
                ) ORDER BY turn_index ASC
                """,
                (pid, sid, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM turns
                WHERE project_id = ? AND session_id = ?
                ORDER BY turn_index ASC
                """,
                (pid, sid),
            ).fetchall()
        return [self._row_to_turn(row) for row in rows]

    def hot_window(
        self,
        *,
        project_id: str | None = None,
        session_id: str | None = None,
    ) -> list[MemoryTurn]:
        """Return the most recent verbatim hot-tier turns."""
        return self.get_turns(project_id=project_id, session_id=session_id, limit=self.hot_window_turns)

    def rolling_summary(
        self,
        *,
        project_id: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """Return the bounded rolling extractive summary of evicted cold turns."""
        pid, sid = self._scope(project_id, session_id)
        if self.summary_budget_chars <= 0:
            return ""
        row = self._conn.execute(
            "SELECT summary_text FROM rolling_summaries WHERE project_id = ? AND session_id = ?",
            (pid, sid),
        ).fetchone()
        if row is None:
            return ""
        text = str(row["summary_text"])
        return text[: self.summary_budget_chars]

    def recall(
        self,
        query: str,
        *,
        top_k: int | None = None,
        project_id: str | None = None,
        session_id: str | None = None,
        exclude_hot: bool = True,
    ) -> list[RecalledTurn]:
        """Search cold (or all) turns via BM25 strictly scoped to ``(project_id, session_id)``."""
        t0 = time.perf_counter()
        pid, sid = self._scope(project_id, session_id)
        limit = self.recall_top_k if top_k is None else top_k
        if type(limit) is not int or limit < 0:
            raise ValueError("top_k must be an integer >= 0")
        if limit == 0 or not isinstance(query, str) or not query.strip():
            self._last_recall_latency_ms = (time.perf_counter() - t0) * 1000.0
            return []

        hot_ids: set[int] = set()
        if exclude_hot:
            hot_ids = {t.turn_id for t in self.hot_window(project_id=pid, session_id=sid)}

        results: list[RecalledTurn] = []
        if self._use_fts5:
            match_expr = _fts5_match_query(query)
            if match_expr:
                rows = self._conn.execute(
                    """
                    SELECT t.*, (-bm25(turns_fts, 2.0, 1.0)) AS rank_score
                    FROM turns_fts
                    JOIN turns AS t ON t.turn_id = turns_fts.rowid
                    WHERE turns_fts MATCH ?
                      AND t.project_id = ?
                      AND t.session_id = ?
                    ORDER BY rank_score DESC, t.turn_index DESC
                    LIMIT ?
                    """,
                    (match_expr, pid, sid, limit + len(hot_ids) + 4),
                ).fetchall()
                for row in rows:
                    turn = self._row_to_turn(row)
                    if turn.turn_id in hot_ids:
                        continue
                    results.append(
                        RecalledTurn(
                            turn=turn,
                            score=float(row["rank_score"]),
                            backend=self.search_backend,
                        )
                    )
                    if len(results) >= limit:
                        break
        else:
            q_terms: list[str] = []
            for tok in _extract_tokens(query):
                q_terms.append(tok)
                folded = _fold_vietnamese(tok)
                if folded != tok:
                    q_terms.append(folded)
            rows = self._conn.execute(
                """
                SELECT * FROM turns
                WHERE project_id = ? AND session_id = ?
                ORDER BY turn_index ASC
                """,
                (pid, sid),
            ).fetchall()
            eligible = [row for row in rows if int(row["turn_id"]) not in hot_ids]
            scored = _python_bm25_scores(
                q_terms,
                [(int(r["turn_id"]), str(r["exact_text"]), str(r["folded_text"])) for r in eligible],
            )
            by_id = {int(r["turn_id"]): r for r in eligible}
            ordered = sorted(
                scored.items(),
                key=lambda item: (item[1], int(by_id[item[0]]["turn_index"])),
                reverse=True,
            )[:limit]
            for tid, score in ordered:
                results.append(
                    RecalledTurn(
                        turn=self._row_to_turn(by_id[tid]),
                        score=score,
                        backend=self.search_backend,
                    )
                )

        self._last_recall_latency_ms = (time.perf_counter() - t0) * 1000.0
        return results

    def build_context(
        self,
        query: str,
        *,
        top_k: int | None = None,
        recall_budget_chars: int | None = None,
        summary_budget_chars: int | None = None,
        project_id: str | None = None,
        session_id: str | None = None,
    ) -> ContextPack:
        """Assemble bounded context: rolling summary + BM25 cold recall + hot verbatim tail."""
        pid, sid = self._scope(project_id, session_id)
        sum_budget = self.summary_budget_chars if summary_budget_chars is None else summary_budget_chars
        rec_budget = self.recall_budget_chars if recall_budget_chars is None else recall_budget_chars
        if sum_budget < 0 or rec_budget < 0:
            raise ValueError("budget values must be >= 0")

        t0 = time.perf_counter()
        summary = self.rolling_summary(project_id=pid, session_id=sid)[:sum_budget] if sum_budget > 0 else ""
        hot = tuple(self.hot_window(project_id=pid, session_id=sid))
        recalled_raw = self.recall(query, top_k=top_k, project_id=pid, session_id=sid, exclude_hot=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        selected_recalled: list[RecalledTurn] = []
        used_recall_chars = 0
        for item in recalled_raw:
            line = f"[recall t{item.turn.turn_index} score={item.score:.3f} {item.turn.role}] {item.turn.content}"
            cost = len(line) + (1 if selected_recalled else 0)
            if used_recall_chars + cost > rec_budget:
                continue
            selected_recalled.append(item)
            used_recall_chars += cost

        # Present recalled cold turns in chronological order for readability while preserving scores.
        selected_recalled.sort(key=lambda item: item.turn.turn_index)

        sections: list[str] = []
        if summary:
            sections.append("=== SUMMARY ===\n" + summary)
        if selected_recalled:
            recall_lines = [
                f"[recall t{item.turn.turn_index} score={item.score:.3f} {item.turn.role}] {item.turn.content}"
                for item in selected_recalled
            ]
            sections.append("=== RECALLED ===\n" + "\n".join(recall_lines))
        if hot:
            hot_lines = [f"[t{turn.turn_index} {turn.role}] {turn.content}" for turn in hot]
            sections.append("=== RECENT ===\n" + "\n".join(hot_lines))

        rendered = "\n\n".join(sections)
        tok_est = _estimate_tokens(rendered)
        self._last_recall_latency_ms = elapsed_ms
        self._last_context_token_estimate = tok_est
        provenance = tuple(item.turn.turn_id for item in selected_recalled) + tuple(t.turn_id for t in hot)

        return ContextPack(
            project_id=pid,
            session_id=sid,
            summary=summary,
            recalled=tuple(selected_recalled),
            hot_window=hot,
            rendered_text=rendered,
            context_chars=len(rendered),
            context_token_estimate=tok_est,
            recall_latency_ms=elapsed_ms,
            provenance_turn_ids=provenance,
        )

    def _disk_db_bytes(self) -> int:
        if self.db_path is None:
            return 0
        total = 0
        for candidate in (
            self.db_path,
            self.db_path.with_name(self.db_path.name + "-wal"),
            self.db_path.with_name(self.db_path.name + "-shm"),
        ):
            if candidate.exists():
                total += candidate.stat().st_size
        return total

    def metrics(
        self,
        *,
        project_id: str | None = None,
        session_id: str | None = None,
    ) -> MemoryMetrics:
        """Report resident hot bytes, disk DB bytes, counts, and recall latency."""
        pid, sid = self._scope(project_id, session_id)
        cnt_row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM turns WHERE project_id = ? AND session_id = ?",
            (pid, sid),
        ).fetchone()
        turn_count = int(cnt_row["cnt"]) if cnt_row else 0
        hot = self.hot_window(project_id=pid, session_id=sid)
        summary = self.rolling_summary(project_id=pid, session_id=sid)
        hot_bytes = sum(len(t.content.encode("utf-8")) for t in hot)
        summary_bytes = len(summary.encode("utf-8"))
        notice = (
            "Secret redaction enabled on turn content and metadata before SQLite persistence; "
            "raw turn text is never logged."
            if self.redact_secrets
            else "Secret redaction disabled by caller; ensure inputs contain no credentials."
        )
        tok_est = self._last_context_token_estimate or _estimate_tokens(
            summary + "\n" + "\n".join(t.content for t in hot)
        )
        return MemoryMetrics(
            project_id=pid,
            session_id=sid,
            turn_count=turn_count,
            hot_turn_count=len(hot),
            cold_turn_count=max(0, turn_count - len(hot)),
            resident_hot_bytes=hot_bytes,
            summary_bytes=summary_bytes,
            disk_db_bytes=self._disk_db_bytes(),
            last_recall_latency_ms=self._last_recall_latency_ms,
            context_token_estimate=tok_est,
            search_backend=self.search_backend,
            redaction_enabled=self.redact_secrets,
            redaction_notice=notice,
        )


# ---------------------------------------------------------------------------
# Offline CPU Benchmark Harness
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BenchmarkCase:
    case_id: str
    task: str
    turns: tuple[tuple[str, str], ...]
    query: str
    expected_terms: tuple[str, ...]
    stale_terms: tuple[str, ...] = ()


def _filler_turns(count: int, seed_label: str) -> list[tuple[str, str]]:
    topics = (
        "Let us review the release checklist for documentation formatting and changelog consistency.",
        "I checked the local linter output and confirmed there are no trailing whitespace issues.",
        "Please keep paragraph spacing tidy when drafting the migration notes for contributors.",
        "We discussed scheduling the weekly triage meeting on Thursday afternoon.",
        "The UI label spacing in the preferences panel looks clean on standard desktop widths.",
        "Confirmed that Markdown headings follow H1 -> H2 -> H3 hierarchy across the guide.",
    )
    turns: list[tuple[str, str]] = []
    for i in range(count):
        role = "user" if i % 2 == 0 else "assistant"
        text = f"[{seed_label} filler #{i}] {topics[i % len(topics)]}"
        turns.append((role, text))
    return turns


def build_default_benchmark_cases() -> list[_BenchmarkCase]:
    """Build deterministic per-task probe suites (no network, no GPU, no proprietary data)."""
    cases: list[_BenchmarkCase] = []

    # 1. common_fact_recall (English)
    cases.append(
        _BenchmarkCase(
            case_id="en_fact_01",
            task="common_fact_recall",
            turns=tuple(
                [
                    ("user", "Our staging database host alias is harbor-db-07 and backup retention is 14 days."),
                    ("assistant", "Noted harbor-db-07 with 14-day backup retention."),
                ]
                + _filler_turns(20, "en1")
            ),
            query="What is the staging database host alias and backup retention?",
            expected_terms=("harbor-db-07", "14 days"),
        )
    )
    cases.append(
        _BenchmarkCase(
            case_id="en_fact_02",
            task="common_fact_recall",
            turns=tuple(
                [
                    ("user", "Lead maintainer for the subtitle exporter is Maya Chen, reachable on channel #subs-dev."),
                    ("assistant", "Recorded Maya Chen as lead maintainer."),
                ]
                + _filler_turns(22, "en2")
            ),
            query="Who is the lead maintainer for the subtitle exporter?",
            expected_terms=("Maya Chen", "#subs-dev"),
        )
    )
    cases.append(
        _BenchmarkCase(
            case_id="en_fact_03",
            task="common_fact_recall",
            turns=tuple(
                [
                    ("user", "The benchmark dataset license is Apache-2.0 and minimum Python version is 3.11."),
                    ("assistant", "Saved Apache-2.0 and Python 3.11 requirement."),
                ]
                + _filler_turns(18, "en3")
            ),
            query="What license and minimum Python version apply to the benchmark dataset?",
            expected_terms=("Apache-2.0", "3.11"),
        )
    )

    # 2. vietnamese_fact_recall (Vietnamese diacritics)
    cases.append(
        _BenchmarkCase(
            case_id="vi_fact_01",
            task="vietnamese_fact_recall",
            turns=tuple(
                [
                    ("user", "Mã dự án nội bộ là ĐÔNG-HẢI-42 và người phụ trách là Nguyễn Thảo Linh."),
                    ("assistant", "Đã ghi nhận mã dự án ĐÔNG-HẢI-42 cùng người phụ trách Nguyễn Thảo Linh."),
                ]
                + _filler_turns(20, "vi1")
            ),
            query="Mã dự án và người phụ trách là ai?",
            expected_terms=("ĐÔNG-HẢI-42", "Nguyễn Thảo Linh"),
        )
    )
    cases.append(
        _BenchmarkCase(
            case_id="vi_fact_02",
            task="vietnamese_fact_recall",
            turns=tuple(
                [
                    ("user", "Hạn chót đồng bộ dữ liệu huấn luyện là 2027-01-15 tại cụm máy Đà Nẵng."),
                    ("assistant", "Đã lưu hạn chót 2027-01-15 tại Đà Nẵng."),
                ]
                + _filler_turns(22, "vi2")
            ),
            query="han chot dong bo du lieu tai dau?",  # ASCII-folded query tests diacritic-insensitive recall
            expected_terms=("2027-01-15", "Đà Nẵng"),
        )
    )
    cases.append(
        _BenchmarkCase(
            case_id="vi_fact_03",
            task="vietnamese_fact_recall",
            turns=tuple(
                [
                    ("user", "Cấu hình lưu trữ bộ nhớ dài hạn dùng chuẩn SQLite FTS5 tiếng Việt có dấu."),
                    ("assistant", "Đã xác nhận cấu hình lưu trữ SQLite FTS5."),
                ]
                + _filler_turns(18, "vi3")
            ),
            query="Cấu hình lưu trữ bộ nhớ dài hạn dùng chuẩn nào?",
            expected_terms=("SQLite FTS5",),
        )
    )

    # 3. multi_needle_recall (4 needles spread far apart)
    cases.append(
        _BenchmarkCase(
            case_id="multi_01",
            task="multi_needle_recall",
            turns=tuple(
                [
                    ("user", "Needle alpha_code = KESTREL-918."),
                    ("assistant", "Acknowledged alpha_code."),
                ]
                + _filler_turns(6, "m1a")
                + [
                    ("user", "Needle beta_port = 5439."),
                    ("assistant", "Acknowledged beta_port."),
                ]
                + _filler_turns(6, "m1b")
                + [
                    ("user", "Needle gamma_region = ap-southeast-1."),
                    ("assistant", "Acknowledged gamma_region."),
                ]
                + _filler_turns(6, "m1c")
                + [
                    ("user", "Needle delta_owner = Minh Tran."),
                    ("assistant", "Acknowledged delta_owner."),
                ]
                + _filler_turns(10, "m1d")
            ),
            query="List alpha_code, beta_port, gamma_region, and delta_owner.",
            expected_terms=("KESTREL-918", "5439", "ap-southeast-1", "Minh Tran"),
        )
    )
    cases.append(
        _BenchmarkCase(
            case_id="multi_02",
            task="multi_needle_recall",
            turns=tuple(
                [
                    ("user", "Spec token_budget = 6144."),
                    ("assistant", "Stored token_budget."),
                ]
                + _filler_turns(6, "m2a")
                + [
                    ("user", "Spec batch_size = 32."),
                    ("assistant", "Stored batch_size."),
                ]
                + _filler_turns(6, "m2b")
                + [
                    ("user", "Spec checkpoint_dir = artifacts/run-44."),
                    ("assistant", "Stored checkpoint_dir."),
                ]
                + _filler_turns(6, "m2c")
                + [
                    ("user", "Spec eval_split = held_out_v3."),
                    ("assistant", "Stored eval_split."),
                ]
                + _filler_turns(10, "m2d")
            ),
            query="Recall token_budget, batch_size, checkpoint_dir, and eval_split.",
            expected_terms=("6144", "32", "artifacts/run-44", "held_out_v3"),
        )
    )

    # 4. json_tool_call_state (exact JSON keys/values & tool args)
    cases.append(
        _BenchmarkCase(
            case_id="json_01",
            task="json_tool_call_state",
            turns=tuple(
                [
                    (
                        "tool",
                        json.dumps(
                            {
                                "tool": "run_eval_suite",
                                "args": {
                                    "dataset_id": "vi_qa_v4",
                                    "max_retries": 3,
                                    "strict_schema": True,
                                },
                                "status": "completed",
                            }
                        ),
                    ),
                    ("assistant", "Evaluation suite tool call completed cleanly."),
                ]
                + _filler_turns(20, "j1")
            ),
            query="What were the exact dataset_id, max_retries, and strict_schema in run_eval_suite?",
            expected_terms=('"dataset_id": "vi_qa_v4"', '"max_retries": 3', '"strict_schema": true'),
        )
    )
    cases.append(
        _BenchmarkCase(
            case_id="json_02",
            task="json_tool_call_state",
            turns=tuple(
                [
                    (
                        "tool",
                        json.dumps(
                            {
                                "tool": "export_gguf",
                                "args": {
                                    "quant_method": "Q4_K_M",
                                    "context_length": 8192,
                                    "output_name": "model_v5.gguf",
                                },
                                "status": "queued",
                            }
                        ),
                    ),
                    ("assistant", "Export job queued."),
                ]
                + _filler_turns(22, "j2")
            ),
            query="Retrieve export_gguf tool args quant_method, context_length, and output_name.",
            expected_terms=('"quant_method": "Q4_K_M"', '"context_length": 8192', '"output_name": "model_v5.gguf"'),
        )
    )

    # 5. variable_tracking (reassignments across turns; measures hit AND stale distractor collision!)
    cases.append(
        _BenchmarkCase(
            case_id="var_01",
            task="variable_tracking",
            turns=tuple(
                [
                    ("user", "Set deploy_channel = canary."),
                    ("assistant", "deploy_channel is now canary."),
                ]
                + _filler_turns(4, "v1a")
                + [
                    ("user", "Update deploy_channel = beta."),
                    ("assistant", "deploy_channel updated to beta."),
                ]
                + _filler_turns(4, "v1b")
                + [
                    ("user", "Update deploy_channel = rc-2."),
                    ("assistant", "deploy_channel updated to rc-2."),
                ]
                + _filler_turns(10, "v1c")
            ),
            query="What is the current value of deploy_channel?",
            expected_terms=("rc-2",),
            stale_terms=("canary", "beta"),
        )
    )
    cases.append(
        _BenchmarkCase(
            case_id="var_02",
            task="variable_tracking",
            turns=tuple(
                [
                    ("user", "Set retry_limit = 2."),
                    ("assistant", "retry_limit set to 2."),
                ]
                + _filler_turns(6, "v2a")
                + [
                    ("user", "Update retry_limit = 5."),
                    ("assistant", "retry_limit updated to 5."),
                ]
                + _filler_turns(6, "v2b")
                + [
                    ("user", "Final update: retry_limit = 9."),
                    ("assistant", "retry_limit finalized at 9."),
                ]
                + _filler_turns(2, "v2c")
            ),
            query="What is the final value of retry_limit?",
            expected_terms=("retry_limit = 9",),
            stale_terms=("retry_limit = 2", "retry_limit = 5"),
        )
    )
    cases.append(
        _BenchmarkCase(
            case_id="var_03",
            task="variable_tracking",
            turns=tuple(
                [
                    ("user", "Set active_model = base-7b."),
                    ("assistant", "active_model is base-7b."),
                ]
                + _filler_turns(6, "v3a")
                + [
                    ("user", "Change active_model = tuned-7b-v1."),
                    ("assistant", "active_model changed to tuned-7b-v1."),
                ]
                + _filler_turns(6, "v3b")
                + [
                    ("user", "Change active_model = merged-7b-v3."),
                    ("assistant", "active_model changed to merged-7b-v3."),
                ]
                + _filler_turns(10, "v3c")
            ),
            query="Which active_model is currently selected?",
            expected_terms=("merged-7b-v3",),
            stale_terms=("base-7b", "tuned-7b-v1"),
        )
    )

    return cases


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((p / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def _run_full_kv(turns: tuple[tuple[str, str], ...], ctx_limit_chars: int) -> tuple[str, float, int]:
    t0 = time.perf_counter()
    lines = [f"[t{i} {role}] {content}" for i, (role, content) in enumerate(turns)]
    rendered = "\n".join(lines)
    if len(rendered) > ctx_limit_chars:
        rendered = rendered[-ctx_limit_chars:]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return rendered, latency_ms, len(rendered.encode("utf-8"))


def _run_sliding_window(turns: tuple[tuple[str, str], ...], hot_window_turns: int) -> tuple[str, float, int]:
    t0 = time.perf_counter()
    start = max(0, len(turns) - hot_window_turns)
    lines = [f"[t{i} {role}] {content}" for i, (role, content) in enumerate(turns[start:], start=start)]
    rendered = "\n".join(lines)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return rendered, latency_ms, len(rendered.encode("utf-8"))


class LongMemoryBenchmark:
    """Reproducible offline CPU retrieval benchmark comparing 3 context strategies."""

    def __init__(
        self,
        *,
        hot_window_turns: int = 8,
        summary_budget_chars: int = 800,
        recall_top_k: int = 6,
        recall_budget_chars: int = 2400,
        full_kv_ctx_limit_chars: int = 128_000,
        cases: list[_BenchmarkCase] | None = None,
    ) -> None:
        self.hot_window_turns = hot_window_turns
        self.summary_budget_chars = summary_budget_chars
        self.recall_top_k = recall_top_k
        self.recall_budget_chars = recall_budget_chars
        self.full_kv_ctx_limit_chars = full_kv_ctx_limit_chars
        self.cases = cases if cases is not None else build_default_benchmark_cases()

    def run(self, work_dir: str | Path) -> dict[str, Any]:
        """Run all probe cases across ``full_kv``, ``sliding_window``, and ``hybrid_memory``."""
        root = Path(work_dir)
        root.mkdir(parents=True, exist_ok=True)
        strategies = ("full_kv", "sliding_window", "hybrid_memory")

        per_strategy_cases: dict[str, list[dict[str, Any]]] = {s: [] for s in strategies}
        per_strategy_latencies: dict[str, list[float]] = {s: [] for s in strategies}
        per_strategy_ctx_chars: dict[str, list[int]] = {s: [] for s in strategies}
        per_strategy_hot_bytes: dict[str, list[int]] = {s: [] for s in strategies}
        per_strategy_disk_bytes: dict[str, list[int]] = {s: [] for s in strategies}

        for case in self.cases:
            # 1. full_kv
            ctx_full, lat_full, hot_full = _run_full_kv(case.turns, self.full_kv_ctx_limit_chars)
            self._record(
                case, "full_kv", ctx_full, lat_full, hot_full, 0,
                per_strategy_cases, per_strategy_latencies, per_strategy_ctx_chars,
                per_strategy_hot_bytes, per_strategy_disk_bytes,
            )

            # 2. sliding_window
            ctx_sw, lat_sw, hot_sw = _run_sliding_window(case.turns, self.hot_window_turns)
            self._record(
                case, "sliding_window", ctx_sw, lat_sw, hot_sw, 0,
                per_strategy_cases, per_strategy_latencies, per_strategy_ctx_chars,
                per_strategy_hot_bytes, per_strategy_disk_bytes,
            )

            # 3. hybrid_memory (isolated temp DB per case for clean disk measurement)
            db_path = root / f"{case.case_id}.sqlite3"
            if db_path.exists():
                db_path.unlink()
            with LocalLongMemoryStore(
                db_path,
                hot_window_turns=self.hot_window_turns,
                summary_budget_chars=self.summary_budget_chars,
                recall_top_k=self.recall_top_k,
                recall_budget_chars=self.recall_budget_chars,
                project_id="bench",
                session_id=case.case_id,
            ) as store:
                for role, content in case.turns:
                    store.append_turn(role, content)
                pack = store.build_context(case.query)
                metrics = store.metrics()
                self._record(
                    case,
                    "hybrid_memory",
                    pack.rendered_text,
                    pack.recall_latency_ms,
                    metrics.resident_hot_bytes + metrics.summary_bytes,
                    metrics.disk_db_bytes,
                    per_strategy_cases,
                    per_strategy_latencies,
                    per_strategy_ctx_chars,
                    per_strategy_hot_bytes,
                    per_strategy_disk_bytes,
                )

        strategy_reports: dict[str, Any] = {}
        tasks = list(dict.fromkeys(c.task for c in self.cases))
        for strategy in strategies:
            rows = per_strategy_cases[strategy]
            per_task: dict[str, Any] = {}
            for task in tasks:
                t_rows = [r for r in rows if r["task"] == task]
                avg_recall = sum(r["term_recall"] for r in t_rows) / len(t_rows) if t_rows else 0.0
                exact_pass = sum(1 for r in t_rows if r["all_expected_present"]) / len(t_rows) if t_rows else 0.0
                entry: dict[str, Any] = {
                    "case_count": len(t_rows),
                    "term_recall": round(avg_recall, 4),
                    "all_expected_present_rate": round(exact_pass, 4),
                }
                if any(r["has_stale_terms"] for r in t_rows):
                    stale_rows = [r for r in t_rows if r["has_stale_terms"]]
                    entry["stale_distractor_rate"] = round(
                        sum(1 for r in stale_rows if r["stale_term_present"]) / len(stale_rows), 4
                    )
                    entry["unambiguous_latest_rate"] = round(
                        sum(
                            1
                            for r in stale_rows
                            if r["all_expected_present"] and not r["stale_term_present"]
                        )
                        / len(stale_rows),
                        4,
                    )
                per_task[task] = entry

            lats = per_strategy_latencies[strategy]
            ctxs = per_strategy_ctx_chars[strategy]
            hots = per_strategy_hot_bytes[strategy]
            disks = per_strategy_disk_bytes[strategy]
            avg_ctx = sum(ctxs) / len(ctxs) if ctxs else 0.0
            strategy_reports[strategy] = {
                "per_task": per_task,
                "overall_summary": {
                    "case_count": len(rows),
                    "mean_term_recall": round(sum(r["term_recall"] for r in rows) / len(rows), 4) if rows else 0.0,
                    "all_expected_present_rate": round(
                        sum(1 for r in rows if r["all_expected_present"]) / len(rows), 4
                    ) if rows else 0.0,
                },
                "efficiency": {
                    "avg_context_chars": round(avg_ctx, 1),
                    "avg_context_token_estimate": round(avg_ctx / 4.0, 1),
                    "peak_hot_bytes": max(hots) if hots else 0,
                    "max_disk_db_bytes": max(disks) if disks else 0,
                    "avg_recall_latency_ms": round(sum(lats) / len(lats), 4) if lats else 0.0,
                    "p95_recall_latency_ms": round(_percentile(lats, 95.0), 4) if lats else 0.0,
                },
                "case_results": rows,
            }

        return {
            "schema": MEMORY_BENCHMARK_SCHEMA,
            "score_semantics": "offline_retrieval_context_coverage",
            "is_real_llm_eval": False,
            "scope_note": (
                "Offline CPU retrieval simulation measuring whether expected terms appear "
                "inside each strategy's constructed prompt context. It does NOT measure real "
                "LLM generation accuracy, perplexity, reasoning over distractors, TTFT, "
                "decode tok/s, or GPU VRAM."
            ),
            "not_measured": {
                "real_llm_accuracy": "not_measured",
                "perplexity": "not_measured",
                "gpu_vram_mb": "not_measured",
                "ttft_ms": "not_measured",
                "decode_tok_per_s": "not_measured",
            },
            "config": {
                "hot_window_turns": self.hot_window_turns,
                "summary_budget_chars": self.summary_budget_chars,
                "recall_top_k": self.recall_top_k,
                "recall_budget_chars": self.recall_budget_chars,
                "full_kv_ctx_limit_chars": self.full_kv_ctx_limit_chars,
                "search_backend": "sqlite_fts5_bm25" if _supports_fts5() else "python_bm25_fallback",
            },
            "kv_cache_configs": {
                dtype: LlamaKvCacheConfig(cache_type_k=dtype, cache_type_v=dtype).to_dict()
                for dtype in VALID_KV_CACHE_TYPES
            },
            "strategies": strategy_reports,
        }

    @staticmethod
    def _record(
        case: _BenchmarkCase,
        strategy: str,
        context_text: str,
        latency_ms: float,
        hot_bytes: int,
        disk_bytes: int,
        per_strategy_cases: dict[str, list[dict[str, Any]]],
        per_strategy_latencies: dict[str, list[float]],
        per_strategy_ctx_chars: dict[str, list[int]],
        per_strategy_hot_bytes: dict[str, list[int]],
        per_strategy_disk_bytes: dict[str, list[int]],
    ) -> None:
        matched = [term for term in case.expected_terms if term in context_text]
        term_recall = len(matched) / len(case.expected_terms) if case.expected_terms else 1.0
        stale_hits = [term for term in case.stale_terms if term in context_text]
        per_strategy_cases[strategy].append(
            {
                "case_id": case.case_id,
                "task": case.task,
                "expected_count": len(case.expected_terms),
                "matched_count": len(matched),
                "term_recall": round(term_recall, 4),
                "all_expected_present": len(matched) == len(case.expected_terms),
                "has_stale_terms": bool(case.stale_terms),
                "stale_term_present": bool(stale_hits),
                "stale_hits": stale_hits,
                "context_chars": len(context_text),
            }
        )
        per_strategy_latencies[strategy].append(latency_ms)
        per_strategy_ctx_chars[strategy].append(len(context_text))
        per_strategy_hot_bytes[strategy].append(hot_bytes)
        per_strategy_disk_bytes[strategy].append(disk_bytes)


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render a compact Markdown summary table from a benchmark report dict."""
    strategies = report["strategies"]
    names = list(strategies.keys())
    tasks = list(strategies[names[0]]["per_task"].keys()) if names else []

    lines = [
        "| Task | " + " | ".join(names) + " |",
        "| --- | " + " | ".join(["---"] * len(names)) + " |",
    ]
    for task in tasks:
        cells = []
        for name in names:
            info = strategies[name]["per_task"][task]
            cell = f"{info['term_recall'] * 100:.1f}%"
            if "stale_distractor_rate" in info:
                cell += (
                    f" (stale={info['stale_distractor_rate'] * 100:.0f}%, "
                    f"clean={info['unambiguous_latest_rate'] * 100:.0f}%)"
                )
            cells.append(cell)
        lines.append(f"| `{task}` | " + " | ".join(cells) + " |")

    lines.append(
        "| **Overall mean term recall** | "
        + " | ".join(f"**{strategies[n]['overall_summary']['mean_term_recall'] * 100:.1f}%**" for n in names)
        + " |"
    )
    lines.append(
        "| Avg context chars (~tok) | "
        + " | ".join(
            f"{strategies[n]['efficiency']['avg_context_chars']:.0f} "
            f"(~{strategies[n]['efficiency']['avg_context_token_estimate']:.0f})"
            for n in names
        )
        + " |"
    )
    lines.append(
        "| Peak hot bytes / Max DB bytes | "
        + " | ".join(
            f"{strategies[n]['efficiency']['peak_hot_bytes']} / "
            f"{strategies[n]['efficiency']['max_disk_db_bytes']}"
            for n in names
        )
        + " |"
    )
    lines.append(
        "| Avg / p95 recall latency (ms) | "
        + " | ".join(
            f"{strategies[n]['efficiency']['avg_recall_latency_ms']:.3f} / "
            f"{strategies[n]['efficiency']['p95_recall_latency_ms']:.3f}"
            for n in names
        )
        + " |"
    )
    return "\n".join(lines)
