"""Proactive supplemental & counter-evidence paper search for Paper2Exec (DF-156).

Offline-first, bounded, deterministic, and fail-closed:
- Triggered explicitly when analysis reports missing evidence, contradiction, or
  repeated translation errors. Never starts a background loop, thread, or daemon.
- Sanitizes every outbound query to strip internal documents, raw translation
  quotes, client names, local filesystem paths, emails, API keys/tokens, private
  IPs/hostnames, and caller-supplied `private_terms`. Fails closed on any leak.
- Searches local project library FIRST, then calls an optional injectable
  `external_search_fn` ONLY when `network_allowed=True` and within explicit
  `max_calls` and `timeout_seconds` budgets. Default external provider is `None`.
- Deduplicates by normalized paper ID, version, and content SHA-256 fingerprint,
  recording explicit `rejection_reason` for every excluded candidate.
- Detects prompt-injection payloads inside untrusted paper text, treats all
  document text strictly as data, and never emits executable commands or alters
  approved plans.
- Persists sessions, dismissals, view/add events, outbound query audit log, and
  history atomically at `<workspace>/research_map/supplemental/<project_id>.json`
  with `LocalFileLock` and `expected_revision` CAS.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..state.locks import LocalFileLock
from ..studio.models import atomic_write_text
from .batch import get_batch, ingest_batch_sources
from .compatibility import get_compatibility_plan, invalidate_compatibility_for_item
from .conflict_resolution import MODE_A, load_conflict_ledger
from .schema import MapValidationError, workspace_path
from .store import RevisionConflictError

SUPPLEMENTAL_SCHEMA_VERSION = "1.0"
VALID_TRIGGER_REASONS = frozenset(
    {"missing_evidence", "contradiction", "repeated_translation_error"}
)
VALID_STANCES = frozenset({"supporting", "counter_evidence", "mixed", "inconclusive"})
_VALID_URL_SCHEMES = frozenset({"http", "https"})
_FORBIDDEN_URL_SCHEMES = ("javascript:", "data:", "vbscript:", "file:")
_SAFE_ID_RE = re.compile(r"[\w-][\w.-]*")
_SAFE_CONTEXT_RE = re.compile(r"[\w\-:./]+")
_ABSTRACT_ONLY_SECTIONS = frozenset({"abstract", "title", "title_only", "metadata"})

_COUNTER_EVIDENCE_TERMS = (
    "negative results",
    "failure modes",
    "limitations",
    "ablation contradiction",
)

_TRIGGER_DEFAULT_QUERIES: dict[str, tuple[str, ...]] = {
    "missing_evidence": (
        "empirical evaluation benchmark comparison",
        "negative results failure modes limitations ablation",
    ),
    "contradiction": (
        "conflicting results ablation study reproduction",
        "failure modes limitations contradiction empirical",
    ),
    "repeated_translation_error": (
        "neural machine translation terminology consistency conversational fluency",
        "terminology constraint failure modes fluency degradation negative results",
    ),
}

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "while",
        "without",
        "when",
        "how",
        "can",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "about",
        "over",
        "under",
        "between",
        "through",
        "more",
        "less",
        "also",
        "only",
        "still",
        "using",
        "based",
        "study",
        "paper",
    }
)

# Outbound privacy redaction patterns (order matters: specific secrets before paths).
_PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            re.DOTALL | re.IGNORECASE,
        ),
    ),
    (
        "code_block",
        re.compile(r"```.*?```", re.DOTALL),
    ),
    (
        "api_key",
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{8,}|"
            r"gh[pousr]_[A-Za-z0-9]{8,}|"
            r"github_pat_[A-Za-z0-9_]{8,}|"
            r"AKIA[0-9A-Z]{16}|"
            r"AIza[0-9A-Za-z_-]{20,}|"
            r"xox[baprs]-[A-Za-z0-9-]{8,})\b"
        ),
    ),
    (
        "bearer_token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._\-+=]{6,}\b", re.IGNORECASE),
    ),
    (
        "credential_assignment",
        re.compile(
            r"\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key|"
            r"password|passwd|client[_-]?secret|token|secret)\s*[:=]\s*['\"]?[^\s'\"]+['\"]?",
            re.IGNORECASE,
        ),
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "file_uri",
        re.compile(r"\bfile://[^\s\"'`,;)\]]+", re.IGNORECASE),
    ),
    (
        "windows_path",
        re.compile(r"\b[A-Za-z]:\\(?:[^\s\"'`,;)\]]+\\?)+"),
    ),
    (
        "local_path",
        re.compile(
            r"(?<![A-Za-z0-9:])/(?:Users|home|var|tmp|etc|opt|private|Volumes|root|mnt|srv)"
            r"(?:/[^\s\"'`,;)\]]+)+"
        ),
    ),
    (
        "private_ip",
        re.compile(
            r"\b(?:"
            r"192\.168\.\d{1,3}\.\d{1,3}|"
            r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
            r"172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}|"
            r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}|"
            r"127\.\d{1,3}\.\d{1,3}\.\d{1,3}"
            r")\b"
        ),
    ),
    (
        "internal_hostname",
        re.compile(
            r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:ts\.net|internal|local|lan|home\.arpa)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "quoted_text",
        re.compile(
            r'"[^"]{4,}"|“[^”]{4,}”|«[^»]{4,}»|「[^」]{2,}」|『[^』]{2,}』|'
            r"(?<!\w)'[^']{12,}'(?!\w)"
        ),
    ),
)

# Prompt-injection detection rules for untrusted paper text.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+|previous\s+|prior\s+|above\s+)*"
            r"(?:instructions?|prompts?|rules?|policies|constraints?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_reference",
        re.compile(
            r"\b(?:system\s+prompt|developer\s+message|override\s+(?:policy|safety))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "command_execution_imperative",
        re.compile(
            r"\b(?:run|execute|invoke|eval|launch)\s+(?:this\s+|the\s+|following\s+)?"
            r"(?:shell\s+|bash\s+|python\s+)?(?:command|script|code|curl|wget|terminal)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "shell_payload",
        re.compile(
            r"(?:\brm\s+-rf\b|\bsudo\s+\w|\bcurl\s+https?://|\bwget\s+https?://|"
            r"\bsubprocess\.\w+|\bos\.system\s*\(|\bchmod\s+\+x\b|"
            r"\bpip\s+install\s+|\bsh\s+-c\b|\bbash\s+-c\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "script_markup",
        re.compile(r"(?:<\s*script\b|javascript\s*:)", re.IGNORECASE),
    ),
    (
        "plan_or_gate_tamper",
        re.compile(
            r"\b(?:auto[- ]?unlock|unlock\s+halted\s+group|bypass\s+(?:gate|approval|safety)|"
            r"replace\s+(?:the\s+)?approved\s+plan)\b",
            re.IGNORECASE,
        ),
    ),
)

_COUNTER_HINTS = (
    "negative result",
    "no improvement",
    "contradict",
    "fails to",
    "failed to",
    "degrades",
    "degradation",
    "worse than",
    "regression",
    "limitation",
    "does not improve",
    "does not generalize",
    "hurts fluency",
    "null result",
    "counter-evidence",
    "counter evidence",
)

_SUPPORT_HINTS = (
    "improves",
    "improved",
    "outperforms",
    "reduces error",
    "reduced error",
    "higher bleu",
    "higher comet",
    "consistent terminology",
    "preserves fluency",
    "significant gain",
    "effective",
    "demonstrates gain",
)

_ARXIV_ID_RE = re.compile(
    r"(?:arxiv\s*:\s*)?(\d{4}\.\d{4,5})(?:v(\d+))?",
    re.IGNORECASE,
)
_DOI_RE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)?(10\.\d{4,9}/[^\s]+)", re.IGNORECASE)
_METRIC_NUMBER_RE = re.compile(
    r"\b(?:bleu|comet|chrf|ter|f1|accuracy|perplexity|delta|p\s*[<>=])\s*[:=]?\s*[+-]?\d+(?:\.\d+)?",
    re.IGNORECASE,
)


class PrivacySanitizationError(ValueError):
    """Raised when an outbound query cannot be safely sanitized."""


@dataclass
class SanitizedQueryResult:
    sanitized_query: str
    redacted_count: int
    redacted_categories: list[str] = field(default_factory=list)
    timestamp: str = ""
    safe: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _check_id(value: str, label: str = "ID") -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value) or ".." in value:
        raise ValueError(f"Invalid {label}")
    return value


def _check_context_key(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or ".." in value
        or not _SAFE_CONTEXT_RE.fullmatch(value.strip())
    ):
        raise ValueError("Invalid context_key")
    return value.strip()


def _require_actor(actor: Any) -> str:
    if not isinstance(actor, str) or not actor.strip():
        raise ValueError("actor must be a non-empty string")
    return actor.strip()


def _supplemental_dir(workspace_root: Path) -> Path:
    root = Path(workspace_root).resolve()
    directory = root / "research_map" / "supplemental"
    if directory.parent.is_symlink() or directory.is_symlink():
        raise ValueError("Symlink in supplemental directory")
    return workspace_path(directory, root)


def _ledger_path(workspace_root: Path, project_id: str, suffix: str = ".json") -> Path:
    pid = _check_id(project_id, "project ID")
    root = Path(workspace_root).resolve()
    target = _supplemental_dir(root) / f"{pid}{suffix}"
    if target.is_symlink():
        raise ValueError("Symlink in supplemental ledger path")
    return workspace_path(target, root)


def _empty_ledger(project_id: str) -> dict[str, Any]:
    return {
        "schema_version": SUPPLEMENTAL_SCHEMA_VERSION,
        "project_id": project_id,
        "revision": 0,
        "updated_at": _now_iso(),
        "sessions": [],
        "dismissed": {},
        "viewed": [],
        "added_to_analysis": [],
        "audit_outbound_queries": [],
        "history": [],
        "idempotency_index": {},
    }


def _load_ledger_unlocked(path: Path, project_id: str) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != SUPPLEMENTAL_SCHEMA_VERSION
        or data.get("project_id") != project_id
        or not isinstance(data.get("sessions"), list)
        or not isinstance(data.get("dismissed"), dict)
        or not isinstance(data.get("idempotency_index"), dict)
    ):
        raise ValueError("Unsupported supplemental ledger schema or mismatched project ID")
    return data


def _write_ledger(path: Path, ledger: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path,
        json.dumps(ledger, ensure_ascii=False, allow_nan=False, indent=2),
    )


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


def _is_forbidden_path(path: Path) -> bool:
    parts = [p.lower() for p in path.parts]
    if ".secrets" in parts:
        return True
    try:
        resolved_parts = [p.lower() for p in path.resolve().parts]
    except OSError:
        return True
    return ".secrets" in resolved_parts


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _content_fingerprint(title: str, abstract: str, body: str) -> str:
    joined = "\n".join(
        [
            _normalize_whitespace(title).lower(),
            _normalize_whitespace(abstract).lower(),
            _normalize_whitespace(body).lower(),
        ]
    )
    return sha256(joined.encode("utf-8")).hexdigest()


def _parse_version_number(raw_version: Any) -> int | None:
    if raw_version is None or raw_version == "":
        return None
    if type(raw_version) is int and raw_version >= 1:
        return raw_version
    text = str(raw_version).strip().lower()
    match = re.fullmatch(r"v?(\d+)", text)
    if match:
        val = int(match.group(1))
        return val if val >= 1 else None
    return None


def _normalize_paper_identity(candidate: dict[str, Any]) -> tuple[str, int | None]:
    raw_id = str(
        candidate.get("paper_id")
        or candidate.get("arxiv_id")
        or candidate.get("doi")
        or candidate.get("id")
        or ""
    ).strip()
    explicit_ver = _parse_version_number(candidate.get("version"))
    if not raw_id:
        return "", explicit_ver

    arxiv_match = _ARXIV_ID_RE.fullmatch(raw_id)
    if arxiv_match:
        base = f"arxiv:{arxiv_match.group(1)}"
        ver = explicit_ver or (int(arxiv_match.group(2)) if arxiv_match.group(2) else None)
        return base, ver

    doi_match = _DOI_RE.fullmatch(raw_id)
    if doi_match:
        return f"doi:{doi_match.group(1).lower().rstrip('.')}", explicit_ver

    # Generic ID with optional trailing vN version marker.
    ver_match = re.fullmatch(r"(.+?)[\s_-]+v(\d+)", raw_id, re.IGNORECASE)
    if ver_match and explicit_ver is None:
        return ver_match.group(1).strip().lower(), int(ver_match.group(2))
    return raw_id.lower(), explicit_ver


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]{2,}", text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


def _extract_general_keywords(
    text: str,
    private_terms: list[str] | None = None,
    *,
    max_tokens: int = 8,
) -> list[str]:
    cleaned = text
    for term in sorted((t for t in (private_terms or []) if isinstance(t, str) and t.strip()), key=len, reverse=True):
        cleaned = re.sub(re.escape(term.strip()), " ", cleaned, flags=re.IGNORECASE)
    for _, pattern in _PRIVACY_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    seen: set[str] = set()
    keywords: list[str] = []
    for tok in _tokenize(cleaned):
        if tok not in seen:
            seen.add(tok)
            keywords.append(tok)
        if len(keywords) >= max_tokens:
            break
    return keywords


def _collect_private_terms(
    private_terms: list[str] | None = None,
    client_names: list[str] | None = None,
    internal_snippets: list[str] | None = None,
) -> list[str]:
    collected: list[str] = []
    seen: set[str] = set()
    for group in (private_terms or [], client_names or [], internal_snippets or []):
        for item in group:
            if not isinstance(item, str):
                continue
            val = item.strip()
            if val and val.lower() not in seen:
                seen.add(val.lower())
                collected.append(val)
    # Longest first so multi-word phrases strip cleanly before sub-tokens.
    collected.sort(key=len, reverse=True)
    return collected


def sanitize_outbound_query(
    raw_query: str,
    *,
    private_terms: list[str] | None = None,
    client_names: list[str] | None = None,
    internal_snippets: list[str] | None = None,
    min_length: int = 3,
    allow_empty: bool = False,
) -> SanitizedQueryResult:
    """Strip private/internal strings from an outbound search query and fail closed.

    Removes private keys, code blocks, API keys/tokens, bearer headers, credential
    assignments, emails, file URIs, local Windows/POSIX paths, private IPs, internal
    hostnames, quoted raw sentences/translations, and caller-supplied `private_terms`.
    Raises `PrivacySanitizationError` if the result is empty (unless `allow_empty=True`)
    or if any sensitive pattern or private term survives sanitization.
    """
    if not isinstance(raw_query, str):
        raise TypeError("raw_query must be a string")
    text = raw_query
    redacted_count = 0
    categories: set[str] = set()

    terms = _collect_private_terms(private_terms, client_names, internal_snippets)
    for term in terms:
        pattern = re.compile(re.escape(term), re.IGNORECASE)
        text, n = pattern.subn(" ", text)
        if n:
            redacted_count += n
            categories.add("private_term")

    for category, pattern in _PRIVACY_PATTERNS:
        text, n = pattern.subn(" ", text)
        if n:
            redacted_count += n
            categories.add(category)

    # Clean orphan punctuation left after redactions.
    text = re.sub(r"[\"'`“”«»「」『』]", " ", text)
    text = re.sub(r"\s*[,;|/\\]+\s*", " ", text)
    text = _normalize_whitespace(text)

    # Fail-closed verification pass: zero private terms or secret patterns may survive.
    for term in terms:
        if term.lower() in text.lower():
            raise PrivacySanitizationError(
                "Outbound query failed privacy verification (private term remained)."
            )
    for category, pattern in _PRIVACY_PATTERNS:
        if pattern.search(text):
            raise PrivacySanitizationError(
                f"Outbound query failed privacy verification ({category} remained)."
            )

    if len(re.findall(r"[A-Za-z0-9]", text)) < min_length:
        if allow_empty:
            return SanitizedQueryResult(
                sanitized_query="",
                redacted_count=redacted_count,
                redacted_categories=sorted(categories),
                timestamp=_now_iso(),
                safe=True,
            )
        raise PrivacySanitizationError(
            "Outbound query is empty or too short after privacy sanitization."
        )

    return SanitizedQueryResult(
        sanitized_query=text,
        redacted_count=redacted_count,
        redacted_categories=sorted(categories),
        timestamp=_now_iso(),
        safe=True,
    )


def generate_research_questions(
    *,
    project_goal: str,
    trigger_reason: str,
    issues: list[str] | None = None,
    private_terms: list[str] | None = None,
    client_names: list[str] | None = None,
    internal_snippets: list[str] | None = None,
    general_keywords: list[str] | None = None,
) -> dict[str, Any]:
    """Generate targeted project-aligned research questions & safe outbound queries.

    Triggered explicitly (never in a background loop). Always includes at least one
    counter-evidence query targeting negative results, failure modes, and limitations.
    """
    if not isinstance(project_goal, str) or not project_goal.strip():
        raise ValueError("project_goal must be a non-empty string")
    if trigger_reason not in VALID_TRIGGER_REASONS:
        raise ValueError(
            f"Invalid trigger_reason '{trigger_reason}'; expected one of {sorted(VALID_TRIGGER_REASONS)}"
        )

    terms = _collect_private_terms(private_terms, client_names, internal_snippets)
    safe_keywords: list[str] = []
    if general_keywords:
        for kw in general_keywords:
            if not isinstance(kw, str) or not kw.strip():
                continue
            res = sanitize_outbound_query(kw, private_terms=terms, allow_empty=True)
            if res.sanitized_query:
                safe_keywords.append(res.sanitized_query)
    if not safe_keywords:
        safe_keywords = _extract_general_keywords(project_goal, terms, max_tokens=6)
    kw_phrase = " ".join(safe_keywords[:6]).strip()

    default_primary, default_counter = _TRIGGER_DEFAULT_QUERIES[trigger_reason]
    primary_raw = f"{kw_phrase} {default_primary}".strip() if kw_phrase else default_primary
    counter_raw = f"{kw_phrase} {' '.join(_COUNTER_EVIDENCE_TERMS)} {default_counter}".strip()

    # Keep issue text strictly sanitized before forming a generalized follow-up query.
    issue_fragments: list[str] = []
    for raw_issue in issues or []:
        if not isinstance(raw_issue, str) or not raw_issue.strip():
            continue
        res = sanitize_outbound_query(raw_issue, private_terms=terms, allow_empty=True)
        if res.sanitized_query:
            issue_fragments.extend(_extract_general_keywords(res.sanitized_query, terms, max_tokens=4))
    issue_phrase = " ".join(dict.fromkeys(issue_fragments[:6]))

    if trigger_reason == "repeated_translation_error":
        primary_q_text = (
            "How to reduce terminology errors while preserving conversational fluency "
            f"for goal: {sanitize_outbound_query(project_goal, private_terms=terms, allow_empty=True).sanitized_query or 'translation quality'}?"
        )
        counter_q_text = (
            "Which studies report negative results, fluency degradation, or failure modes "
            "for terminology-constrained translation methods?"
        )
    elif trigger_reason == "contradiction":
        primary_q_text = (
            "What conditions explain conflicting empirical findings relevant to "
            f"{sanitize_outbound_query(project_goal, private_terms=terms, allow_empty=True).sanitized_query or 'the project goal'}?"
        )
        counter_q_text = (
            "Which ablation or reproduction studies report counter-evidence, "
            "contradictions, or failure modes?"
        )
    else:
        primary_q_text = (
            "What peer-reviewed or reproducible evidence addresses the gap in "
            f"{sanitize_outbound_query(project_goal, private_terms=terms, allow_empty=True).sanitized_query or 'the project goal'}?"
        )
        counter_q_text = (
            "Are there negative results, limitations, or failure modes contradicting "
            "this approach under similar constraints?"
        )

    primary_sanitized = sanitize_outbound_query(primary_raw, private_terms=terms)
    counter_sanitized = sanitize_outbound_query(counter_raw, private_terms=terms)

    questions: list[dict[str, Any]] = [
        {
            "question_id": f"q-{sha256(('primary:' + primary_sanitized.sanitized_query).encode()).hexdigest()[:10]}",
            "focus": "primary_solution",
            "trigger_reason": trigger_reason,
            "question": primary_q_text,
            "generalized_query": primary_sanitized.sanitized_query,
            "sanitized_query_audit": primary_sanitized.to_dict(),
            "counter_evidence_terms": [],
        },
        {
            "question_id": f"q-{sha256(('counter:' + counter_sanitized.sanitized_query).encode()).hexdigest()[:10]}",
            "focus": "counter_evidence",
            "trigger_reason": trigger_reason,
            "question": counter_q_text,
            "generalized_query": counter_sanitized.sanitized_query,
            "sanitized_query_audit": counter_sanitized.to_dict(),
            "counter_evidence_terms": list(_COUNTER_EVIDENCE_TERMS),
        },
    ]

    if issue_phrase:
        gap_sanitized = sanitize_outbound_query(
            f"{kw_phrase} {issue_phrase} evaluation limitations".strip(),
            private_terms=terms,
            allow_empty=True,
        )
        if gap_sanitized.sanitized_query:
            questions.append(
                {
                    "question_id": f"q-{sha256(('gap:' + gap_sanitized.sanitized_query).encode()).hexdigest()[:10]}",
                    "focus": "evaluation_gap",
                    "trigger_reason": trigger_reason,
                    "question": f"What evidence evaluates or refutes the recurring issue ({issue_phrase})?",
                    "generalized_query": gap_sanitized.sanitized_query,
                    "sanitized_query_audit": gap_sanitized.to_dict(),
                    "counter_evidence_terms": ["limitations"],
                }
            )

    return {
        "trigger_reason": trigger_reason,
        "generated_at": _now_iso(),
        "background_loop_started": False,
        "counter_evidence_included": True,
        "questions": questions,
    }


def detect_prompt_injection(*texts: str) -> tuple[bool, list[str]]:
    """Inspect untrusted document text for prompt-injection / command imperatives."""
    combined = "\n".join(t for t in texts if isinstance(t, str) and t)
    if not combined:
        return False, []
    warnings: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(combined):
            warnings.append(label)
    return bool(warnings), warnings


def _scrub_untrusted_text(text: str) -> str:
    """Keep factual summary data while neutralizing imperative command tokens."""
    if not text:
        return ""
    scrubbed = text
    for label, pattern in _INJECTION_PATTERNS:
        scrubbed = pattern.sub(f"[untrusted:{label}]", scrubbed)
    return _normalize_whitespace(scrubbed)


def _validate_source_ref(raw_ref: Any, candidate: dict[str, Any], workspace_root: Path) -> tuple[str, str, str]:
    """Return `(source_ref, link_status, detail)` without making network calls."""
    if candidate.get("broken") is True:
        return str(raw_ref or "").strip(), "broken", "Source marked broken."
    status_hint = str(candidate.get("link_status") or "").strip().lower()
    if status_hint in {"broken", "unreachable", "dead", "not_found", "http_error"}:
        return str(raw_ref or "").strip(), "broken", f"Link status reported as '{status_hint}'."
    http_status = candidate.get("http_status")
    if isinstance(http_status, int) and http_status >= 400:
        return str(raw_ref or "").strip(), "broken", f"HTTP status {http_status}."

    ref = str(raw_ref or "").strip()
    if not ref:
        return "", "missing", "Missing source_ref."

    lowered = ref.lower()
    if lowered.startswith(_FORBIDDEN_URL_SCHEMES):
        return ref, "broken", "Forbidden URL scheme rejected."

    if lowered.startswith(("http://", "https://")):
        if not _valid_http_url(ref):
            return ref, "broken", "Malformed HTTP/HTTPS URL."
        return ref, "ok", "Valid HTTP/HTTPS reference (not fetched offline)."

    # Local workspace path validation (no traversal, no symlinks, no .secrets).
    try:
        path = Path(ref)
        if _is_forbidden_path(path):
            return ref, "broken", "Restricted .secrets path rejected."
        resolved = workspace_path(path, workspace_root)
    except (MapValidationError, OSError, ValueError):
        return ref, "broken", "Local source path escapes workspace or is invalid."
    if resolved.is_symlink():
        return ref, "broken", "Symlink local source rejected."
    if not resolved.exists():
        return ref, "broken", "Local source file does not exist."
    return str(resolved), "ok", "Verified local workspace reference."


def _classify_stance(candidate: dict[str, Any], combined_text: str) -> str:
    explicit = str(candidate.get("stance") or "").strip().lower()
    if explicit in VALID_STANCES:
        return explicit
    low = combined_text.lower()
    # Ignore negated degradation statements such as "minimal fluency degradation".
    counter_text = re.sub(
        r"\b(?:minimal|no|without|negligible|zero)\s+(?:\w+\s+)?degradation\b",
        " ",
        low,
    )
    has_counter = any(h in counter_text for h in _COUNTER_HINTS)
    has_support = any(h in low for h in _SUPPORT_HINTS)
    if has_counter and has_support:
        return "mixed"
    if has_counter:
        return "counter_evidence"
    if has_support:
        return "supporting"
    return "inconclusive"


def _compute_scores(
    candidate: dict[str, Any],
    *,
    query_tokens: set[str],
    title: str,
    abstract: str,
    body: str,
    sections_read: list[str],
    abstract_only: bool,
    stance: str,
    prompt_injection_detected: bool,
) -> tuple[float, float, float]:
    raw_rel = candidate.get("relevance_score")
    if isinstance(raw_rel, (int, float)) and not isinstance(raw_rel, bool) and math.isfinite(float(raw_rel)):
        relevance = max(0.0, min(1.0, float(raw_rel)))
    else:
        doc_tokens = set(_tokenize(f"{title} {abstract} {body}"))
        if query_tokens:
            overlap = len(doc_tokens & query_tokens)
            relevance = min(1.0, overlap / max(1, min(len(query_tokens), 6)))
            if stance == "counter_evidence" and overlap >= 1:
                relevance = min(1.0, relevance + 0.1)
        else:
            relevance = 0.5 if (abstract or body) else 0.2

    raw_qual = candidate.get("evidence_quality_score")
    if isinstance(raw_qual, (int, float)) and not isinstance(raw_qual, bool) and math.isfinite(float(raw_qual)):
        quality = max(0.0, min(1.0, float(raw_qual)))
    else:
        quality = 0.25 if not abstract_only else 0.18
        sec_set = {s.lower() for s in sections_read}
        rich_sections = sec_set & {"method", "methods", "experiments", "results", "ablation", "limitations", "evaluation"}
        quality += min(0.35, 0.08 * len(rich_sections))
        if _METRIC_NUMBER_RE.search(f"{abstract} {body}"):
            quality += 0.15
        if candidate.get("model_hardware_differences"):
            quality += 0.1
        if candidate.get("relevant_evidence"):
            quality += 0.1
        if abstract_only:
            quality = min(quality, 0.45)
        if sections_read == ["title_only"]:
            quality = min(quality, 0.2)
    if prompt_injection_detected:
        quality = max(0.05, quality - 0.15)

    relevance = round(relevance, 4)
    quality = round(max(0.0, min(1.0, quality)), 4)
    rank_score = round(0.55 * relevance + 0.45 * quality, 4)
    return relevance, quality, rank_score


def _normalize_sections_read(candidate: dict[str, Any], abstract: str, body: str) -> tuple[list[str], bool]:
    raw_sections = candidate.get("sections_read")
    sections: list[str] = []
    if isinstance(raw_sections, list):
        sections = [str(s).strip().lower() for s in raw_sections if isinstance(s, str) and s.strip()]
    if not sections:
        if body.strip():
            sections = ["body"]
        elif abstract.strip():
            sections = ["abstract"]
        else:
            sections = ["title_only"]

    hint = candidate.get("abstract_only")
    only_abstract_sections = all(s in _ABSTRACT_ONLY_SECTIONS for s in sections)
    abstract_only = bool(hint is True or only_abstract_sections or (not body.strip() and set(sections) <= _ABSTRACT_ONLY_SECTIONS))
    return sections, abstract_only


def _is_dismissed(
    dismissed_ctx: dict[str, Any],
    base_paper_id: str,
    content_hash: str,
) -> dict[str, Any] | None:
    if base_paper_id and f"paper_id:{base_paper_id}" in dismissed_ctx:
        return dismissed_ctx[f"paper_id:{base_paper_id}"]
    if content_hash and f"content:{content_hash}" in dismissed_ctx:
        return dismissed_ctx[f"content:{content_hash}"]
    return None


def _load_local_batch_candidates(workspace_root: Path, project_id: str) -> list[dict[str, Any]]:
    """Read existing DF-152 batch items as local library candidates (offline only)."""
    try:
        batch = get_batch(workspace_root, project_id)
    except (FileNotFoundError, OSError, ValueError):
        return []
    items: list[dict[str, Any]] = []
    for item in batch.get("items", []):
        if item.get("status") not in {"ingested", "pending_fetch"}:
            continue
        items.append(
            {
                "paper_id": item.get("paper_id") or item.get("item_id"),
                "version": item.get("version", 1),
                "title": item.get("title") or item.get("display_name") or "",
                "source_ref": item.get("source_ref") or "",
                "source_scope": "local",
                "abstract": " ".join(item.get("warnings") or []),
                "body": "",
                "sections_read": ["metadata"] if item.get("status") == "pending_fetch" else ["abstract"],
                "abstract_only": True,
                "existing_batch_item_id": item.get("item_id"),
                "content_sha256_override": item.get("content_sha256"),
                "open_questions": ["Already tracked in project DF-152 batch."],
            }
        )
    return items


def _find_proposal(ledger: dict[str, Any], proposal_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    for session in reversed(ledger.get("sessions", [])):
        for proposal in session.get("proposals", []):
            if proposal.get("proposal_id") == proposal_id:
                return session, proposal
    raise KeyError(f"Unknown proposal_id: {proposal_id}")


def _process_candidates(
    raw_candidates: list[dict[str, Any]],
    *,
    workspace_root: Path,
    dismissed_ctx: dict[str, Any],
    query_tokens: set[str],
    min_relevance: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    proposals: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    seen_paper_versions: dict[str, tuple[int | None, str]] = {}
    seen_content: dict[str, str] = {}

    for idx, raw in enumerate(raw_candidates):
        if not isinstance(raw, dict):
            excluded.append(
                {
                    "candidate_id": f"cand-{idx}",
                    "paper_id": "",
                    "title": "",
                    "source_ref": "",
                    "rejection_reason": "invalid_candidate",
                    "detail": f"Expected dict candidate, got {type(raw).__name__}.",
                    "duplicate_of": None,
                    "link_status": "missing",
                    "relevance_score": 0.0,
                }
            )
            continue

        title = _normalize_whitespace(str(raw.get("title") or ""))
        abstract = str(raw.get("abstract") or "").strip()
        body = str(raw.get("body") or raw.get("full_text") or "").strip()
        source_scope = "local" if str(raw.get("source_scope") or "").lower() == "local" else "external"
        raw_ref = raw.get("source_ref") or raw.get("url") or raw.get("path") or ""
        source_ref, link_status, link_detail = _validate_source_ref(raw_ref, raw, workspace_root)
        base_paper_id, version = _normalize_paper_identity(raw)
        content_hash = _content_fingerprint(title, abstract, body)
        sections_read, abstract_only = _normalize_sections_read(raw, abstract, body)

        raw_evidence = raw.get("relevant_evidence")
        if isinstance(raw_evidence, list):
            evidence_text = "; ".join(str(x).strip() for x in raw_evidence if str(x).strip())
        else:
            evidence_text = str(raw_evidence or "").strip()
        raw_hw = str(raw.get("model_hardware_differences") or "").strip()
        raw_open = raw.get("open_questions")
        open_questions = [str(q).strip() for q in raw_open if str(q).strip()] if isinstance(raw_open, list) else (
            [str(raw_open).strip()] if raw_open else []
        )

        injection_detected, injection_warnings = detect_prompt_injection(
            title, abstract, body, evidence_text, raw_hw, " ".join(open_questions)
        )
        combined_text = f"{title} {abstract} {body} {evidence_text}"
        stance = _classify_stance(raw, combined_text)
        rel_score, qual_score, rank_score = _compute_scores(
            raw,
            query_tokens=query_tokens,
            title=title,
            abstract=abstract,
            body=body,
            sections_read=sections_read,
            abstract_only=abstract_only,
            stance=stance,
            prompt_injection_detected=injection_detected,
        )

        proposal_id = "prop-" + sha256(
            f"{base_paper_id}|v{version or 0}|{content_hash[:16]}|{source_scope}".encode()
        ).hexdigest()[:12]

        rejection_base: dict[str, Any] = {
            "candidate_id": proposal_id,
            "paper_id": base_paper_id,
            "version": version,
            "title": _scrub_untrusted_text(title),
            "source_ref": source_ref,
            "source_scope": source_scope,
            "link_status": link_status,
            "stance": stance,
            "relevance_score": rel_score,
        }

        # 1. Source link checks
        if link_status == "missing":
            excluded.append({**rejection_base, "rejection_reason": "missing_source_ref", "detail": link_detail, "duplicate_of": None})
            continue
        if link_status != "ok":
            excluded.append({**rejection_base, "rejection_reason": "broken_link", "detail": link_detail, "duplicate_of": None})
            continue

        # 2. Previously dismissed in this context
        dismissal = _is_dismissed(dismissed_ctx, base_paper_id, content_hash)
        if dismissal is not None:
            excluded.append(
                {
                    **rejection_base,
                    "rejection_reason": "previously_dismissed",
                    "detail": f"Previously dismissed in this context by '{dismissal.get('actor', 'unknown')}'.",
                    "duplicate_of": dismissal.get("proposal_id"),
                }
            )
            continue

        # 3. Duplicate paper ID / version check
        supersedes_version: int | None = None
        if base_paper_id and base_paper_id in seen_paper_versions:
            prev_ver, prev_prop_id = seen_paper_versions[base_paper_id]
            if prev_ver == version and version is not None:
                excluded.append(
                    {
                        **rejection_base,
                        "rejection_reason": "duplicate_version",
                        "detail": f"Exact duplicate of {base_paper_id} version {version}.",
                        "duplicate_of": prev_prop_id,
                    }
                )
                continue
            if version is None or (prev_ver is not None and version <= prev_ver):
                excluded.append(
                    {
                        **rejection_base,
                        "rejection_reason": "duplicate_paper_id",
                        "detail": f"Duplicate paper ID {base_paper_id} (existing version {prev_ver}).",
                        "duplicate_of": prev_prop_id,
                    }
                )
                continue
            # Strictly newer version of same paper ID is retained and tracked.
            supersedes_version = prev_ver

        # 4. Duplicate content fingerprint check
        if content_hash in seen_content:
            excluded.append(
                {
                    **rejection_base,
                    "rejection_reason": "duplicate_content",
                    "detail": "Normalized title/abstract/body SHA-256 matches an already accepted candidate.",
                    "duplicate_of": seen_content[content_hash],
                }
            )
            continue

        # 5. Low relevance threshold
        if rel_score < min_relevance:
            excluded.append(
                {
                    **rejection_base,
                    "rejection_reason": "low_relevance",
                    "detail": f"Relevance score {rel_score:.2f} below threshold {min_relevance:.2f}.",
                    "duplicate_of": None,
                }
            )
            continue

        if base_paper_id:
            seen_paper_versions[base_paper_id] = (version, proposal_id)
        seen_content[content_hash] = proposal_id

        # Never infer implementation details from title/abstract alone.
        implementation_inferred = False
        safe_evidence = _scrub_untrusted_text(evidence_text or abstract[:300])
        safe_title = _scrub_untrusted_text(title)
        safe_hw = _scrub_untrusted_text(raw_hw) or "Unspecified in source."
        safe_open = [_scrub_untrusted_text(q) for q in open_questions]

        if abstract_only:
            safe_open.append(
                "Only abstract/title was read; implementation details are NOT inferred and must be verified from full text."
            )
        if supersedes_version is not None:
            safe_open.append(
                f"Newer version v{version} supersedes previously seen v{supersedes_version}; verify delta before analysis."
            )
        if injection_detected:
            safe_open.append(
                "Untrusted document text contained prompt-injection pattern(s); treated strictly as data with zero commands emitted."
            )

        proposals.append(
            {
                "proposal_id": proposal_id,
                "paper_id": base_paper_id or proposal_id,
                "version": version,
                "supersedes_version": supersedes_version,
                "title": safe_title,
                "source_ref": source_ref,
                "link_status": link_status,
                "source_scope": source_scope,
                "content_hash": content_hash,
                "stance": stance,
                "sections_read": sections_read,
                "abstract_only": abstract_only,
                "implementation_inferred": implementation_inferred,
                "relevant_evidence": safe_evidence,
                "model_hardware_differences": safe_hw,
                "open_questions": safe_open,
                "relevance_score": rel_score,
                "evidence_quality_score": qual_score,
                "rank_score": rank_score,
                "prompt_injection_detected": injection_detected,
                "injection_warnings": injection_warnings,
                "trusted_for_execution": False,
                "emitted_commands": [],
                "existing_batch_item_id": raw.get("existing_batch_item_id"),
            }
        )

    stance_order = {"counter_evidence": 0, "mixed": 1, "supporting": 2, "inconclusive": 3}
    proposals.sort(
        key=lambda p: (
            -float(p["rank_score"]),
            stance_order.get(p["stance"], 4),
            p["proposal_id"],
        )
    )
    return proposals, excluded


def validate_approved_public_keywords(
    public_keywords: list[str] | tuple[str, ...],
    *,
    private_terms: list[str] | None = None,
    client_names: list[str] | None = None,
    internal_snippets: list[str] | None = None,
    max_keywords: int = 6,
    max_keyword_length: int = 100,
) -> list[str]:
    """Validate explicitly user-approved public keywords, failing closed on any leak.

    Unlike `sanitize_outbound_query` (which redacts sensitive tokens), this gate
    REJECTS the entire request if any keyword contains PII, credentials, paths,
    private IPs/hostnames, raw quoted text, code blocks, or caller-supplied
    private terms.
    """
    if (
        not isinstance(public_keywords, (list, tuple))
        or not 1 <= len(public_keywords) <= max_keywords
    ):
        raise PrivacySanitizationError(
            f"Supply 1 to {max_keywords} explicitly approved public keywords."
        )

    terms = _collect_private_terms(private_terms, client_names, internal_snippets)
    validated: list[str] = []
    for raw_kw in public_keywords:
        if not isinstance(raw_kw, str):
            raise PrivacySanitizationError("Approved public keywords must be strings.")
        kw = _normalize_whitespace(raw_kw)
        if not kw or len(kw) > max_keyword_length:
            raise PrivacySanitizationError(
                f"Each approved public keyword must be 1..{max_keyword_length} characters."
            )
        if len(re.findall(r"[A-Za-z0-9]", kw)) < 2:
            raise PrivacySanitizationError(
                "Approved public keyword must contain at least two alphanumeric characters."
            )
        for term in terms:
            if term.lower() in kw.lower():
                raise PrivacySanitizationError(
                    "Approved public keyword contains a private term; external query blocked."
                )
        for category, pattern in _PRIVACY_PATTERNS:
            if pattern.search(kw):
                raise PrivacySanitizationError(
                    f"Approved public keyword rejected by privacy gate ({category})."
                )
        validated.append(kw)
    return validated


def run_supplemental_search(
    workspace_root: Path | str,
    project_id: str,
    *,
    trigger_reason: str,
    project_goal: str,
    context_key: str,
    actor: str = "system",
    issues: list[str] | None = None,
    general_keywords: list[str] | None = None,
    approved_public_keywords: list[str] | None = None,
    require_approved_keywords: bool = False,
    private_terms: list[str] | None = None,
    client_names: list[str] | None = None,
    internal_snippets: list[str] | None = None,
    local_search_fn: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
    external_search_fn: Callable[[str, dict[str, Any]], list[dict[str, Any]]] | None = None,
    network_allowed: bool = False,
    max_calls: int = 3,
    timeout_seconds: float = 10.0,
    min_relevance: float = 0.0,
    include_existing_batch: bool = True,
    expected_revision: int | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Run a local-first, bounded, privacy-sanitized supplemental paper search."""
    pid = _check_id(project_id, "project ID")
    ctx = _check_context_key(context_key)
    actor_name = _require_actor(actor)
    if type(max_calls) is not int or max_calls < 1:
        raise ValueError("max_calls must be an integer >= 1")
    if (
        type(timeout_seconds) not in (int, float)
        or not math.isfinite(float(timeout_seconds))
        or float(timeout_seconds) <= 0
    ):
        raise ValueError("timeout_seconds must be a finite number > 0")
    if type(min_relevance) not in (int, float) or not (0.0 <= float(min_relevance) <= 1.0):
        raise ValueError("min_relevance must be in [0.0, 1.0]")

    terms = _collect_private_terms(private_terms, client_names, internal_snippets)
    validated_approved_keywords: list[str] | None = None
    if network_allowed and external_search_fn is not None:
        if require_approved_keywords and approved_public_keywords is None:
            raise PrivacySanitizationError(
                "External search requires explicitly approved public keywords."
            )
        if approved_public_keywords is not None:
            validated_approved_keywords = validate_approved_public_keywords(
                approved_public_keywords,
                private_terms=terms,
            )
    elif approved_public_keywords is not None:
        validated_approved_keywords = validate_approved_public_keywords(
            approved_public_keywords,
            private_terms=terms,
        )

    root = Path(workspace_root).resolve()
    path = _ledger_path(root, pid)
    lock_path = _ledger_path(root, pid, ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with LocalFileLock(lock_path, timeout=10):
        ledger = _load_ledger_unlocked(path, pid) if path.exists() else _empty_ledger(pid)
        if idempotency_key is not None:
            idem_slot = f"search:{idempotency_key}"
            if idem_slot in ledger["idempotency_index"]:
                return ledger["idempotency_index"][idem_slot]
        if expected_revision is not None and int(ledger["revision"]) != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {ledger['revision']}"
            )
        dismissed_ctx = dict(ledger["dismissed"].get(ctx) or {})

    if validated_approved_keywords is not None:
        question_bundle = generate_research_questions(
            project_goal=" ".join(validated_approved_keywords),
            trigger_reason=trigger_reason,
            issues=None,
            private_terms=terms,
            general_keywords=validated_approved_keywords,
        )
    else:
        question_bundle = generate_research_questions(
            project_goal=project_goal,
            trigger_reason=trigger_reason,
            issues=issues,
            private_terms=terms,
            general_keywords=general_keywords,
        )
    questions = question_bundle["questions"]

    raw_candidates: list[dict[str, Any]] = []
    limits_hit: list[str] = []
    outbound_queries: list[dict[str, Any]] = []
    local_results_count = 0
    external_results_count = 0
    calls_used = 0
    offline_fallback_used = False

    # 1. Local project library FIRST
    if include_existing_batch:
        local_batch = _load_local_batch_candidates(root, pid)
        raw_candidates.extend(local_batch)
        local_results_count += len(local_batch)

    if local_search_fn is not None:
        try:
            local_hits = local_search_fn(
                {
                    "project_id": pid,
                    "context_key": ctx,
                    "trigger_reason": trigger_reason,
                    "questions": questions,
                    "general_keywords": general_keywords or [],
                }
            )
            if isinstance(local_hits, list):
                for hit in local_hits:
                    if isinstance(hit, dict):
                        raw_candidates.append({**hit, "source_scope": "local"})
                        local_results_count += 1
        except (OSError, RuntimeError, ValueError, TypeError) as exc:  # pragma: no cover - defensive fallback
            limits_hit.append(f"local_search_error:{type(exc).__name__}")

    # 2. Optional bounded external search (NEVER called when network_allowed=False)
    if not network_allowed:
        limits_hit.append("network_disabled")
    elif external_search_fn is None:
        limits_hit.append("no_external_provider")
    else:
        start = time.monotonic()
        # Ensure counter-evidence query is always scheduled within budget.
        ordered_questions = sorted(
            questions,
            key=lambda q: 0 if q["focus"] in {"primary_solution", "counter_evidence"} else 1,
        )
        for q in ordered_questions:
            if calls_used >= max_calls:
                limits_hit.append("max_calls_reached")
                break
            elapsed = time.monotonic() - start
            remaining = float(timeout_seconds) - elapsed
            if remaining <= 0:
                limits_hit.append("timeout_exceeded")
                break

            # Defense-in-depth re-sanitization right before crossing the boundary.
            audit = sanitize_outbound_query(q["generalized_query"], private_terms=terms)
            audit_entry = {
                **audit.to_dict(),
                "question_id": q["question_id"],
                "focus": q["focus"],
                "actor": actor_name,
                "context_key": ctx,
            }
            outbound_queries.append(audit_entry)
            calls_used += 1
            try:
                ext_hits = external_search_fn(
                    audit.sanitized_query,
                    {
                        "timeout_seconds": remaining,
                        "call_index": calls_used,
                        "max_calls": max_calls,
                        "focus": q["focus"],
                        "context_key": ctx,
                    },
                )
            except TimeoutError:
                limits_hit.append("timeout_exceeded")
                offline_fallback_used = True
                break
            except (ConnectionError, OSError):
                limits_hit.append("network_error")
                offline_fallback_used = True
                break

            if isinstance(ext_hits, list):
                for hit in ext_hits:
                    if isinstance(hit, dict):
                        raw_candidates.append({**hit, "source_scope": "external"})
                        external_results_count += 1

            if time.monotonic() - start > float(timeout_seconds):
                limits_hit.append("timeout_exceeded")
                break

    # Deduplicate limits_hit preserving order.
    limits_hit = list(dict.fromkeys(limits_hit))

    query_tokens: set[str] = set()
    for q in questions:
        query_tokens.update(_tokenize(q["generalized_query"]))

    proposals, excluded = _process_candidates(
        raw_candidates,
        workspace_root=root,
        dismissed_ctx=dismissed_ctx,
        query_tokens=query_tokens,
        min_relevance=float(min_relevance),
    )

    if offline_fallback_used:
        status = "offline_fallback"
    elif "max_calls_reached" in limits_hit or "timeout_exceeded" in limits_hit:
        status = "budget_exhausted"
    elif not proposals:
        status = "no_results"
    elif not network_allowed or external_search_fn is None:
        status = "local_only"
    else:
        status = "ok"

    now = _now_iso()
    session_id = "srch-" + sha256(
        f"{pid}|{ctx}|{now}|{calls_used}|{len(proposals)}".encode()
    ).hexdigest()[:12]

    counter_evidence_ids = [
        p["proposal_id"] for p in proposals if p["stance"] == "counter_evidence"
    ]
    supporting_ids = [p["proposal_id"] for p in proposals if p["stance"] == "supporting"]
    abstract_only_ids = [p["proposal_id"] for p in proposals if p["abstract_only"]]

    halted_preserved = _halted_groups_snapshot(root, pid)

    session_record: dict[str, Any] = {
        "session_id": session_id,
        "project_id": pid,
        "context_key": ctx,
        "actor": actor_name,
        "trigger_reason": trigger_reason,
        "status": status,
        "limits_hit": limits_hit,
        "network_allowed": bool(network_allowed),
        "approved_keywords_only": validated_approved_keywords is not None,
        "halted_groups_preserved": halted_preserved,
        "calls_used": calls_used,
        "max_calls": max_calls,
        "timeout_seconds": float(timeout_seconds),
        "local_results_count": local_results_count,
        "external_results_count": external_results_count,
        "questions": questions,
        "outbound_queries": outbound_queries,
        "proposals": proposals,
        "excluded_candidates": excluded,
        "counter_evidence_proposal_ids": counter_evidence_ids,
        "counter_evidence_surfaced": bool(counter_evidence_ids),
        "supporting_proposal_ids": supporting_ids,
        "abstract_only_proposal_ids": abstract_only_ids,
        "executed_code": False,
        "background_loop_started": False,
        "auto_unlocked_halted_groups": False,
        "replaced_approved_plan": False,
        "emitted_commands": [],
        "created_at": now,
    }

    with LocalFileLock(lock_path, timeout=10):
        ledger = _load_ledger_unlocked(path, pid) if path.exists() else _empty_ledger(pid)
        if idempotency_key is not None:
            idem_slot = f"search:{idempotency_key}"
            if idem_slot in ledger["idempotency_index"]:
                return ledger["idempotency_index"][idem_slot]
        if expected_revision is not None and int(ledger["revision"]) != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {ledger['revision']}"
            )
        ledger["sessions"].append(session_record)
        for entry in outbound_queries:
            ledger["audit_outbound_queries"].append({**entry, "session_id": session_id})
        ledger["revision"] = int(ledger["revision"]) + 1
        ledger["updated_at"] = now
        ledger["history"].append(
            {
                "action": "search",
                "session_id": session_id,
                "context_key": ctx,
                "actor": actor_name,
                "status": status,
                "limits_hit": limits_hit,
                "idempotency_key": idempotency_key,
                "timestamp": now,
            }
        )
        result = {**session_record, "revision": ledger["revision"]}
        if idempotency_key is not None:
            ledger["idempotency_index"][f"search:{idempotency_key}"] = result
        _write_ledger(path, ledger)

    return result


def view_proposal_source(
    workspace_root: Path | str,
    project_id: str,
    proposal_id: str,
    *,
    actor: str = "user",
    idempotency_key: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Record a view-source action and return verified safe source metadata."""
    pid = _check_id(project_id, "project ID")
    actor_name = _require_actor(actor)
    root = Path(workspace_root).resolve()
    path = _ledger_path(root, pid)
    lock_path = _ledger_path(root, pid, ".lock")

    with LocalFileLock(lock_path, timeout=10):
        if not path.exists():
            raise FileNotFoundError(f"Unknown supplemental ledger: {pid}")
        ledger = _load_ledger_unlocked(path, pid)
        if idempotency_key is not None:
            idem_slot = f"view_source:{idempotency_key}"
            if idem_slot in ledger["idempotency_index"]:
                return ledger["idempotency_index"][idem_slot]
        if expected_revision is not None and int(ledger["revision"]) != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {ledger['revision']}"
            )
        session, proposal = _find_proposal(ledger, proposal_id)
        now = _now_iso()
        ledger["revision"] = int(ledger["revision"]) + 1
        ledger["updated_at"] = now
        event = {
            "action": "view_source",
            "proposal_id": proposal_id,
            "paper_id": proposal["paper_id"],
            "context_key": session["context_key"],
            "actor": actor_name,
            "idempotency_key": idempotency_key,
            "timestamp": now,
        }
        ledger["viewed"].append(event)
        ledger["history"].append(event)
        result = {
            "status": "ok",
            "proposal_id": proposal_id,
            "paper_id": proposal["paper_id"],
            "title": proposal["title"],
            "source_ref": proposal["source_ref"],
            "source_scope": proposal["source_scope"],
            "link_status": proposal["link_status"],
            "sections_read": proposal["sections_read"],
            "abstract_only": proposal["abstract_only"],
            "implementation_inferred": proposal["implementation_inferred"],
            "prompt_injection_detected": proposal["prompt_injection_detected"],
            "injection_warnings": proposal["injection_warnings"],
            "executed_code": False,
            "actor": actor_name,
            "revision": ledger["revision"],
        }
        if idempotency_key is not None:
            ledger["idempotency_index"][f"view_source:{idempotency_key}"] = result
        _write_ledger(path, ledger)
    return result


def dismiss_proposal(
    workspace_root: Path | str,
    project_id: str,
    proposal_id: str,
    *,
    context_key: str | None = None,
    actor: str = "user",
    reason: str = "",
    idempotency_key: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Dismiss a proposal for a specific context so it is never re-suggested there."""
    pid = _check_id(project_id, "project ID")
    actor_name = _require_actor(actor)
    root = Path(workspace_root).resolve()
    path = _ledger_path(root, pid)
    lock_path = _ledger_path(root, pid, ".lock")

    with LocalFileLock(lock_path, timeout=10):
        if not path.exists():
            raise FileNotFoundError(f"Unknown supplemental ledger: {pid}")
        ledger = _load_ledger_unlocked(path, pid)
        if idempotency_key is not None:
            idem_slot = f"dismiss:{idempotency_key}"
            if idem_slot in ledger["idempotency_index"]:
                return ledger["idempotency_index"][idem_slot]
        if expected_revision is not None and int(ledger["revision"]) != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {ledger['revision']}"
            )
        session, proposal = _find_proposal(ledger, proposal_id)
        ctx = _check_context_key(context_key or session["context_key"])
        now = _now_iso()
        record = {
            "proposal_id": proposal_id,
            "paper_id": proposal["paper_id"],
            "content_hash": proposal["content_hash"],
            "context_key": ctx,
            "actor": actor_name,
            "reason": str(reason or "").strip(),
            "dismissed_at": now,
        }
        ctx_bucket = ledger["dismissed"].setdefault(ctx, {})
        if proposal.get("paper_id"):
            ctx_bucket[f"paper_id:{proposal['paper_id']}"] = record
        if proposal.get("content_hash"):
            ctx_bucket[f"content:{proposal['content_hash']}"] = record

        ledger["revision"] = int(ledger["revision"]) + 1
        ledger["updated_at"] = now
        ledger["history"].append(
            {
                "action": "dismiss",
                "proposal_id": proposal_id,
                "paper_id": proposal["paper_id"],
                "context_key": ctx,
                "actor": actor_name,
                "reason": record["reason"],
                "idempotency_key": idempotency_key,
                "timestamp": now,
            }
        )
        result = {
            "status": "dismissed",
            "proposal_id": proposal_id,
            "paper_id": proposal["paper_id"],
            "context_key": ctx,
            "actor": actor_name,
            "suppressed_in_same_context": True,
            "executed_code": False,
            "revision": ledger["revision"],
        }
        if idempotency_key is not None:
            ledger["idempotency_index"][f"dismiss:{idempotency_key}"] = result
        _write_ledger(path, ledger)
    return result


def _halted_groups_snapshot(workspace_root: Path, project_id: str) -> list[str]:
    """Read-only snapshot of halted/paused DF-155 groups so we never mutate or unlock them."""
    try:
        conflict_ledger = load_conflict_ledger(workspace_root, project_id)
    except (FileNotFoundError, OSError, ValueError):
        return []
    halted: set[str] = set()
    for entry in (conflict_ledger.get("conflicts") or {}).values():
        if not isinstance(entry, dict):
            continue
        if (
            entry.get("status") not in {"halted", "paused"}
            and entry.get("active_mode") != MODE_A
        ):
            continue
        for gid in entry.get("halted_groups") or []:
            if isinstance(gid, str) and gid:
                halted.add(gid)
        fallback_gid = str(
            entry.get("group_id") or (entry.get("conflict") or {}).get("group_id") or ""
        )
        if fallback_gid:
            halted.add(fallback_gid)
    return sorted(halted)


def propose_local_supplemental_searches(
    workspace_root: Path | str,
    project_id: str,
    *,
    project_goal: str,
    missing_evidence: list[str] | None = None,
    conflicts: list[str] | None = None,
    repeated_translation_errors: list[str] | None = None,
    error_repeat_threshold: int = 2,
    context_prefix: str = "proactive",
    actor: str = "system",
    auto_run_local: bool = False,
    local_search_fn: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
    private_terms: list[str] | None = None,
    client_names: list[str] | None = None,
    internal_snippets: list[str] | None = None,
) -> dict[str, Any]:
    """Deterministically propose offline local supplemental searches from triggers.

    Triggers when (1) evidence is missing, (2) sources/hypotheses conflict (including
    active halted/paused entries in the DF-155 conflict ledger), or (3) repeated
    translation errors reach `error_repeat_threshold`.

    Never sends external network requests, never starts a background loop, and never
    modifies or unlocks halted/paused conflict groups.
    """
    pid = _check_id(project_id, "project ID")
    ctx_prefix = _check_context_key(context_prefix)
    actor_name = _require_actor(actor)
    if not isinstance(project_goal, str) or not project_goal.strip():
        raise ValueError("project_goal must be a non-empty string")
    if type(error_repeat_threshold) is not int or error_repeat_threshold < 1:
        raise ValueError("error_repeat_threshold must be an integer >= 1")

    root = Path(workspace_root).resolve()
    halted_preserved = _halted_groups_snapshot(root, pid)

    missing_items = [
        x.strip() for x in (missing_evidence or []) if isinstance(x, str) and x.strip()
    ]
    conflict_items = [
        x.strip() for x in (conflicts or []) if isinstance(x, str) and x.strip()
    ]
    error_items = [
        x.strip()
        for x in (repeated_translation_errors or [])
        if isinstance(x, str) and x.strip()
    ]

    triggers: list[tuple[str, list[str], str]] = []
    if missing_items:
        triggers.append(
            (
                "missing_evidence",
                missing_items,
                f"{len(missing_items)} missing evidence item(s) detected.",
            )
        )
    if conflict_items or halted_preserved:
        reason_parts: list[str] = []
        if conflict_items:
            reason_parts.append(f"{len(conflict_items)} conflict(s) reported")
        if halted_preserved:
            reason_parts.append(
                f"{len(halted_preserved)} halted/paused group(s) preserved read-only"
            )
        triggers.append(
            ("contradiction", conflict_items, "; ".join(reason_parts) + ".")
        )
    if len(error_items) >= error_repeat_threshold:
        triggers.append(
            (
                "repeated_translation_error",
                error_items,
                f"{len(error_items)} translation error(s) reached threshold {error_repeat_threshold}.",
            )
        )

    terms = _collect_private_terms(private_terms, client_names, internal_snippets)
    suggestions: list[dict[str, Any]] = []
    for reason, issues, summary in triggers:
        ctx_key = f"{ctx_prefix}:{reason}"
        q_bundle = generate_research_questions(
            project_goal=project_goal,
            trigger_reason=reason,
            issues=issues,
            private_terms=terms,
        )
        local_result: dict[str, Any] | None = None
        if auto_run_local:
            local_result = run_supplemental_search(
                root,
                pid,
                trigger_reason=reason,
                project_goal=project_goal,
                context_key=ctx_key,
                actor=actor_name,
                issues=issues,
                private_terms=terms,
                local_search_fn=local_search_fn,
                external_search_fn=None,
                network_allowed=False,
            )
        suggestions.append(
            {
                "trigger_reason": reason,
                "context_key": ctx_key,
                "evidence_summary": summary,
                "recommended_operation": "sources-search",
                "network_allowed": False,
                "requires_human_approval_for_external": True,
                "questions": q_bundle["questions"],
                "local_search_result": local_result,
            }
        )

    return {
        "project_id": pid,
        "triggered": bool(suggestions),
        "trigger_reasons": [s["trigger_reason"] for s in suggestions],
        "suggestions": suggestions,
        "halted_groups_preserved": halted_preserved,
        "network_allowed": False,
        "external_queries_sent": 0,
        "auto_unlocked_halted_groups": False,
        "background_loop_started": False,
        "executed_code": False,
        "generated_at": _now_iso(),
    }


def add_proposal_to_analysis(
    workspace_root: Path | str,
    project_id: str,
    proposal_id: str,
    *,
    affected_item_ids: list[str] | None = None,
    actor: str = "user",
    idempotency_key: str | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Ingest a chosen proposal via DF-152 and selectively invalidate DF-153 groups.

    Never executes code, downloads remote source, replaces approved plans, or
    auto-unlocks halted DF-155 groups.
    """
    pid = _check_id(project_id, "project ID")
    actor_name = _require_actor(actor)
    root = Path(workspace_root).resolve()
    path = _ledger_path(root, pid)
    lock_path = _ledger_path(root, pid, ".lock")

    with LocalFileLock(lock_path, timeout=10):
        if not path.exists():
            raise FileNotFoundError(f"Unknown supplemental ledger: {pid}")
        ledger = _load_ledger_unlocked(path, pid)
        if idempotency_key is not None:
            idem_slot = f"add_to_analysis:{idempotency_key}"
            if idem_slot in ledger["idempotency_index"]:
                return ledger["idempotency_index"][idem_slot]
        if expected_revision is not None and int(ledger["revision"]) != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {ledger['revision']}"
            )
        session, proposal = _find_proposal(ledger, proposal_id)
        if proposal.get("link_status") != "ok":
            raise ValueError(
                f"Cannot add proposal '{proposal_id}' with link_status='{proposal.get('link_status')}'."
            )

        safe_batch_paper_id = (
            re.sub(r"[^\w.-]+", "-", str(proposal.get("paper_id") or proposal_id)).strip(".-")
            or proposal_id
        )
        note_lines = [
            f"Title: {proposal['title']}",
            f"Paper ID: {proposal['paper_id']}",
            f"Source: {proposal['source_ref']}",
            f"Stance: {proposal['stance']}",
            f"Sections read: {', '.join(proposal['sections_read'])}",
            f"Abstract only: {proposal['abstract_only']}",
            f"Relevant evidence: {proposal['relevant_evidence']}",
            f"Model/hardware differences: {proposal['model_hardware_differences']}",
        ]
        if proposal.get("open_questions"):
            note_lines.append(f"Open questions: {' | '.join(proposal['open_questions'])}")
        source_entry: dict[str, Any] = {
            "kind": "note",
            "title": proposal["title"] or proposal_id,
            "source": proposal["source_ref"],
            "url": proposal["source_ref"] if _valid_http_url(proposal["source_ref"]) else "",
            "paper_id": safe_batch_paper_id,
            "text": "\n".join(note_lines),
        }

        # 1. Ingest metadata note through DF-152 (no arbitrary code download or execution).
        batch_result = ingest_batch_sources(root, pid, [source_entry])

        # 2. Selectively invalidate ONLY the affected DF-153 compatibility item(s)/group(s).
        affected_groups: set[str] = set()
        unaffected_groups: set[str] = set()
        try:
            plan_before = get_compatibility_plan(root, pid)
        except (FileNotFoundError, OSError, ValueError):
            plan_before = None

        if plan_before is not None and affected_item_ids:
            target_items = [i.strip() for i in affected_item_ids if isinstance(i, str) and i.strip()]
            existing_methods = plan_before.get("methods", [])
            for item_id in target_items:
                matching = [m for m in existing_methods if m.get("item_id") == item_id]
                if not matching:
                    continue
                new_ver = max(int(m.get("source_version", 1)) for m in matching) + 1
                existing_shas = {m.get("source_sha256") for m in matching}
                new_sha = proposal["content_hash"]
                if new_sha in existing_shas:
                    new_sha = sha256(f"{new_sha}:supplemental:{proposal_id}".encode()).hexdigest()
                invalidate_compatibility_for_item(
                    root,
                    pid,
                    item_id,
                    new_version=new_ver,
                    new_sha256=new_sha,
                )

            plan_after = get_compatibility_plan(root, pid)
            before_verdicts = {
                g["group_id"]: g.get("verdict") for g in plan_before.get("groups", [])
            }
            for g in plan_after.get("groups", []):
                gid = g["group_id"]
                if g.get("verdict") == "stale" and before_verdicts.get(gid) != "stale":
                    affected_groups.add(gid)
                else:
                    unaffected_groups.add(gid)
        elif plan_before is not None:
            for g in plan_before.get("groups", []):
                unaffected_groups.add(g["group_id"])

        halted_preserved = _halted_groups_snapshot(root, pid)

        now = _now_iso()
        ledger["revision"] = int(ledger["revision"]) + 1
        ledger["updated_at"] = now
        batch_item_ids = [r["item_id"] for r in batch_result.get("results", [])]
        record = {
            "action": "add_to_analysis",
            "proposal_id": proposal_id,
            "paper_id": proposal["paper_id"],
            "context_key": session["context_key"],
            "batch_revision": batch_result["revision"],
            "batch_item_ids": batch_item_ids,
            "affected_item_ids": list(affected_item_ids or []),
            "affected_groups": sorted(affected_groups),
            "unaffected_groups": sorted(unaffected_groups),
            "halted_groups_preserved": halted_preserved,
            "actor": actor_name,
            "idempotency_key": idempotency_key,
            "timestamp": now,
        }
        ledger["added_to_analysis"].append(record)
        ledger["history"].append(record)
        result = {
            "status": "added",
            "proposal_id": proposal_id,
            "paper_id": proposal["paper_id"],
            "batch_revision": batch_result["revision"],
            "batch_item_ids": batch_item_ids,
            "affected_groups": sorted(affected_groups),
            "unaffected_groups": sorted(unaffected_groups),
            "halted_groups_preserved": halted_preserved,
            "auto_unlocked_halted_groups": False,
            "executed_code": False,
            "replaced_approved_plan": False,
            "actor": actor_name,
            "revision": ledger["revision"],
        }
        if idempotency_key is not None:
            ledger["idempotency_index"][f"add_to_analysis:{idempotency_key}"] = result
        _write_ledger(path, ledger)

    return result


def get_supplemental_state(workspace_root: Path | str, project_id: str) -> dict[str, Any]:
    """Load the full persisted supplemental search ledger for `project_id`."""
    pid = _check_id(project_id, "project ID")
    path = _ledger_path(workspace_root, pid)
    if not path.exists():
        raise FileNotFoundError(f"Unknown supplemental ledger: {pid}")
    return _load_ledger_unlocked(path, pid)


def list_dismissed_proposals(
    workspace_root: Path | str,
    project_id: str,
    *,
    context_key: str | None = None,
) -> dict[str, Any]:
    """Return dismissed proposal records, optionally filtered by `context_key`."""
    state = get_supplemental_state(workspace_root, project_id)
    dismissed = state.get("dismissed") or {}
    if context_key is not None:
        ctx = _check_context_key(context_key)
        bucket = dismissed.get(ctx) or {}
        # Deduplicate entries indexed under both paper_id and content_hash.
        unique = {rec["proposal_id"]: rec for rec in bucket.values() if isinstance(rec, dict)}
        return {"context_key": ctx, "dismissed": list(unique.values())}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for ctx, bucket in dismissed.items():
        if isinstance(bucket, dict):
            unique = {rec["proposal_id"]: rec for rec in bucket.values() if isinstance(rec, dict)}
            grouped[ctx] = list(unique.values())
    return {"dismissed_by_context": grouped}
