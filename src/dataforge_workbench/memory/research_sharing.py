"""Voluntary, local-only, sanitized research result sharing bundles (DF-158).

Extends DF-157 (``memory/research_memory.py``) with strictly opt-in, redacted,
checksum-verified sharing bundles that never perform network calls.

Core invariants:
- Local-only by default: zero network imports or calls; nothing leaves the
  workspace unless a human explicitly reviews a redacted preview and confirms
  export with the exact SHA-256 ``preview_digest``.
- Cancel/decline (``confirmed=False``) writes ZERO files, directories, locks,
  or export index entries.
- Non-human actors (``actor_kind != "human"``) are rejected on export.
- Preserves scientific honesty: negative/``WORSE`` results,
  ``hypothesis_falsified``, ``limitations``, sanitized ``conditions``,
  ``control_summary``, numeric/bool-only ``metrics``, and explicit
  ``verification_tier`` (``AUTHOR_REPORTED`` vs ``INDEPENDENT_REPRODUCED``).
- Strips raw dataset rows, holdout texts, API keys/tokens/secrets, local user
  paths, emails, private/VPN IPs, and full project memory dumps. If any
  residual sensitive pattern remains after redaction, fails closed with
  ``ShareRedactionError``.
- Receiver inspection validates schema and SHA-256 checksum, compares
  ``local_conditions`` against bundle conditions across hardware, model family,
  dataset domain, eval metric, and verification tier, warns on
  ``AUTHOR_REPORTED`` bundles, and never sets ``auto_execute=True``.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from ..security.paths import atomic_write_text, is_link_metadata, reject_link_ancestors
from ..security.secrets import redact_secret_text
from ..state.locks import LocalFileLock
from .research_memory import (
    _COMPLETED_OUTCOMES,
    _NON_FALSIFYING_OUTCOMES,
    _SECRET_VALUE_RE,
    _SENSITIVE_KEY_RE,
    ErrorClass,
    ExperimentConditions,
    ExperimentOutcome,
    ExperimentRecord,
    ExperimentSource,
    _coerce_enum,
    _utc_now_iso,
    _validate_iso_timestamp,
    _validate_optional_int,
    _validate_safe_id,
)

SHARE_BUNDLE_SCHEMA_VERSION = 1
SHARE_BUNDLE_FORMAT = "dataforge.research_share_bundle"
SHARE_EXPORT_DIR_NAME = "memory/share_exports"
SHARE_EXPORT_LOCK_NAME = ".share_exports.lock"
SHARE_EXPORT_INDEX_NAME = "export_index.json"

_CGNAT_NETWORK = ipaddress.IPv4Network("100.64.0.0/10")
_MAX_SELECTED_RECORDS = 100
_MAX_TEXT_CHARS = 4096
_MAX_TAG_CHARS = 64
_MAX_TAGS = 64
_MAX_LIMITATIONS = 64
_MAX_EVIDENCE_REFS = 128

_CORE_FIELDS: tuple[str, ...] = (
    "conditions",
    "control_summary",
    "metrics",
    "outcome",
    "hypothesis_falsified",
    "limitations",
    "verification_tier",
)

_OPTIONAL_FIELDS: frozenset[str] = frozenset(
    {
        "source",
        "hypothesis",
        "method_tags",
        "error_class",
        "evidence_refs",
        "recorded_at",
        "followup_of",
    }
)

_ALLOWED_INCLUDE_FIELDS: frozenset[str] = frozenset(_CORE_FIELDS) | _OPTIONAL_FIELDS

DEFAULT_INCLUDE_FIELDS: tuple[str, ...] = (
    "conditions",
    "control_summary",
    "metrics",
    "outcome",
    "error_class",
    "hypothesis",
    "hypothesis_falsified",
    "limitations",
    "method_tags",
    "verification_tier",
    "evidence_refs",
    "source",
)

_EXTRA_CONDITION_FIELDS: tuple[str, ...] = (
    "model_family",
    "dataset_domain",
    "eval_metric",
)

_DISALLOWED_DATA_KEY_RE = re.compile(
    r"(raw[_-]?rows?|dataset[_-]?rows?|raw[_-]?dataset|raw[_-]?data|"
    r"training[_-]?rows?|samples?|examples?|holdout|eval[_-]?texts?|"
    r"memory[_-]?dump|full[_-]?memory|project[_-]?memory|seen[_-]?proposal[_-]?keys|"
    r"transcript|chat|messages?|prompts?|completions?|raw[_-]?output|"
    r"api[_-]?key|secret|token|password|passwd|credential|private[_-]?key|authorization|"
    r"email|local[_-]?path|user[_-]?path|host[_-]?name|ip[_-]?address)",
    re.IGNORECASE,
)

_MEMORY_DUMP_KEYS: frozenset[str] = frozenset(
    {
        "seen_proposal_keys",
        "project_memory",
        "full_memory",
        "memory_dump",
    }
)

_UNCLOSED_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----(?![\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----)"
)
_PRIVATE_KEY_MARKER_RE = re.compile(r"BEGIN [A-Z0-9 ]*PRIVATE KEY")
_MINISIGN_SECRET_RE = re.compile(r"minisign\s+encrypted\s+secret\s+key", re.IGNORECASE)

_EXTRA_SECRET_FIELD_RE = re.compile(
    r"""(?i)(?<![\w-])((?:secret|token|passwd|private[_-]?key|credential|auth[_-]?token|"""
    r"""openai[_-]?api[_-]?key|anthropic[_-]?api[_-]?key)["']?\s*[:=]\s*)"""
    r"""(?:(")(?:[^"\\]|\\[\s\S])*(?:"|\Z)|(')(?:[^'\\]|\\[\s\S])*(?:'|\Z)|"""
    r"""(?!\[REDACTED(?:_[A-Z_]+)?\])[^\s"',;}\]]+)"""
)

_EXTRA_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    _SECRET_VALUE_RE,
    re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{12,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9_-]{6,}"),
    re.compile(r"\bKGAT_[A-Za-z0-9_-]{12,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?:ya29\.|1//)[A-Za-z0-9\-._~+/]+=*"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9\-_]{20,}\b"),
    re.compile(r"\bnpm_[A-Za-z0-9]{20,}\b"),
    re.compile(r"https?://[^/\s:@]+:[^/\s@]+@"),
)

_POSIX_USER_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:Users|home)/[^\s\"'`,;)}\]]+")
_WINDOWS_USER_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]+Users[\\/]+[^\s\"'`,;)}\]]+",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_TS_NET_RE = re.compile(
    r"\b[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9\-]+)*\.ts\.net\b",
    re.IGNORECASE,
)
_IPV4_RE = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
_IPV6_LOCAL_RE = re.compile(
    r"(?<![A-Fa-f0-9:])(?:fe80:[A-Fa-f0-9:]*|f[cd][A-Fa-f0-9]{2}:[A-Fa-f0-9:]*|::1)(?![A-Fa-f0-9:])",
    re.IGNORECASE,
)
_HEX_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_RAW_CRED_ASSIGN_RESIDUAL_RE = re.compile(
    r"""(?i)(?<![\w-])(?:api[_-]?key|client_secret|access_token|refresh_token|"""
    r"""password|passwd|hf_token|kaggle_key|kaggle_api_key|kaggle_api_token|"""
    r"""kaggle_token|secret|token|private[_-]?key|credential|auth[_-]?token)"""
    r"""["']?\s*[:=]\s*["']?(?!\[REDACTED(?:_[A-Z_]+)?\])[^\s"',;}\]]+"""
)


class VerificationTier(StrEnum):
    """Explicit trust level for a shared experiment record."""

    AUTHOR_REPORTED = "AUTHOR_REPORTED"
    INDEPENDENT_REPRODUCED = "INDEPENDENT_REPRODUCED"


class RetryRecommendation(StrEnum):
    """Receiving-agent recommendation derived from inspecting a share bundle."""

    SUGGEST_REPRODUCE_FIRST = "SUGGEST_REPRODUCE_FIRST"
    CONDITIONS_MATCH = "CONDITIONS_MATCH"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    INVALID_BUNDLE = "INVALID_BUNDLE"


class ShareRedactionError(ValueError):
    """Raised when unredactable or residual sensitive material prevents sharing."""


class ShareExportError(ValueError):
    """Raised when a local bundle export fails authorization or integrity gates."""


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_private_or_local_ipv4(candidate: str) -> bool:
    try:
        addr = ipaddress.IPv4Address(candidate)
    except ValueError:
        return False
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr in _CGNAT_NETWORK
    )


def _redact_ipv4_matches(text: str) -> tuple[str, bool]:
    changed = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal changed
        raw = match.group(0)
        if _is_private_or_local_ipv4(raw):
            changed = True
            return "[REDACTED_IP]"
        return raw

    return _IPV4_RE.sub(_replace, text), changed


def _redact_text(text: str, categories: set[str]) -> str:
    """Redact known secrets, local paths, emails, and private IPs from free text."""
    if "\x00" in text:
        raise ShareRedactionError("Text contains NUL bytes and cannot be safely redacted")
    if len(text) > _MAX_TEXT_CHARS:
        raise ShareRedactionError(f"Text exceeds maximum share length of {_MAX_TEXT_CHARS} characters")
    if _UNCLOSED_PRIVATE_KEY_RE.search(text):
        raise ShareRedactionError("Unclosed private key block cannot be safely redacted")
    if _MINISIGN_SECRET_RE.search(text):
        raise ShareRedactionError("Minisign secret key material cannot be shared")

    cleaned = redact_secret_text(text)
    if cleaned != text:
        categories.add("secret_token")

    after_fields = _EXTRA_SECRET_FIELD_RE.sub(r"\1\2\3[REDACTED]\2\3", cleaned)
    if after_fields != cleaned:
        categories.add("secret_token")
        cleaned = after_fields

    for pattern in _EXTRA_SECRET_VALUE_PATTERNS:
        after_pat = pattern.sub("[REDACTED_TOKEN]", cleaned)
        if after_pat != cleaned:
            categories.add("secret_token")
            cleaned = after_pat

    after_posix = _POSIX_USER_PATH_RE.sub("[REDACTED_PATH]", cleaned)
    if after_posix != cleaned:
        categories.add("local_path")
        cleaned = after_posix

    after_win = _WINDOWS_USER_PATH_RE.sub("[REDACTED_PATH]", cleaned)
    if after_win != cleaned:
        categories.add("local_path")
        cleaned = after_win

    after_email = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    if after_email != cleaned:
        categories.add("email")
        cleaned = after_email

    after_ts = _TS_NET_RE.sub("[REDACTED_IP]", cleaned)
    if after_ts != cleaned:
        categories.add("private_ip")
        cleaned = after_ts

    after_v4, v4_changed = _redact_ipv4_matches(cleaned)
    if v4_changed:
        categories.add("private_ip")
        cleaned = after_v4

    after_v6 = _IPV6_LOCAL_RE.sub("[REDACTED_IP]", cleaned)
    if after_v6 != cleaned:
        categories.add("private_ip")
        cleaned = after_v6

    return cleaned.strip()


def _find_residual_sensitive_categories(text: str) -> list[str]:
    """Return any sensitive pattern categories still present in serialized text."""
    findings: list[str] = []
    if _PRIVATE_KEY_MARKER_RE.search(text):
        findings.append("private_key")
    if _MINISIGN_SECRET_RE.search(text):
        findings.append("minisign_secret")
    for pattern in _EXTRA_SECRET_VALUE_PATTERNS:
        if pattern.search(text):
            findings.append("secret_token")
            break
    if _RAW_CRED_ASSIGN_RESIDUAL_RE.search(text):
        findings.append("credential_assignment")
    if _POSIX_USER_PATH_RE.search(text) or _WINDOWS_USER_PATH_RE.search(text):
        findings.append("local_path")
    if _EMAIL_RE.search(text):
        findings.append("email")
    if _TS_NET_RE.search(text) or _IPV6_LOCAL_RE.search(text):
        findings.append("private_ip")
    else:
        for match in _IPV4_RE.finditer(text):
            if _is_private_or_local_ipv4(match.group(0)):
                findings.append("private_ip")
                break
    return findings


def _assert_no_residual_secrets(serialized_payload: str) -> None:
    findings = _find_residual_sensitive_categories(serialized_payload)
    if findings:
        joined = ", ".join(dict.fromkeys(findings))
        raise ShareRedactionError(
            f"Residual sensitive pattern detected after redaction ({joined}); refusing to build share bundle"
        )


def _is_sensitive_key(key: str) -> bool:
    return bool(_SENSITIVE_KEY_RE.search(key) or _DISALLOWED_DATA_KEY_RE.search(key))


def _normalize_include_fields(include_fields: Sequence[str] | None) -> tuple[str, ...]:
    if include_fields is None:
        return tuple(sorted(dict.fromkeys((*_CORE_FIELDS, *DEFAULT_INCLUDE_FIELDS))))
    if isinstance(include_fields, (str, bytes)) or not isinstance(include_fields, Sequence):
        raise TypeError("include_fields must be a sequence of field names")
    requested: set[str] = set()
    for item in include_fields:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("include_fields entries must be non-empty strings")
        name = item.strip()
        if _is_sensitive_key(name) or name not in _ALLOWED_INCLUDE_FIELDS:
            raise ShareRedactionError(f"Field {name!r} is not permitted in share bundles")
        requested.add(name)
    return tuple(sorted(requested | set(_CORE_FIELDS)))


def _infer_model_family(base_model_id: str) -> str:
    cleaned = base_model_id.strip().casefold()
    if not cleaned:
        return ""
    leaf = cleaned.rsplit("/", 1)[-1]
    token = re.split(r"[\s_\-:/]+", leaf, maxsplit=1)[0]
    return re.sub(r"[^a-z0-9.]", "", token)


def _sanitize_conditions(
    conditions: ExperimentConditions | Mapping[str, Any] | None,
    categories: set[str],
    *,
    extra_override: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    if conditions is None:
        raw_dict: dict[str, Any] = {}
        extra_raw: Mapping[str, Any] = {}
    elif isinstance(conditions, ExperimentConditions):
        raw_dict = conditions.to_summary_dict()
        extra_raw = conditions.extra
    elif isinstance(conditions, Mapping):
        raw_dict = dict(conditions)
        nested_extra = raw_dict.get("extra")
        extra_raw = nested_extra if isinstance(nested_extra, Mapping) else {}
        for key in list(raw_dict.keys()):
            if _is_sensitive_key(str(key)):
                categories.add("stripped_sensitive_key")
                raw_dict.pop(key, None)
    else:
        raise TypeError("conditions must be an ExperimentConditions instance or mapping")

    sanitized: dict[str, Any] = {}
    for field_name in (
        "hardware_label",
        "dataset_version",
        "base_model_id",
        "base_model_digest",
        "config_digest",
        "branch",
        "baseline_ref",
    ):
        raw_val = raw_dict.get(field_name, "")
        if raw_val is None:
            sanitized[field_name] = ""
        elif isinstance(raw_val, str):
            sanitized[field_name] = _redact_text(raw_val, categories) if raw_val else ""
        else:
            raise TypeError(f"conditions.{field_name} must be a string")

    for int_field in ("vram_mb", "peak_vram_required_mb"):
        sanitized[int_field] = _validate_optional_int(raw_dict.get(int_field), f"conditions.{int_field}")

    for ext_field in _EXTRA_CONDITION_FIELDS:
        candidate = None
        if extra_override and ext_field in extra_override:
            candidate = extra_override[ext_field]
        elif ext_field in raw_dict:
            candidate = raw_dict[ext_field]
        elif ext_field in extra_raw:
            candidate = extra_raw[ext_field]
        if candidate is None:
            sanitized[ext_field] = ""
        elif isinstance(candidate, str):
            sanitized[ext_field] = _redact_text(candidate, categories) if candidate else ""
        else:
            raise TypeError(f"conditions.{ext_field} must be a string")

    if not sanitized["model_family"] and sanitized["base_model_id"]:
        sanitized["model_family"] = _infer_model_family(sanitized["base_model_id"])

    return sanitized


def _sanitize_metrics(
    raw_metrics: Mapping[str, Any] | None,
    categories: set[str],
) -> dict[str, int | float | bool]:
    if raw_metrics is None:
        return {}
    if not isinstance(raw_metrics, Mapping):
        raise TypeError("metrics must be a mapping")
    safe: dict[str, int | float | bool] = {}
    for key, val in sorted(raw_metrics.items()):
        if not isinstance(key, str) or not key.strip() or "\x00" in key or len(key) > 128:
            categories.add("stripped_sensitive_key")
            continue
        clean_key = key.strip()
        if _is_sensitive_key(clean_key):
            categories.add("stripped_sensitive_key")
            continue
        if isinstance(val, (bool, int)) or (isinstance(val, float) and math.isfinite(val)):
            safe[clean_key] = val
        elif isinstance(val, (list, dict, tuple, set)):
            categories.add("stripped_raw_data")
        else:
            categories.add("non_numeric_metric")
    return safe


def _sanitize_evidence_refs(refs: Sequence[str] | None, categories: set[str]) -> list[str]:
    if refs is None:
        return []
    if isinstance(refs, (str, bytes)) or not isinstance(refs, Sequence):
        raise TypeError("evidence_refs must be a sequence of strings")
    cleaned: list[str] = []
    for item in refs[:_MAX_EVIDENCE_REFS]:
        if not isinstance(item, str):
            categories.add("stripped_raw_data")
            continue
        if "holdout" in item.casefold():
            categories.add("stripped_sensitive_key")
            continue
        redacted = _redact_text(item, categories)
        if redacted and redacted not in cleaned:
            cleaned.append(redacted)
    return cleaned


def _sanitize_str_list(
    raw: Sequence[str] | None,
    field_name: str,
    categories: set[str],
    *,
    max_items: int,
    max_chars: int,
    lowercase: bool = False,
) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise TypeError(f"{field_name} must be a sequence of strings")
    result: list[str] = []
    seen: set[str] = set()
    for item in raw[:max_items]:
        if not isinstance(item, str):
            raise TypeError(f"{field_name} entries must be strings")
        redacted = _redact_text(item, categories)
        if not redacted:
            continue
        if len(redacted) > max_chars:
            redacted = redacted[:max_chars].rstrip()
        if lowercase:
            redacted = redacted.casefold()
        if redacted not in seen:
            seen.add(redacted)
            result.append(redacted)
    return sorted(result) if lowercase else result


def _default_control_summary(conditions: Mapping[str, Any]) -> str:
    baseline_ref = str(conditions.get("baseline_ref") or "").strip()
    if baseline_ref:
        return f"baseline={baseline_ref}"
    model = str(conditions.get("base_model_id") or "").strip()
    dataset = str(conditions.get("dataset_version") or "").strip()
    parts = [p for p in (f"model={model}" if model else "", f"dataset={dataset}" if dataset else "") if p]
    return "; ".join(parts) if parts else "unspecified_control"


def _is_full_memory_dump(item: Mapping[str, Any]) -> bool:
    keys = {str(k) for k in item}
    if keys & _MEMORY_DUMP_KEYS:
        return True
    return "records" in keys and ("proposals" in keys or "schema_version" in keys)


def _validate_outcome_invariants(
    outcome: ExperimentOutcome,
    error_class: ErrorClass,
    hypothesis_falsified: bool,
) -> None:
    if not isinstance(hypothesis_falsified, bool):
        raise TypeError("hypothesis_falsified must be a boolean")
    if outcome in _NON_FALSIFYING_OUTCOMES and hypothesis_falsified:
        raise ValueError(f"{outcome.value} cannot set hypothesis_falsified=True")
    if outcome == ExperimentOutcome.TECHNICAL_ERROR and error_class == ErrorClass.NONE:
        raise ValueError("TECHNICAL_ERROR outcome requires a non-NONE error_class")
    if outcome in _COMPLETED_OUTCOMES and error_class != ErrorClass.NONE:
        raise ValueError(f"Completed outcome {outcome.value} must have error_class=NONE")
    if outcome == ExperimentOutcome.BETTER and hypothesis_falsified:
        raise ValueError("BETTER outcome cannot set hypothesis_falsified=True")


def _extract_sanitized_record(
    item: ExperimentRecord | Mapping[str, Any],
    *,
    include_set: frozenset[str],
    categories: set[str],
    control_summaries: Mapping[str, str] | None,
    limitations_map: Mapping[str, Sequence[str]] | None,
    verification_tiers: Mapping[str, VerificationTier | str] | None,
    redact_text_fn: Callable[[str, set[str]], str],
) -> dict[str, Any]:
    if isinstance(item, ExperimentRecord):
        record_id = item.record_id
        source = item.source
        hypothesis_raw = item.hypothesis
        method_tags_raw: Sequence[str] = item.method_tags
        conditions_raw: ExperimentConditions | Mapping[str, Any] | None = item.conditions
        metrics_raw: Mapping[str, Any] = item.metrics
        outcome = item.outcome
        error_class = item.error_class
        hypothesis_falsified = item.hypothesis_falsified
        evidence_refs_raw: Sequence[str] = item.evidence_refs
        recorded_at = item.recorded_at
        followup_of = item.followup_of
        limits_raw: list[str] = list(item.comparability_limits)
        control_raw = ""
        tier_raw: VerificationTier | str = VerificationTier.AUTHOR_REPORTED
    elif isinstance(item, Mapping):
        if _is_full_memory_dump(item):
            raise ShareRedactionError(
                "Full project memory dumps cannot be shared; select specific ExperimentRecord items"
            )
        for key in item:
            if _is_sensitive_key(str(key)):
                categories.add("stripped_sensitive_key")
        record_id = _validate_safe_id(item.get("record_id"), "record_id")
        source = _coerce_enum(
            ExperimentSource,
            item.get("source", ExperimentSource.MANUAL.value),
            "source",
        )
        hypothesis_raw = str(item.get("hypothesis", ""))
        raw_tags = item.get("method_tags")
        method_tags_raw = raw_tags if isinstance(raw_tags, Sequence) and not isinstance(raw_tags, (str, bytes)) else ()
        conditions_raw = item.get("conditions")
        raw_metrics = item.get("metrics")
        metrics_raw = raw_metrics if isinstance(raw_metrics, Mapping) else {}
        if raw_metrics is not None and not isinstance(raw_metrics, Mapping):
            categories.add("stripped_raw_data")
        outcome = _coerce_enum(ExperimentOutcome, item.get("outcome"), "outcome")
        error_class = _coerce_enum(
            ErrorClass,
            item.get("error_class", ErrorClass.NONE.value),
            "error_class",
        )
        hypothesis_falsified = item.get("hypothesis_falsified", False)
        raw_refs = item.get("evidence_refs")
        evidence_refs_raw = raw_refs if isinstance(raw_refs, Sequence) and not isinstance(raw_refs, (str, bytes)) else ()
        recorded_at_raw = item.get("recorded_at")
        recorded_at = (
            _validate_iso_timestamp(recorded_at_raw, "recorded_at")
            if recorded_at_raw is not None
            else ""
        )
        raw_followup = item.get("followup_of")
        followup_of = _validate_safe_id(raw_followup, "followup_of") if raw_followup is not None else None
        limits_raw = []
        for field_key in ("comparability_limits", "limitations"):
            raw_seq = item.get(field_key)
            if isinstance(raw_seq, Sequence) and not isinstance(raw_seq, (str, bytes)):
                for entry in raw_seq:
                    if isinstance(entry, str):
                        limits_raw.append(entry)
        control_val = item.get("control_summary", "")
        control_raw = control_val if isinstance(control_val, str) else ""
        tier_raw = item.get("verification_tier", VerificationTier.AUTHOR_REPORTED.value)
    else:
        raise TypeError("Each selected record must be an ExperimentRecord or mapping")

    _validate_outcome_invariants(outcome, error_class, hypothesis_falsified)

    if verification_tiers and record_id in verification_tiers:
        tier_raw = verification_tiers[record_id]
    verification_tier = _coerce_enum(VerificationTier, tier_raw, "verification_tier")

    if control_summaries and record_id in control_summaries:
        control_raw = control_summaries[record_id]

    if limitations_map and record_id in limitations_map:
        for entry in limitations_map[record_id]:
            if isinstance(entry, str):
                limits_raw.append(entry)

    conditions = _sanitize_conditions(conditions_raw, categories)
    control_summary = (
        redact_text_fn(control_raw, categories) if control_raw else _default_control_summary(conditions)
    )
    metrics = _sanitize_metrics(metrics_raw, categories)
    limitations = _sanitize_str_list(
        limits_raw,
        "limitations",
        categories,
        max_items=_MAX_LIMITATIONS,
        max_chars=512,
    )

    sanitized: dict[str, Any] = {
        "record_id": record_id,
        "conditions": conditions,
        "control_summary": control_summary,
        "metrics": metrics,
        "outcome": outcome.value,
        "hypothesis_falsified": hypothesis_falsified,
        "limitations": limitations,
        "verification_tier": verification_tier.value,
    }
    if "source" in include_set:
        sanitized["source"] = source.value
    if "hypothesis" in include_set:
        sanitized["hypothesis"] = redact_text_fn(hypothesis_raw, categories) if hypothesis_raw else ""
    if "method_tags" in include_set:
        sanitized["method_tags"] = _sanitize_str_list(
            method_tags_raw,
            "method_tags",
            categories,
            max_items=_MAX_TAGS,
            max_chars=_MAX_TAG_CHARS,
            lowercase=True,
        )
    if "error_class" in include_set:
        sanitized["error_class"] = error_class.value
    if "evidence_refs" in include_set:
        sanitized["evidence_refs"] = _sanitize_evidence_refs(evidence_refs_raw, categories)
    if "recorded_at" in include_set and recorded_at:
        sanitized["recorded_at"] = recorded_at
    if "followup_of" in include_set:
        sanitized["followup_of"] = followup_of
    return sanitized


@dataclass(frozen=True)
class ShareBundlePreview:
    """Immutable, redacted preview of a local research share bundle."""

    schema_version: int
    bundle_format: str
    selected_record_ids: tuple[str, ...]
    include_fields: tuple[str, ...]
    redactions_applied: tuple[str, ...]
    contains_negative_results: bool
    verification_tiers: tuple[str, ...]
    preview_digest: str
    canonical_payload_json: str

    @property
    def records(self) -> tuple[dict[str, Any], ...]:
        parsed = json.loads(self.canonical_payload_json)
        return tuple(parsed["records"])

    def to_bundle_dict(self) -> dict[str, Any]:
        """Return a fresh bundle dictionary stamped with ``bundle_sha256``."""
        payload: dict[str, Any] = json.loads(self.canonical_payload_json)
        payload["bundle_sha256"] = self.preview_digest
        return payload

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bundle_format": self.bundle_format,
            "selected_record_ids": list(self.selected_record_ids),
            "include_fields": list(self.include_fields),
            "redactions_applied": list(self.redactions_applied),
            "contains_negative_results": self.contains_negative_results,
            "verification_tiers": list(self.verification_tiers),
            "preview_digest": self.preview_digest,
            "records": list(self.records),
        }


@dataclass(frozen=True)
class ShareExportResult:
    """Outcome of a human-confirmation-gated local share bundle export."""

    exported: bool
    status: str
    bundle_path: Path | None
    bundle_sha256: str
    exported_record_ids: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "exported": self.exported,
            "status": self.status,
            "bundle_path": str(self.bundle_path) if self.bundle_path is not None else None,
            "bundle_sha256": self.bundle_sha256,
            "exported_record_ids": list(self.exported_record_ids),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ReceivedBundleInspection:
    """Validation and comparability report for a received research share bundle."""

    valid: bool
    checksum_valid: bool
    bundle_sha256: str | None
    record_ids: tuple[str, ...]
    verification_tiers: tuple[str, ...]
    author_reported_only: bool
    negative_result_count: int
    condition_mismatches: tuple[dict[str, Any], ...]
    warnings: tuple[str, ...]
    validation_errors: tuple[str, ...]
    record_assessments: tuple[dict[str, Any], ...]
    retry_recommendation: RetryRecommendation
    auto_execute: bool = False

    def __post_init__(self) -> None:
        if self.auto_execute is not False:
            raise ValueError("ReceivedBundleInspection must never set auto_execute=True")

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "checksum_valid": self.checksum_valid,
            "bundle_sha256": self.bundle_sha256,
            "record_ids": list(self.record_ids),
            "verification_tiers": list(self.verification_tiers),
            "author_reported_only": self.author_reported_only,
            "negative_result_count": self.negative_result_count,
            "condition_mismatches": [dict(m) for m in self.condition_mismatches],
            "warnings": list(self.warnings),
            "validation_errors": list(self.validation_errors),
            "record_assessments": [dict(a) for a in self.record_assessments],
            "retry_recommendation": self.retry_recommendation.value,
            "auto_execute": self.auto_execute,
        }


def build_share_preview(
    selected_records: Sequence[ExperimentRecord | Mapping[str, Any]],
    *,
    include_fields: Sequence[str] | None = None,
    control_summaries: Mapping[str, str] | None = None,
    limitations: Mapping[str, Sequence[str]] | None = None,
    verification_tiers: Mapping[str, VerificationTier | str] | None = None,
) -> ShareBundlePreview:
    """Build a deterministic, redacted ``ShareBundlePreview`` for selected records.

    Fails closed with ``ShareRedactionError`` if a full memory dump is passed,
    a disallowed field is requested, unredactable key material is present, or
    any residual sensitive pattern survives redaction.
    """
    if isinstance(selected_records, Mapping):
        if _is_full_memory_dump(selected_records):
            raise ShareRedactionError(
                "Full project memory dumps cannot be shared; select specific records"
            )
        raise TypeError("selected_records must be a sequence of records, not a mapping")
    if isinstance(selected_records, (str, bytes)) or not isinstance(selected_records, Sequence):
        raise TypeError("selected_records must be a sequence of ExperimentRecord or mapping items")
    if not selected_records:
        raise ValueError("selected_records must contain at least one record")
    if len(selected_records) > _MAX_SELECTED_RECORDS:
        raise ValueError(f"selected_records supports at most {_MAX_SELECTED_RECORDS} records per bundle")

    normalized_fields = _normalize_include_fields(include_fields)
    include_set = frozenset(normalized_fields)
    categories: set[str] = set()
    sanitized_records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for item in selected_records:
        record_dict = _extract_sanitized_record(
            item,
            include_set=include_set,
            categories=categories,
            control_summaries=control_summaries,
            limitations_map=limitations,
            verification_tiers=verification_tiers,
            redact_text_fn=_redact_text,
        )
        rid = record_dict["record_id"]
        if rid in seen_ids:
            raise ValueError(f"Duplicate record_id in selected_records: {rid!r}")
        seen_ids.add(rid)
        sanitized_records.append(record_dict)

    sanitized_records.sort(key=lambda r: r["record_id"])
    selected_ids = tuple(r["record_id"] for r in sanitized_records)
    tiers = tuple(sorted({r["verification_tier"] for r in sanitized_records}))
    has_negative = any(
        r["outcome"] in (ExperimentOutcome.WORSE.value, ExperimentOutcome.NO_IMPROVEMENT.value)
        or r["hypothesis_falsified"]
        for r in sanitized_records
    )

    payload: dict[str, Any] = {
        "schema_version": SHARE_BUNDLE_SCHEMA_VERSION,
        "bundle_format": SHARE_BUNDLE_FORMAT,
        "selected_record_ids": list(selected_ids),
        "include_fields": list(normalized_fields),
        "redactions_applied": sorted(categories),
        "contains_negative_results": has_negative,
        "verification_tiers": list(tiers),
        "records": sanitized_records,
    }
    canonical = _canonical_json(payload)
    _assert_no_residual_secrets(canonical)
    digest = _sha256_hex(canonical)

    return ShareBundlePreview(
        schema_version=SHARE_BUNDLE_SCHEMA_VERSION,
        bundle_format=SHARE_BUNDLE_FORMAT,
        selected_record_ids=selected_ids,
        include_fields=normalized_fields,
        redactions_applied=tuple(sorted(categories)),
        contains_negative_results=has_negative,
        verification_tiers=tiers,
        preview_digest=digest,
        canonical_payload_json=canonical,
    )


def _assert_safe_export_paths(root: Path, export_dir: Path, target_file: Path) -> None:
    if not root.exists() or is_link_metadata(root.lstat()) or not root.is_dir():
        raise ShareExportError("Workspace must be an existing regular directory")
    reject_link_ancestors(root)
    if not export_dir.resolve().is_relative_to(root.resolve()):
        raise ShareExportError("Export directory must remain inside the workspace")
    if export_dir.exists() or export_dir.is_symlink():
        reject_link_ancestors(export_dir)
        meta = export_dir.lstat()
        if is_link_metadata(meta) or not export_dir.is_dir():
            raise ShareExportError("Export directory must be a regular directory, not a symlink")
    if target_file.exists() or target_file.is_symlink():
        meta = target_file.lstat()
        if is_link_metadata(meta) or not target_file.is_file():
            raise ShareExportError("Export target must be a regular file, not a symlink")
        reject_link_ancestors(target_file)


def confirm_and_export_bundle(
    workspace: str | Path,
    preview: ShareBundlePreview,
    *,
    confirmed: bool,
    expected_digest: str,
    actor_kind: str,
    export_dir: str | Path | None = None,
) -> ShareExportResult:
    """Export a reviewed ``ShareBundlePreview`` locally only after human confirmation.

    - If ``confirmed`` is ``False`` (cancel/decline), writes ZERO files,
      directories, locks, or export index entries.
    - Rejects any non-human ``actor_kind`` (must be exact ``"human"``).
    - Rejects any digest mismatch against ``expected_digest`` or recomputed
      canonical payload SHA-256.
    - Re-scans canonical payload for residual sensitive patterns before write.
    """
    if not isinstance(preview, ShareBundlePreview):
        raise TypeError("preview must be a ShareBundlePreview instance")
    if not isinstance(confirmed, bool):
        raise TypeError("confirmed must be a boolean")

    if not confirmed:
        return ShareExportResult(
            exported=False,
            status="cancelled",
            bundle_path=None,
            bundle_sha256=preview.preview_digest,
            exported_record_ids=(),
            reason="user_declined",
        )

    if not isinstance(actor_kind, str) or actor_kind != "human":
        raise ShareExportError("Only human confirmation (actor_kind='human') may export share bundles")

    recomputed_digest = _sha256_hex(preview.canonical_payload_json)
    if not _HEX_DIGEST_RE.fullmatch(preview.preview_digest) or not hmac.compare_digest(
        recomputed_digest, preview.preview_digest
    ):
        raise ShareExportError("ShareBundlePreview integrity check failed; rebuild preview before exporting")

    if not isinstance(expected_digest, str) or not hmac.compare_digest(
        expected_digest.strip().lower(), preview.preview_digest
    ):
        raise ShareExportError("Preview digest mismatch; re-review the preview before exporting")

    _assert_no_residual_secrets(preview.canonical_payload_json)

    bundle_dict = preview.to_bundle_dict()
    record_ids = tuple(str(r["record_id"]) for r in bundle_dict["records"])
    if record_ids != preview.selected_record_ids:
        raise ShareExportError("Preview record selection does not match payload records")

    root = Path(workspace)
    resolved_export_dir = Path(export_dir) if export_dir is not None else root / SHARE_EXPORT_DIR_NAME
    bundle_filename = f"share_bundle_{preview.preview_digest[:16]}.json"
    bundle_path = resolved_export_dir / bundle_filename
    index_path = resolved_export_dir / SHARE_EXPORT_INDEX_NAME

    _assert_safe_export_paths(root, resolved_export_dir, bundle_path)
    resolved_export_dir.mkdir(parents=True, exist_ok=True)

    lock_path = resolved_export_dir / SHARE_EXPORT_LOCK_NAME
    with LocalFileLock(lock_path):
        _assert_safe_export_paths(root, resolved_export_dir, bundle_path)
        encoded_bundle = (
            json.dumps(bundle_dict, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"
        )
        atomic_write_text(bundle_path, encoded_bundle)

        entries: list[dict[str, Any]] = []
        if index_path.exists():
            meta = index_path.lstat()
            if is_link_metadata(meta) or not index_path.is_file():
                raise ShareExportError("Export index must be a regular file, not a symlink")
            existing = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("exports"), list):
                entries = [
                    e
                    for e in existing["exports"]
                    if isinstance(e, dict) and e.get("bundle_sha256") != preview.preview_digest
                ]
        entries.append(
            {
                "bundle_file": bundle_filename,
                "bundle_sha256": preview.preview_digest,
                "record_ids": list(record_ids),
                "record_count": len(record_ids),
                "verification_tiers": list(preview.verification_tiers),
                "contains_negative_results": preview.contains_negative_results,
                "exported_at": _utc_now_iso(),
            }
        )
        index_payload = {
            "schema_version": SHARE_BUNDLE_SCHEMA_VERSION,
            "exports": entries,
        }
        encoded_index = (
            json.dumps(index_payload, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"
        )
        atomic_write_text(index_path, encoded_index)

    return ShareExportResult(
        exported=True,
        status="exported",
        bundle_path=bundle_path,
        bundle_sha256=preview.preview_digest,
        exported_record_ids=record_ids,
        reason="human_confirmed",
    )


def _normalize_local_conditions(
    local_conditions: ExperimentConditions | Mapping[str, Any],
) -> dict[str, Any]:
    dummy_categories: set[str] = set()
    return _sanitize_conditions(local_conditions, dummy_categories)


def _compare_conditions(
    record_id: str,
    bundle_conds: Mapping[str, Any],
    bundle_metrics: Mapping[str, Any],
    local_conds: Mapping[str, Any],
    verification_tier: str,
) -> list[dict[str, Any]]:
    mismatches: list[dict[str, Any]] = []

    def _add(field: str, local_val: Any, bundle_val: Any, severity: str) -> None:
        mismatches.append(
            {
                "record_id": record_id,
                "field": field,
                "local_value": local_val,
                "bundle_value": bundle_val,
                "severity": severity,
            }
        )

    local_hw = str(local_conds.get("hardware_label") or "").strip()
    bundle_hw = str(bundle_conds.get("hardware_label") or "").strip()
    local_vram = local_conds.get("vram_mb")
    bundle_vram = bundle_conds.get("vram_mb")
    if local_hw and bundle_hw and local_hw.casefold() != bundle_hw.casefold():
        _add("hardware", local_hw, bundle_hw, "reproduce_required")
    elif local_vram is not None and bundle_vram is not None and local_vram != bundle_vram:
        _add("hardware", f"{local_vram}MB", f"{bundle_vram}MB", "reproduce_required")

    local_family = str(local_conds.get("model_family") or "").strip()
    bundle_family = str(bundle_conds.get("model_family") or "").strip()
    if local_family and bundle_family and local_family.casefold() != bundle_family.casefold():
        _add("model_family", local_family, bundle_family, "incompatible")
    else:
        local_model = str(local_conds.get("base_model_id") or "").strip()
        bundle_model = str(bundle_conds.get("base_model_id") or "").strip()
        if local_model and bundle_model and local_model.casefold() != bundle_model.casefold():
            _add("model_family", local_model, bundle_model, "reproduce_required")

    local_domain = str(local_conds.get("dataset_domain") or "").strip()
    bundle_domain = str(bundle_conds.get("dataset_domain") or "").strip()
    if local_domain and bundle_domain and local_domain.casefold() != bundle_domain.casefold():
        _add("dataset_domain", local_domain, bundle_domain, "incompatible")
    else:
        local_ds = str(local_conds.get("dataset_version") or "").strip()
        bundle_ds = str(bundle_conds.get("dataset_version") or "").strip()
        if local_ds and bundle_ds and local_ds.casefold() != bundle_ds.casefold():
            _add("dataset_domain", local_ds, bundle_ds, "reproduce_required")

    local_metric = str(local_conds.get("eval_metric") or "").strip()
    bundle_metric = str(bundle_conds.get("eval_metric") or "").strip()
    if local_metric and bundle_metric and local_metric.casefold() != bundle_metric.casefold():
        _add("eval_metric", local_metric, bundle_metric, "reproduce_required")
    elif local_metric and bundle_metrics:
        metric_keys_cf = {k.casefold() for k in bundle_metrics}
        if local_metric.casefold() not in metric_keys_cf:
            _add("eval_metric", local_metric, sorted(bundle_metrics.keys()), "reproduce_required")

    if verification_tier != VerificationTier.INDEPENDENT_REPRODUCED.value:
        _add(
            "verification_tier",
            VerificationTier.INDEPENDENT_REPRODUCED.value,
            verification_tier,
            "warning",
        )

    return mismatches


def inspect_received_bundle(
    bundle_dict: Mapping[str, Any],
    *,
    local_conditions: ExperimentConditions | Mapping[str, Any],
) -> ReceivedBundleInspection:
    """Validate a received share bundle and compare it with ``local_conditions``.

    Never executes or applies bundle contents (``auto_execute=False`` always).
    Flags schema/checksum tampering as ``INVALID_BUNDLE``, surfaces every
    mismatch across hardware, model family, dataset domain, eval metric, and
    verification tier, and marks ``author_reported_only`` warnings whenever any
    record lacks independent reproduction.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(bundle_dict, Mapping):
        return ReceivedBundleInspection(
            valid=False,
            checksum_valid=False,
            bundle_sha256=None,
            record_ids=(),
            verification_tiers=(),
            author_reported_only=False,
            negative_result_count=0,
            condition_mismatches=(),
            warnings=(),
            validation_errors=("Bundle must be a JSON object mapping",),
            record_assessments=(),
            retry_recommendation=RetryRecommendation.INVALID_BUNDLE,
            auto_execute=False,
        )

    if bundle_dict.get("schema_version") != SHARE_BUNDLE_SCHEMA_VERSION:
        errors.append("Unsupported or missing schema_version")
    if bundle_dict.get("bundle_format") != SHARE_BUNDLE_FORMAT:
        errors.append("Unsupported or missing bundle_format")

    claimed_sha = bundle_dict.get("bundle_sha256")
    payload_without_sha = {k: v for k, v in bundle_dict.items() if k != "bundle_sha256"}
    checksum_valid = False
    try:
        canonical = _canonical_json(payload_without_sha)
    except (TypeError, ValueError) as exc:
        canonical = ""
        errors.append(f"Bundle payload is not canonical JSON: {exc}")

    if not isinstance(claimed_sha, str) or not _HEX_DIGEST_RE.fullmatch(claimed_sha):
        errors.append("Missing or malformed bundle_sha256 checksum")
    elif canonical:
        computed_sha = _sha256_hex(canonical)
        if hmac.compare_digest(computed_sha, claimed_sha):
            checksum_valid = True
        else:
            errors.append("bundle_sha256 checksum mismatch (bundle may be tampered or corrupted)")

    raw_records = bundle_dict.get("records")
    if not isinstance(raw_records, list) or not raw_records:
        errors.append("Bundle must contain a non-empty 'records' list")
        raw_records = []

    if canonical:
        residual = _find_residual_sensitive_categories(canonical)
        if residual:
            warnings.append(
                f"Received bundle contains potentially sensitive unredacted data ({', '.join(dict.fromkeys(residual))})"
            )

    if errors:
        return ReceivedBundleInspection(
            valid=False,
            checksum_valid=checksum_valid,
            bundle_sha256=claimed_sha if isinstance(claimed_sha, str) else None,
            record_ids=(),
            verification_tiers=(),
            author_reported_only=False,
            negative_result_count=0,
            condition_mismatches=(),
            warnings=tuple(warnings),
            validation_errors=tuple(errors),
            record_assessments=(),
            retry_recommendation=RetryRecommendation.INVALID_BUNDLE,
            auto_execute=False,
        )

    local_conds = _normalize_local_conditions(local_conditions)
    all_mismatches: list[dict[str, Any]] = []
    assessments: list[dict[str, Any]] = []
    record_ids: list[str] = []
    tier_set: set[str] = set()
    negative_count = 0
    seen_ids: set[str] = set()

    for idx, rec in enumerate(raw_records):
        if not isinstance(rec, Mapping):
            errors.append(f"Record at index {idx} must be a mapping")
            continue
        try:
            rid = _validate_safe_id(rec.get("record_id"), "record_id")
            if rid in seen_ids:
                raise ValueError(f"Duplicate record_id {rid!r}")
            seen_ids.add(rid)
            outcome = _coerce_enum(ExperimentOutcome, rec.get("outcome"), "outcome")
            tier = _coerce_enum(VerificationTier, rec.get("verification_tier"), "verification_tier")
            hyp_falsified = rec.get("hypothesis_falsified")
            if not isinstance(hyp_falsified, bool):
                raise TypeError("hypothesis_falsified must be a boolean")
            raw_conds = rec.get("conditions")
            if not isinstance(raw_conds, Mapping):
                raise TypeError("conditions must be a mapping")
            raw_metrics = rec.get("metrics")
            if not isinstance(raw_metrics, Mapping):
                raise TypeError("metrics must be a mapping")
            for mk, mv in raw_metrics.items():
                if not isinstance(mk, str) or not isinstance(mv, (bool, int, float)):
                    raise TypeError(f"metrics[{mk!r}] must be numeric or bool")
                if isinstance(mv, float) and not math.isfinite(mv):
                    raise ValueError(f"metrics[{mk!r}] must be finite")
            raw_limits = rec.get("limitations")
            if not isinstance(raw_limits, list) or not all(isinstance(x, str) for x in raw_limits):
                raise TypeError("limitations must be a list of strings")
        except (TypeError, ValueError) as exc:
            errors.append(f"Record at index {idx} is invalid: {exc}")
            continue

        record_ids.append(rid)
        tier_set.add(tier.value)
        if outcome in (ExperimentOutcome.WORSE, ExperimentOutcome.NO_IMPROVEMENT) or hyp_falsified:
            negative_count += 1

        rec_mismatches = _compare_conditions(rid, raw_conds, raw_metrics, local_conds, tier.value)
        all_mismatches.extend(rec_mismatches)
        severities = {m["severity"] for m in rec_mismatches}
        if "incompatible" in severities:
            rec_rec = RetryRecommendation.NOT_APPLICABLE
        elif rec_mismatches:
            rec_rec = RetryRecommendation.SUGGEST_REPRODUCE_FIRST
        else:
            rec_rec = RetryRecommendation.CONDITIONS_MATCH
        assessments.append(
            {
                "record_id": rid,
                "outcome": outcome.value,
                "hypothesis_falsified": hyp_falsified,
                "verification_tier": tier.value,
                "limitations": list(raw_limits),
                "mismatch_fields": [m["field"] for m in rec_mismatches],
                "recommendation": rec_rec.value,
            }
        )

    if errors:
        return ReceivedBundleInspection(
            valid=False,
            checksum_valid=checksum_valid,
            bundle_sha256=claimed_sha if isinstance(claimed_sha, str) else None,
            record_ids=tuple(record_ids),
            verification_tiers=tuple(sorted(tier_set)),
            author_reported_only=VerificationTier.AUTHOR_REPORTED.value in tier_set,
            negative_result_count=negative_count,
            condition_mismatches=tuple(all_mismatches),
            warnings=tuple(warnings),
            validation_errors=tuple(errors),
            record_assessments=tuple(assessments),
            retry_recommendation=RetryRecommendation.INVALID_BUNDLE,
            auto_execute=False,
        )

    claimed_ids = bundle_dict.get("selected_record_ids")
    if isinstance(claimed_ids, list) and sorted(claimed_ids) != sorted(record_ids):
        return ReceivedBundleInspection(
            valid=False,
            checksum_valid=checksum_valid,
            bundle_sha256=claimed_sha if isinstance(claimed_sha, str) else None,
            record_ids=tuple(record_ids),
            verification_tiers=tuple(sorted(tier_set)),
            author_reported_only=VerificationTier.AUTHOR_REPORTED.value in tier_set,
            negative_result_count=negative_count,
            condition_mismatches=tuple(all_mismatches),
            warnings=tuple(warnings),
            validation_errors=("selected_record_ids does not match records present in bundle",),
            record_assessments=tuple(assessments),
            retry_recommendation=RetryRecommendation.INVALID_BUNDLE,
            auto_execute=False,
        )

    author_reported_only = VerificationTier.AUTHOR_REPORTED.value in tier_set
    if author_reported_only:
        warnings.append(
            "Bundle includes AUTHOR_REPORTED results that have not been independently reproduced; verify locally before relying on them."
        )

    all_severities = {m["severity"] for m in all_mismatches}
    if "incompatible" in all_severities:
        overall = RetryRecommendation.NOT_APPLICABLE
    elif all_mismatches:
        overall = RetryRecommendation.SUGGEST_REPRODUCE_FIRST
    else:
        overall = RetryRecommendation.CONDITIONS_MATCH

    return ReceivedBundleInspection(
        valid=True,
        checksum_valid=True,
        bundle_sha256=claimed_sha,
        record_ids=tuple(record_ids),
        verification_tiers=tuple(sorted(tier_set)),
        author_reported_only=author_reported_only,
        negative_result_count=negative_count,
        condition_mismatches=tuple(all_mismatches),
        warnings=tuple(warnings),
        validation_errors=(),
        record_assessments=tuple(assessments),
        retry_recommendation=overall,
        auto_execute=False,
    )


__all__ = [
    "DEFAULT_INCLUDE_FIELDS",
    "SHARE_BUNDLE_FORMAT",
    "SHARE_BUNDLE_SCHEMA_VERSION",
    "SHARE_EXPORT_DIR_NAME",
    "SHARE_EXPORT_INDEX_NAME",
    "ReceivedBundleInspection",
    "RetryRecommendation",
    "ShareBundlePreview",
    "ShareExportError",
    "ShareExportResult",
    "ShareRedactionError",
    "VerificationTier",
    "build_share_preview",
    "confirm_and_export_bundle",
    "inspect_received_bundle",
]
