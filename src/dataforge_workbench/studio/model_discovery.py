"""DF-132 (R11): Model discovery, freshness, license, provenance, hardware fit & offline honesty.

Pure-stdlib module reusing existing catalog, supply-chain, trainable-source,
hardware-matrix, and DF-126 verification-scope contracts. Never fabricates GPU
measurements, up-to-date freshness when offline, or scores for untested models.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dataforge_workbench.impact.hardware_matrix import (
    MAX_MODEL_PARAMS_B,
    HardwareCapabilityRecord,
    lookup_exact_capability,
)
from dataforge_workbench.impact.verification_scope import (
    VerificationScopeError,
    validate_verification_scope,
)
from dataforge_workbench.security.paths import is_link_metadata, reject_link_ancestors
from dataforge_workbench.security.supply_chain import validate_hf_revision

from .hf_catalog import estimate_model_hardware_fit, parse_gguf_quant
from .huggingface import validate_hf_repo_id
from .models import StudioError, utc_now_iso
from .trainable_source import resolve_trainable_source

DISCOVERY_SCHEMA_VERSION = "1.0"
DEFAULT_MAX_AGE_HOURS = 168.0  # 7 days
DEFAULT_RECENT_WINDOW_DAYS = 180.0
_FUTURE_SKEW_TOLERANCE = timedelta(minutes=5)
_MAX_CACHE_BYTES = 2 * 1024 * 1024
_MAX_CACHE_ENTRIES = 500
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PARAM_HINT_RE = re.compile(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*([bm])(?![a-z0-9])", re.IGNORECASE)

PERMISSIVE_LICENSES = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "cc0-1.0",
        "unlicense",
        "0bsd",
        "zlib",
        "cc-by-4.0",
        "cc-by-3.0",
        "odc-by",
    }
)
_NON_COMMERCIAL_RE = re.compile(
    r"(?:^|[-_\s.])(?:non[-_\s]?commercial|noncommercial|cc-by-nc(?:[-_.]\d+(?:\.\d+)?)?|"
    r"nc|research[-_\s]?only|research|academic|polyform[-_ ]noncommercial|qwen-research)(?:$|[-_\s.])",
    re.IGNORECASE,
)
_RESTRICTIVE_RE = re.compile(
    r"(?:^|[-_\s.])(?:a?gpl(?:[-_.]\d+(?:\.\d+)?)?|lgpl(?:[-_.]\d+(?:\.\d+)?)?|"
    r"mpl(?:[-_.]\d+(?:\.\d+)?)?|sspl(?:[-_.]\d+(?:\.\d+)?)?|llama[-_ ]?[234](?:\.\d+)?|"
    r"gemma|openrail\+?[-_a-z0-9]*|creativeml[-_a-z0-9]*|rail|proprietary|custom|other|"
    r"cc-by-nd(?:[-_.]\d+(?:\.\d+)?)?|cc-by-sa(?:[-_.]\d+(?:\.\d+)?)?|nc-nd)(?:$|[-_\s.])"
    r"|^qwen$",
    re.IGNORECASE,
)
_TRUSTED_SOURCE_HOSTS = frozenset(
    {
        "huggingface.co",
        "www.huggingface.co",
        "github.com",
        "raw.githubusercontent.com",
        "arxiv.org",
        "modelscope.cn",
    }
)
_LICENSE_SEVERITY = {
    "permissive": 0,
    "unknown": 1,
    "restrictive": 2,
    "non_commercial": 3,
}


def parse_utc_timestamp(value: str | None) -> datetime | None:
    """Parse an explicit timezone-aware ISO-8601 timestamp into UTC, or return None."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(UTC)


def format_utc_iso(value: datetime | None) -> str | None:
    """Format a timezone-aware datetime as canonical UTC ISO-8601."""
    if value is None:
        return None
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def classify_freshness(
    checked_at: str | None,
    *,
    now: datetime | None = None,
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
    offline: bool = False,
) -> dict[str, Any]:
    """Classify catalog lookup freshness.

    When ``offline=True``, freshness is never reported as ``"fresh"``: a valid
    timestamp degrades to ``"stale"`` and a missing/invalid timestamp is ``"unknown"``.
    """
    if not math.isfinite(max_age_hours) or max_age_hours <= 0:
        raise ValueError("max_age_hours must be a finite positive number")
    reference = (now or datetime.now(UTC)).astimezone(UTC)
    parsed = parse_utc_timestamp(checked_at)
    warnings: list[str] = []

    if parsed is None:
        warnings.append("checked_at_missing_or_invalid")
        if offline:
            warnings.append("offline_mode")
        return {
            "checked_at": None,
            "freshness": "unknown",
            "age_hours": None,
            "max_age_hours": max_age_hours,
            "offline": bool(offline),
            "warnings": warnings,
        }

    delta = reference - parsed
    if delta < -_FUTURE_SKEW_TOLERANCE:
        warnings.append("checked_at_in_future")
        if offline:
            warnings.append("offline_mode")
        return {
            "checked_at": format_utc_iso(parsed),
            "freshness": "unknown",
            "age_hours": None,
            "max_age_hours": max_age_hours,
            "offline": bool(offline),
            "warnings": warnings,
        }

    age_hours = round(max(0.0, delta.total_seconds() / 3600.0), 3)
    if offline:
        freshness = "stale"
        warnings.append("offline_mode")
        if age_hours > max_age_hours:
            warnings.append("catalog_stale")
    elif age_hours > max_age_hours:
        freshness = "stale"
        warnings.append("catalog_stale")
    else:
        freshness = "fresh"

    return {
        "checked_at": format_utc_iso(parsed),
        "freshness": freshness,
        "age_hours": age_hours,
        "max_age_hours": max_age_hours,
        "offline": bool(offline),
        "warnings": warnings,
    }


def _classify_single_license(token: str) -> tuple[str, bool | None, list[str]]:
    clean = token.strip().lower()
    if not clean or clean in {"unknown", "none", "null", "n/a", "unspecified"}:
        return "unknown", None, ["license_unknown"]
    if clean in PERMISSIVE_LICENSES:
        return "permissive", True, []
    if _NON_COMMERCIAL_RE.search(clean):
        return "non_commercial", False, ["license_non_commercial"]
    if _RESTRICTIVE_RE.search(clean):
        return "restrictive", None, ["license_restrictive"]
    return "unknown", None, ["license_unrecognized"]


def classify_license(raw_license: str | Sequence[str] | None, *, gated: bool = False) -> dict[str, Any]:
    """Classify a model license into permissive, non_commercial, restrictive, or unknown."""
    warnings: list[str] = []
    if isinstance(raw_license, (list, tuple)):
        tokens = [str(item).strip() for item in raw_license if isinstance(item, str) and item.strip()]
    elif isinstance(raw_license, str):
        stripped = raw_license.strip()
        tokens = [stripped] if stripped else []
    else:
        tokens = []

    if not tokens:
        category = "unknown"
        commercial: bool | None = None
        display = "unknown"
        warnings.append("license_unknown")
    else:
        worst_cat = "permissive"
        worst_commercial: bool | None = True
        seen_warnings: list[str] = []
        for token in tokens:
            cat, comm, warns = _classify_single_license(token)
            if _LICENSE_SEVERITY[cat] > _LICENSE_SEVERITY[worst_cat]:
                worst_cat = cat
                worst_commercial = comm
            for w in warns:
                if w not in seen_warnings:
                    seen_warnings.append(w)
        category = worst_cat
        commercial = worst_commercial
        display = tokens[0] if len(tokens) == 1 else ", ".join(tokens)
        warnings.extend(seen_warnings)

    if gated:
        warnings.append("gated_model")
        if commercial is True:
            commercial = None

    return {
        "license": display,
        "license_category": category,
        "commercial_use_allowed": commercial,
        "gated": bool(gated),
        "warnings": warnings,
    }


def _parse_params_b(value: Any, hint: str | None = None) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and value > 0:
            return float(value)
        return None
    text = hint if isinstance(hint, str) else (value if isinstance(value, str) else "")
    match = _PARAM_HINT_RE.search(text)
    if not match:
        return None
    number = float(match[1])
    unit = match[2].lower()
    params_b = number if unit == "b" else number / 1000.0
    return round(params_b, 6) if params_b > 0 else None


def _validate_source_url(url: str | None) -> tuple[str | None, str | None, bool]:
    """Return (normalized_url, error_code, is_trusted_host)."""
    if url is None or not str(url).strip():
        return None, None, False
    raw = str(url).strip()
    if any(ch.isspace() or ord(ch) < 32 for ch in raw):
        return None, "invalid_source_url", False
    parsed = urlsplit(raw)
    if parsed.scheme != "https" or not parsed.hostname:
        return None, "insecure_or_invalid_source_url", False
    if parsed.username is not None or parsed.password is not None:
        return None, "credentialed_source_url", False
    host = parsed.hostname.lower()
    return raw, None, host in _TRUSTED_SOURCE_HOSTS


@dataclass(frozen=True)
class TargetHostProfile:
    """Target machine profile for hardware fit checks (never fabricates measurements)."""

    host_id: str = "unspecified-host"
    vram_bytes: int | None = None
    ram_bytes: int | None = None
    unified_memory: bool = False
    context_tokens: int = 4096
    runtime_version: str | None = None
    concurrent_slots: int = 1
    kv_cache_dtype: str = "f16"
    max_model_params_b: float = MAX_MODEL_PARAMS_B
    measurement_source: str = "unknown"

    def __post_init__(self) -> None:
        if self.vram_bytes is not None and (type(self.vram_bytes) is not int or self.vram_bytes < 0):
            raise ValueError("vram_bytes must be a non-negative integer or None")
        if self.ram_bytes is not None and (type(self.ram_bytes) is not int or self.ram_bytes < 0):
            raise ValueError("ram_bytes must be a non-negative integer or None")
        if type(self.context_tokens) is not int or self.context_tokens <= 0:
            raise ValueError("context_tokens must be a positive integer")
        if type(self.concurrent_slots) is not int or self.concurrent_slots <= 0:
            raise ValueError("concurrent_slots must be a positive integer")
        if not math.isfinite(self.max_model_params_b) or self.max_model_params_b <= 0:
            raise ValueError("max_model_params_b must be a finite positive number")
        if self.measurement_source not in {"measured", "configured", "unknown"}:
            raise ValueError("measurement_source must be 'measured', 'configured', or 'unknown'")


@dataclass(frozen=True)
class ModelCandidate:
    """Normalized model candidate metadata for DF-132 evaluation."""

    repo_id: str
    version: str | None = None
    revision: str | None = None
    content_digest: str | None = None
    license: str | Sequence[str] | None = None
    gated: bool = False
    size_bytes: int | None = None
    context_tokens: int | None = None
    model_params_b: float | None = None
    quant: str | None = None
    gguf_filename: str | None = None
    gguf_sha256: str | None = None
    checked_at: str | None = None
    released_at: str | None = None
    source_url: str | None = None
    training_provenance: Mapping[str, Any] | str | None = None
    source_verified: bool = False
    trainable_source: Mapping[str, Any] | None = None
    unsafe_weight_files: tuple[str, ...] = ()
    verification_scope: Mapping[str, Any] | None = None
    eval_metrics: Mapping[str, Any] | None = None
    downloads: int = 0
    likes: int = 0
    tags: tuple[str, ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ModelCandidate:
        if not isinstance(raw, Mapping):
            raise TypeError("Model candidate must be a mapping")
        repo_id = str(raw.get("repo_id") or raw.get("id") or "").strip()
        if not repo_id:
            raise ValueError("Model candidate missing repo_id")

        raw_size = raw.get("size_bytes")
        if raw_size is None:
            raw_size = raw.get("total_gguf_bytes") or raw.get("total_safetensors_bytes")
        size_bytes = raw_size if type(raw_size) is int and raw_size > 0 else None

        gguf_filename = raw.get("gguf_filename")
        quant = raw.get("quant")
        gguf_files = raw.get("gguf_files")
        if not gguf_filename and isinstance(gguf_files, Sequence) and not isinstance(gguf_files, (str, bytes)):
            preferred = next(
                (item for item in gguf_files if isinstance(item, Mapping) and item.get("recommended")),
                gguf_files[0] if gguf_files and isinstance(gguf_files[0], Mapping) else None,
            )
            if preferred:
                gguf_filename = str(preferred.get("path") or "") or None
                if quant is None and isinstance(preferred.get("quant"), str):
                    quant = preferred["quant"]
                if size_bytes is None and type(preferred.get("size")) is int and preferred["size"] > 0:
                    size_bytes = preferred["size"]

        raw_rev = raw.get("revision") or raw.get("sha")
        revision = str(raw_rev).strip() if isinstance(raw_rev, str) and raw_rev.strip() else None

        raw_version = raw.get("version")
        version = str(raw_version).strip() if isinstance(raw_version, str) and raw_version.strip() else None

        raw_digest = raw.get("content_digest") or raw.get("sha256")
        content_digest = (
            str(raw_digest).strip() if isinstance(raw_digest, str) and raw_digest.strip() else None
        )

        raw_gguf_sha = raw.get("gguf_sha256")
        gguf_sha256 = (
            str(raw_gguf_sha).strip() if isinstance(raw_gguf_sha, str) and raw_gguf_sha.strip() else None
        )

        source_url = raw.get("source_url")
        if not source_url and "/" in repo_id:
            try:
                clean_repo = validate_hf_repo_id(repo_id)
                source_url = f"https://huggingface.co/{clean_repo}"
            except StudioError:
                source_url = None

        raw_ctx = raw.get("context_tokens")
        context_tokens = raw_ctx if type(raw_ctx) is int and raw_ctx > 0 else None

        params_b = _parse_params_b(raw.get("model_params_b"), raw.get("parameter_count_hint"))
        if params_b is None:
            params_b = _parse_params_b(None, repo_id)

        raw_unsafe = raw.get("unsafe_weight_files") or ()
        unsafe = tuple(str(x) for x in raw_unsafe if isinstance(x, str) and x.strip())

        raw_tags = raw.get("tags") or ()
        tags = tuple(str(x) for x in raw_tags if isinstance(x, str) and x.strip())

        trainable = raw.get("trainable_source")
        trainable_map = trainable if isinstance(trainable, Mapping) else None

        scope = raw.get("verification_scope")
        scope_map = scope if isinstance(scope, Mapping) else None

        metrics = raw.get("eval_metrics")
        metrics_map = metrics if isinstance(metrics, Mapping) else None

        provenance = raw.get("training_provenance")
        if not isinstance(provenance, (Mapping, str)):
            provenance = None

        checked_at = raw.get("checked_at")
        if not isinstance(checked_at, str):
            checked_at = None

        released_at = raw.get("released_at") or raw.get("last_modified") or raw.get("lastModified")
        if not isinstance(released_at, str):
            released_at = None

        return cls(
            repo_id=repo_id,
            version=version,
            revision=revision,
            content_digest=content_digest,
            license=raw.get("license"),
            gated=bool(raw.get("gated", False)),
            size_bytes=size_bytes,
            context_tokens=context_tokens,
            model_params_b=params_b,
            quant=str(quant).strip() if isinstance(quant, str) and quant.strip() else None,
            gguf_filename=str(gguf_filename).strip() if isinstance(gguf_filename, str) and gguf_filename.strip() else None,
            gguf_sha256=gguf_sha256,
            checked_at=checked_at,
            released_at=released_at,
            source_url=str(source_url).strip() if isinstance(source_url, str) and source_url.strip() else None,
            training_provenance=provenance,
            source_verified=bool(raw.get("source_verified", False)),
            trainable_source=trainable_map,
            unsafe_weight_files=unsafe,
            verification_scope=scope_map,
            eval_metrics=metrics_map,
            downloads=int(raw.get("downloads") or 0) if type(raw.get("downloads") or 0) is int else 0,
            likes=int(raw.get("likes") or 0) if type(raw.get("likes") or 0) is int else 0,
            tags=tags,
        )


def _evaluate_revision_and_digest(candidate: ModelCandidate) -> dict[str, Any]:
    warnings: list[str] = []
    revision_pinned = False
    clean_revision = candidate.revision
    if clean_revision:
        try:
            clean_revision = validate_hf_revision(clean_revision, required=True)
            revision_pinned = True
        except StudioError:
            warnings.append("unpinned_revision")
    else:
        clean_revision = None
        warnings.append("revision_missing")

    clean_digest = None
    if candidate.content_digest:
        if _SHA256_RE.fullmatch(candidate.content_digest):
            clean_digest = candidate.content_digest
        else:
            warnings.append("invalid_content_digest")

    version = candidate.version or (clean_revision[:12] if clean_revision else "unknown")
    if version == "unknown":
        warnings.append("version_unknown")

    return {
        "version": version,
        "revision": clean_revision,
        "revision_pinned": revision_pinned,
        "content_digest": clean_digest,
        "warnings": warnings,
    }


def evaluate_hardware_fit(
    candidate: ModelCandidate,
    host: TargetHostProfile,
    *,
    capability_records: Sequence[HardwareCapabilityRecord] = (),
) -> dict[str, Any]:
    """Evaluate candidate hardware fit against host without fabricating GPU measurements."""
    warnings: list[str] = []
    quant_info = (
        parse_gguf_quant(candidate.gguf_filename)
        if candidate.gguf_filename
        else (
            parse_gguf_quant(f"model-{candidate.quant}.gguf")
            if candidate.quant
            else {"quant": "UNKNOWN", "bits_per_weight": None, "quality_tier": "unknown", "recommended": False}
        )
    )

    if candidate.model_params_b is not None and candidate.model_params_b > host.max_model_params_b:
        return {
            "host_id": host.host_id,
            "measurement_basis": "estimated",
            "fit_tier": "OUT_OF_SCOPE",
            "fits": False,
            "estimated_memory_bytes": None,
            "vram_bytes": host.vram_bytes,
            "ram_bytes": host.ram_bytes,
            "unified_memory": host.unified_memory,
            "context_tokens": host.context_tokens,
            "quant": quant_info["quant"],
            "bits_per_weight": quant_info["bits_per_weight"],
            "quality_tier": quant_info["quality_tier"],
            "measured_metrics": None,
            "warnings": ["exceeds_max_params"],
        }

    # Only report measurement_basis="measured" for an exact measured_on_target matrix cell.
    if (
        capability_records
        and candidate.gguf_sha256
        and _SHA256_RE.fullmatch(candidate.gguf_sha256)
        and host.runtime_version
    ):
        lookup = lookup_exact_capability(
            capability_records,
            gguf_sha256=candidate.gguf_sha256,
            runtime_version=host.runtime_version,
            machine_profile=host.host_id,
            context_length=host.context_tokens,
            concurrent_slots=host.concurrent_slots,
            kv_cache_dtype_requested=host.kv_cache_dtype,
        )
        rec = lookup["record"]
        if lookup["matched_exact"] and rec is not None and rec["verification_status"] == "measured_on_target":
            peak_vram = rec.get("peak_vram_gb")
            peak_rss = rec.get("peak_process_rss_gb")
            fits: bool | None = None
            fit_tier = "MEASURED_FIT"
            if host.unified_memory and host.ram_bytes and peak_rss is not None:
                fits = peak_rss * (1024**3) <= host.ram_bytes * 0.90
                fit_tier = "FULL_GPU_FIT" if fits else "TOO_LARGE"
            elif host.vram_bytes and peak_vram is not None:
                if peak_vram * (1024**3) <= host.vram_bytes * 0.95:
                    fits = True
                    fit_tier = "FULL_GPU_FIT"
                elif host.ram_bytes and peak_rss is not None and peak_rss * (1024**3) <= host.ram_bytes * 0.90:
                    fits = True
                    fit_tier = "PARTIAL_OFFLOAD"
                else:
                    fits = False
                    fit_tier = "TOO_LARGE"
            elif host.ram_bytes and peak_rss is not None:
                fits = peak_rss * (1024**3) <= host.ram_bytes * 0.90
                fit_tier = "CPU_ONLY" if fits else "TOO_LARGE"
            if fits is False:
                warnings.append("insufficient_memory_measured")
            return {
                "host_id": host.host_id,
                "measurement_basis": "measured",
                "fit_tier": fit_tier,
                "fits": fits,
                "estimated_memory_bytes": None,
                "vram_bytes": host.vram_bytes,
                "ram_bytes": host.ram_bytes,
                "unified_memory": host.unified_memory,
                "context_tokens": host.context_tokens,
                "quant": quant_info["quant"],
                "bits_per_weight": quant_info["bits_per_weight"],
                "quality_tier": quant_info["quality_tier"],
                "measured_metrics": {
                    "peak_vram_gb": peak_vram,
                    "peak_process_rss_gb": peak_rss,
                    "prefill_tok_per_s": rec.get("prefill_tok_per_s"),
                    "ttft_ms": rec.get("ttft_ms"),
                    "decode_tok_per_s": rec.get("decode_tok_per_s"),
                },
                "warnings": warnings,
            }

    if not candidate.size_bytes:
        warnings.append("model_size_unknown")
        return {
            "host_id": host.host_id,
            "measurement_basis": "estimated",
            "fit_tier": "UNKNOWN",
            "fits": None,
            "estimated_memory_bytes": None,
            "vram_bytes": host.vram_bytes,
            "ram_bytes": host.ram_bytes,
            "unified_memory": host.unified_memory,
            "context_tokens": host.context_tokens,
            "quant": quant_info["quant"],
            "bits_per_weight": quant_info["bits_per_weight"],
            "quality_tier": quant_info["quality_tier"],
            "measured_metrics": None,
            "warnings": warnings,
        }

    estimate = estimate_model_hardware_fit(
        candidate.size_bytes,
        vram_bytes=host.vram_bytes,
        ram_bytes=host.ram_bytes,
        unified_memory=host.unified_memory,
        context_tokens=host.context_tokens,
    )
    tier = estimate["fit_tier"]
    if tier == "TOO_LARGE":
        fits = False
        warnings.append("insufficient_memory_estimated")
    elif tier == "UNKNOWN":
        fits = None
        warnings.append("host_memory_unknown")
    else:
        fits = True
        if tier == "PARTIAL_OFFLOAD":
            warnings.append("partial_offload_estimated")
        elif tier == "CPU_ONLY":
            warnings.append("cpu_only_estimated")

    return {
        "host_id": host.host_id,
        "measurement_basis": "estimated",
        "fit_tier": tier,
        "fits": fits,
        "estimated_memory_bytes": estimate["estimated_memory_bytes"],
        "vram_bytes": host.vram_bytes,
        "ram_bytes": host.ram_bytes,
        "unified_memory": host.unified_memory,
        "context_tokens": host.context_tokens,
        "quant": quant_info["quant"],
        "bits_per_weight": quant_info["bits_per_weight"],
        "quality_tier": quant_info["quality_tier"],
        "measured_metrics": None,
        "warnings": warnings,
    }


def evaluate_provenance(
    candidate: ModelCandidate,
    *,
    revision_pinned: bool,
) -> dict[str, Any]:
    """Validate source URL, training provenance, and trainable source metadata."""
    warnings: list[str] = []
    normalized_url, url_error, trusted_host = _validate_source_url(candidate.source_url)
    if url_error:
        warnings.append(url_error)
    elif normalized_url is None:
        warnings.append("missing_source_url")

    if candidate.unsafe_weight_files:
        warnings.append("unsafe_weight_format")

    prov_dict: dict[str, Any] = {}
    has_structured_anchor = False
    if isinstance(candidate.training_provenance, str):
        note = candidate.training_provenance.strip()
        if note:
            prov_dict = {"notes": note}
    elif isinstance(candidate.training_provenance, Mapping):
        for key in ("datasets", "base_model", "training_method", "data_license", "notes"):
            val = candidate.training_provenance.get(key)
            if val is None:
                continue
            if isinstance(val, str) and val.strip():
                prov_dict[key] = val.strip()
            elif isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                cleaned = [str(item).strip() for item in val if isinstance(item, str) and item.strip()]
                if cleaned:
                    prov_dict[key] = cleaned
        has_structured_anchor = bool(prov_dict.get("datasets") or prov_dict.get("base_model"))

    trainable_info: dict[str, Any] | None = None
    if candidate.trainable_source is not None:
        trainable_info = resolve_trainable_source(user_source=dict(candidate.trainable_source))
        if trainable_info["status"] != "ready":
            warnings.append("trainable_source_unverified")

    has_provenance = bool(prov_dict)
    if not has_provenance:
        warnings.append("missing_training_provenance")

    if url_error or candidate.unsafe_weight_files:
        trust_level = "untrusted"
    elif not has_provenance and not (trainable_info and trainable_info["status"] == "ready"):
        trust_level = "missing"
    elif (
        candidate.source_verified
        and revision_pinned
        and normalized_url is not None
        and trusted_host
        and has_structured_anchor
        and (trainable_info is None or trainable_info["status"] == "ready")
    ):
        trust_level = "verified"
    else:
        trust_level = "declared"

    return {
        "source_url": normalized_url,
        "trusted_host": trusted_host,
        "training_provenance": prov_dict or None,
        "trust_level": trust_level,
        "trainable_source_status": trainable_info["status"] if trainable_info else "not_provided",
        "warnings": warnings,
    }


def _evaluate_verification_and_metrics(
    candidate: ModelCandidate,
    *,
    offline: bool,
) -> dict[str, Any]:
    warnings: list[str] = []
    if offline:
        warnings.append("offline_mode")
        return {
            "eval_status": "untested",
            "verification_verdict": None,
            "verification_scope_sha256": None,
            "verification_split": None,
            "holdout_isolated": None,
            "not_checked": ["offline_cache_entry"],
            "verification_error": None,
            "measured_metrics": None,
            "warnings": warnings,
        }

    if candidate.verification_scope is None:
        warnings.append("candidate_untested")
        return {
            "eval_status": "untested",
            "verification_verdict": None,
            "verification_scope_sha256": None,
            "verification_split": None,
            "holdout_isolated": None,
            "not_checked": ["no_verification_scope"],
            "verification_error": None,
            "measured_metrics": None,
            "warnings": warnings,
        }

    try:
        validated = validate_verification_scope(candidate.verification_scope, verify_digest=True)
    except VerificationScopeError as exc:
        warnings.append(f"verification_scope_{exc.code}")
        return {
            "eval_status": "unverified",
            "verification_verdict": None,
            "verification_scope_sha256": None,
            "verification_split": None,
            "holdout_isolated": None,
            "not_checked": [f"verification_scope_{exc.code}"],
            "verification_error": exc.code,
            "measured_metrics": None,
            "warnings": warnings,
        }

    verdict = validated["verdict"]
    if verdict == "UNVERIFIED":
        warnings.append("candidate_untested")
        return {
            "eval_status": "untested",
            "verification_verdict": verdict,
            "verification_scope_sha256": validated["content_sha256"],
            "verification_split": validated["split"],
            "holdout_isolated": validated["holdout_isolated"],
            "not_checked": list(validated["not_checked"]),
            "verification_error": None,
            "measured_metrics": None,
            "warnings": warnings,
        }

    measured_metrics: dict[str, Any] | None = None
    if isinstance(candidate.eval_metrics, Mapping):
        score = candidate.eval_metrics.get("score")
        metric_name = candidate.eval_metrics.get("metric_name")
        if (
            isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(score)
            and isinstance(metric_name, str)
            and metric_name.strip()
        ):
            measured_metrics = {
                "metric_name": metric_name.strip(),
                "score": float(score),
                "split": validated["split"],
                "sample_count": validated["sample_count"],
                "higher_is_better": bool(candidate.eval_metrics.get("higher_is_better", True)),
            }

    return {
        "eval_status": "measured",
        "verification_verdict": verdict,
        "verification_scope_sha256": validated["content_sha256"],
        "verification_split": validated["split"],
        "holdout_isolated": validated["holdout_isolated"],
        "not_checked": list(validated["not_checked"]),
        "verification_error": None,
        "measured_metrics": measured_metrics,
        "warnings": warnings,
    }


def evaluate_candidate(
    candidate: ModelCandidate | Mapping[str, Any],
    *,
    host: TargetHostProfile | None = None,
    capability_records: Sequence[HardwareCapabilityRecord] = (),
    now: datetime | None = None,
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
    recent_window_days: float = DEFAULT_RECENT_WINDOW_DAYS,
    offline: bool = False,
) -> dict[str, Any]:
    """Evaluate a single model candidate across freshness, license, version, fit, provenance, and eval."""
    item = candidate if isinstance(candidate, ModelCandidate) else ModelCandidate.from_mapping(candidate)
    target_host = host or TargetHostProfile()
    reference = (now or datetime.now(UTC)).astimezone(UTC)

    freshness = classify_freshness(
        item.checked_at,
        now=reference,
        max_age_hours=max_age_hours,
        offline=offline,
    )
    released_dt = parse_utc_timestamp(item.released_at)
    is_recent: bool | None = None
    if released_dt is not None:
        age_days = (reference - released_dt).total_seconds() / 86400.0
        is_recent = age_days <= recent_window_days if age_days >= -1.0 else None

    license_info = classify_license(item.license, gated=item.gated)
    version_info = _evaluate_revision_and_digest(item)
    hardware_fit = evaluate_hardware_fit(item, target_host, capability_records=capability_records)
    provenance = evaluate_provenance(item, revision_pinned=version_info["revision_pinned"])
    verification = _evaluate_verification_and_metrics(item, offline=offline)

    warnings: list[str] = []
    for section in (freshness, license_info, version_info, hardware_fit, provenance, verification):
        for w in section["warnings"]:
            if w not in warnings:
                warnings.append(w)

    return {
        "repo_id": item.repo_id,
        "version": version_info["version"],
        "revision": version_info["revision"],
        "revision_pinned": version_info["revision_pinned"],
        "content_digest": version_info["content_digest"],
        "size_bytes": item.size_bytes,
        "context_tokens": item.context_tokens,
        "model_params_b": item.model_params_b,
        "checked_at": freshness["checked_at"],
        "freshness": freshness["freshness"],
        "age_hours": freshness["age_hours"],
        "offline": freshness["offline"],
        "released_at": format_utc_iso(released_dt),
        "is_recent": is_recent,
        "license": license_info["license"],
        "license_category": license_info["license_category"],
        "commercial_use_allowed": license_info["commercial_use_allowed"],
        "gated": license_info["gated"],
        "hardware_fit": hardware_fit,
        "training_provenance": provenance["training_provenance"],
        "source_url": provenance["source_url"],
        "trusted_host": provenance["trusted_host"],
        "trust_level": provenance["trust_level"],
        "trainable_source_status": provenance["trainable_source_status"],
        "eval_status": verification["eval_status"],
        "verification_verdict": verification["verification_verdict"],
        "verification_scope_sha256": verification["verification_scope_sha256"],
        "verification_split": verification["verification_split"],
        "holdout_isolated": verification["holdout_isolated"],
        "not_checked": verification["not_checked"],
        "verification_error": verification["verification_error"],
        "measured_metrics": verification["measured_metrics"],
        "downloads": item.downloads,
        "likes": item.likes,
        "tags": list(item.tags),
        "warnings": warnings,
    }


def compare_against_baseline(
    candidate_eval: Mapping[str, Any],
    baseline_eval: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare an evaluated candidate explicitly against the currently serving baseline model."""
    cand_size = candidate_eval.get("size_bytes")
    base_size = baseline_eval.get("size_bytes")
    if type(cand_size) is int and type(base_size) is int and base_size > 0:
        size_delta = cand_size - base_size
        size_ratio = round(cand_size / base_size, 4)
    else:
        size_delta = None
        size_ratio = None

    cand_ctx = candidate_eval.get("context_tokens")
    base_ctx = baseline_eval.get("context_tokens")
    context_delta = cand_ctx - base_ctx if (type(cand_ctx) is int and type(base_ctx) is int) else None

    base_lic = str(baseline_eval.get("license") or "unknown")
    cand_lic = str(candidate_eval.get("license") or "unknown")
    base_cat = str(baseline_eval.get("license_category") or "unknown")
    cand_cat = str(candidate_eval.get("license_category") or "unknown")
    license_changed = (
        None
        if (base_lic == "unknown" and cand_lic == "unknown")
        else (base_lic.lower() != cand_lic.lower() or base_cat != cand_cat)
    )
    license_regression = _LICENSE_SEVERITY.get(cand_cat, 1) > _LICENSE_SEVERITY.get(base_cat, 1)

    cand_metrics = candidate_eval.get("measured_metrics")
    base_metrics = baseline_eval.get("measured_metrics")
    score_status = "not_measured"
    score_delta: float | None = None
    score_reason: str | None = None
    metric_name: str | None = None
    split: str | None = None

    if candidate_eval.get("eval_status") != "measured" or not isinstance(cand_metrics, Mapping):
        score_reason = "candidate_untested"
    elif baseline_eval.get("eval_status") != "measured" or not isinstance(base_metrics, Mapping):
        score_reason = "baseline_untested"
    elif cand_metrics.get("metric_name") != base_metrics.get("metric_name"):
        score_reason = "metric_mismatch"
    elif cand_metrics.get("split") != base_metrics.get("split"):
        score_reason = "split_mismatch"
    else:
        score_status = "measured_delta"
        metric_name = str(cand_metrics["metric_name"])
        split = str(cand_metrics["split"])
        score_delta = round(float(cand_metrics["score"]) - float(base_metrics["score"]), 6)

    base_fit = str((baseline_eval.get("hardware_fit") or {}).get("fit_tier") or "UNKNOWN")
    cand_fit = str((candidate_eval.get("hardware_fit") or {}).get("fit_tier") or "UNKNOWN")

    return {
        "baseline_repo_id": baseline_eval.get("repo_id"),
        "baseline_version": baseline_eval.get("version"),
        "baseline_revision": baseline_eval.get("revision"),
        "size_bytes_delta": size_delta,
        "size_ratio": size_ratio,
        "context_tokens_delta": context_delta,
        "license_from": base_lic,
        "license_to": cand_lic,
        "license_changed": license_changed,
        "license_regression": license_regression,
        "hardware_fit_change": f"{base_fit}->{cand_fit}",
        "score_status": score_status,
        "metric_name": metric_name,
        "split": split,
        "measured_score_delta": score_delta,
        "score_reason": score_reason,
    }


def save_discovery_cache(
    cache_path: str | Path,
    entries: Sequence[Mapping[str, Any]],
    *,
    checked_at: str | None = None,
) -> dict[str, Any]:
    """Atomically persist local discovery cache metadata (bounded size, symlink-safe)."""
    path = Path(cache_path)
    reject_link_ancestors(path.parent)
    if path.exists() and is_link_metadata(path.lstat()):
        raise StudioError("DF618", "Discovery cache path must not be a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    stamped_at = checked_at or utc_now_iso()
    payload = {
        "schema_version": DISCOVERY_SCHEMA_VERSION,
        "checked_at": stamped_at,
        "entries": list(entries[:_MAX_CACHE_ENTRIES]),
    }
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(encoded) > _MAX_CACHE_BYTES:
        raise StudioError("DF618", "Discovery cache exceeds byte limit")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".discovery-", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(encoded)
            tmp.close()
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)
    return {"path": str(path), "checked_at": stamped_at, "count": len(payload["entries"])}


def load_discovery_cache(cache_path: str | Path) -> dict[str, Any]:
    """Load cached discovery entries with original checked_at preserved (fail-safe empty)."""
    path = Path(cache_path)
    try:
        reject_link_ancestors(path)
        if not path.is_file() or is_link_metadata(path.lstat()):
            return {"checked_at": None, "entries": []}
        raw = path.read_bytes()
        if len(raw) > _MAX_CACHE_BYTES:
            return {"checked_at": None, "entries": []}
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        return {"checked_at": None, "entries": []}
    if not isinstance(data, Mapping):
        return {"checked_at": None, "entries": []}
    cache_checked_at = data.get("checked_at") if isinstance(data.get("checked_at"), str) else None
    raw_entries = data.get("entries")
    if not isinstance(raw_entries, list):
        return {"checked_at": cache_checked_at, "entries": []}
    entries: list[dict[str, Any]] = []
    for row in raw_entries[:_MAX_CACHE_ENTRIES]:
        if isinstance(row, Mapping):
            entry = dict(row)
            if not entry.get("checked_at") and cache_checked_at:
                entry["checked_at"] = cache_checked_at
            entries.append(entry)
    return {"checked_at": cache_checked_at, "entries": entries}


def _filter_reasons(
    evaluation: Mapping[str, Any],
    *,
    require_permissive_license: bool,
    require_provenance: bool,
    allow_partial_offload: bool,
    allow_cpu_only: bool,
) -> list[str]:
    reasons: list[str] = []
    fit = evaluation["hardware_fit"]
    tier = fit["fit_tier"]
    if tier == "TOO_LARGE":
        reasons.append("too_large_for_host")
    elif tier == "OUT_OF_SCOPE":
        reasons.append("out_of_scope_params")
    elif tier == "PARTIAL_OFFLOAD" and not allow_partial_offload:
        reasons.append("partial_offload_disallowed")
    elif tier == "CPU_ONLY" and not allow_cpu_only:
        reasons.append("cpu_only_disallowed")

    if evaluation["trust_level"] == "untrusted":
        reasons.append("untrusted_source")
    elif require_provenance and evaluation["trust_level"] == "missing":
        reasons.append("missing_training_provenance")

    lic_cat = evaluation["license_category"]
    if require_permissive_license and lic_cat != "permissive":
        reasons.append(f"license_{lic_cat}")
    return reasons


def discover_models(
    candidates: Iterable[ModelCandidate | Mapping[str, Any]] | None = None,
    *,
    fetcher: Callable[[], Iterable[ModelCandidate | Mapping[str, Any]]] | None = None,
    cached_entries: Iterable[ModelCandidate | Mapping[str, Any]] = (),
    cached_catalog_path: str | Path | None = None,
    baseline: ModelCandidate | Mapping[str, Any] | None = None,
    host: TargetHostProfile | None = None,
    capability_records: Sequence[HardwareCapabilityRecord] = (),
    now: datetime | None = None,
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
    recent_window_days: float = DEFAULT_RECENT_WINDOW_DAYS,
    offline: bool = False,
    require_permissive_license: bool = False,
    require_provenance: bool = False,
    allow_partial_offload: bool = True,
    allow_cpu_only: bool = True,
) -> dict[str, Any]:
    """Evaluate and filter model candidates with honest freshness, provenance, fit, and offline state."""
    reference = (now or datetime.now(UTC)).astimezone(UTC)
    target_host = host or TargetHostProfile()
    is_offline = bool(offline)
    offline_reason: str | None = "offline_requested" if is_offline else None
    source_mode = "offline_cache" if is_offline else "live"
    cache_checked_at: str | None = None

    raw_candidates: list[ModelCandidate | Mapping[str, Any]] = []
    if not is_offline and fetcher is not None:
        try:
            raw_candidates = list(fetcher())
        except (OSError, StudioError, RuntimeError, TimeoutError) as exc:
            is_offline = True
            source_mode = "offline_cache"
            offline_reason = f"registry_unavailable:{type(exc).__name__}"
    elif not is_offline and candidates is not None:
        raw_candidates = list(candidates)

    if is_offline:
        if cached_entries:
            raw_candidates = list(cached_entries)
        elif candidates is not None:
            raw_candidates = list(candidates)
        if cached_catalog_path is not None and not raw_candidates:
            loaded = load_discovery_cache(cached_catalog_path)
            cache_checked_at = loaded["checked_at"]
            raw_candidates = loaded["entries"]

    baseline_eval = (
        evaluate_candidate(
            baseline,
            host=target_host,
            capability_records=capability_records,
            now=reference,
            max_age_hours=max_age_hours,
            recent_window_days=recent_window_days,
            offline=is_offline,
        )
        if baseline is not None
        else None
    )

    all_evaluations: list[dict[str, Any]] = []
    recommended: list[dict[str, Any]] = []
    filtered_out: list[dict[str, Any]] = []

    for raw in raw_candidates:
        if isinstance(raw, Mapping) and not raw.get("checked_at") and cache_checked_at:
            enriched = dict(raw)
            enriched["checked_at"] = cache_checked_at
            candidate_obj: ModelCandidate | Mapping[str, Any] = enriched
        else:
            candidate_obj = raw

        evaluation = evaluate_candidate(
            candidate_obj,
            host=target_host,
            capability_records=capability_records,
            now=reference,
            max_age_hours=max_age_hours,
            recent_window_days=recent_window_days,
            offline=is_offline,
        )
        if baseline_eval is not None:
            evaluation["baseline_comparison"] = compare_against_baseline(evaluation, baseline_eval)
        else:
            evaluation["baseline_comparison"] = None

        reasons = _filter_reasons(
            evaluation,
            require_permissive_license=require_permissive_license,
            require_provenance=require_provenance,
            allow_partial_offload=allow_partial_offload,
            allow_cpu_only=allow_cpu_only,
        )
        evaluation["filter_reasons"] = reasons
        all_evaluations.append(evaluation)
        if reasons:
            filtered_out.append(evaluation)
        else:
            recommended.append(evaluation)

    # Sort conservatively: measured first, then verified/declared provenance, then permissive, then fresh.
    recommended.sort(
        key=lambda row: (
            row["eval_status"] != "measured",
            {"verified": 0, "declared": 1, "missing": 2, "untrusted": 3}.get(row["trust_level"], 4),
            _LICENSE_SEVERITY.get(row["license_category"], 1),
            {"fresh": 0, "stale": 1, "unknown": 2}.get(row["freshness"], 3),
            row["repo_id"],
        )
    )

    freshness_values = {row["freshness"] for row in all_evaluations}
    if is_offline:
        overall_freshness = "stale" if "stale" in freshness_values else "unknown"
    elif not all_evaluations or "unknown" in freshness_values:
        overall_freshness = "unknown"
    elif "stale" in freshness_values:
        overall_freshness = "stale"
    else:
        overall_freshness = "fresh"

    tested_count = sum(1 for row in all_evaluations if row["eval_status"] == "measured")
    untested_count = len(all_evaluations) - tested_count

    if is_offline:
        statement = (
            "Offline fallback active: entries are served from local cache, may be stale or unknown, "
            "and are marked untested until evaluated online or with a verified local scope."
        )
    elif tested_count == 0:
        statement = (
            f"Conclusions are limited to metadata inspection of {len(all_evaluations)} candidate(s); "
            "none have verified evaluation measurements yet."
        )
    else:
        statement = (
            f"Conclusions are limited strictly to {tested_count} verified-tested candidate(s) out of "
            f"{len(all_evaluations)} evaluated ({untested_count} untested)."
        )

    return {
        "schema_version": DISCOVERY_SCHEMA_VERSION,
        "evaluated_at": format_utc_iso(reference),
        "source_mode": source_mode,
        "offline": is_offline,
        "offline_reason": offline_reason,
        "freshness": overall_freshness,
        "host_id": target_host.host_id,
        "baseline": baseline_eval,
        "recommended": recommended,
        "filtered_out": filtered_out,
        "all_evaluations": all_evaluations,
        "conclusion_scope": {
            "total_candidates": len(all_evaluations),
            "recommended_count": len(recommended),
            "filtered_out_count": len(filtered_out),
            "tested_count": tested_count,
            "untested_count": untested_count,
            "offline": is_offline,
            "freshness": overall_freshness,
            "statement": statement,
        },
    }


__all__ = [
    "DEFAULT_MAX_AGE_HOURS",
    "DEFAULT_RECENT_WINDOW_DAYS",
    "DISCOVERY_SCHEMA_VERSION",
    "PERMISSIVE_LICENSES",
    "ModelCandidate",
    "TargetHostProfile",
    "classify_freshness",
    "classify_license",
    "compare_against_baseline",
    "discover_models",
    "evaluate_candidate",
    "evaluate_hardware_fit",
    "evaluate_provenance",
    "format_utc_iso",
    "load_discovery_cache",
    "parse_utc_timestamp",
    "save_discovery_cache",
]
