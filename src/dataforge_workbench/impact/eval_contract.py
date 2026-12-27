"""Validation, digests, and data hygiene for Impact evaluation runs."""

from __future__ import annotations

import hashlib
import json
import math
import re
from statistics import mean
from typing import Any

from dataforge_workbench.security.secrets import redact_secret_text

from .models import ARTIFACT_KINDS

EVAL_RUN_SCHEMA = "dataforge.impact.eval_run.v1"
MAX_SAMPLES = 100_000
SCORE_SOURCES = frozenset({"live_eval", "machine_run", "user_imported"})
_SPLITS = {"held_out", "dev", "unknown"}


def score_source_for_tier(verification_tier: str | None) -> str:
    """Map verification tier to fail-closed score provenance label."""
    if verification_tier == "VERIFIED_LOCAL":
        return "live_eval"
    if verification_tier == "VERIFIED_HARNESS":
        return "machine_run"
    return "user_imported"
_HOME_PATH = re.compile(
    r"(?:/(?:Users|home)/[^/\\\s\"'<>|,;]+|[A-Z]:[\\/]Users[\\/][^/\\\r\n\t\"'<>|,;]+)",
    re.IGNORECASE,
)
_TOKEN = re.compile(r"\b(?:sk-|hf_|ghp_|AIza)[A-Za-z0-9_-]+")
_SECRET_KEYS = {
    "access_token", "api_key", "authorization", "client_secret", "hf_token", "password", "refresh_token",
}


def _digest(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _normalize_split(split: Any) -> str:
    if not isinstance(split, str) or (split := split.strip().lower()) not in _SPLITS:
        raise ValueError("Invalid split: expected held_out, dev, or unknown")
    return split


def _finite_score(value: Any, field: str = "score") -> float:
    if type(value) not in (int, float) or not -math.inf < value < math.inf:
        raise ValueError(f"{field} must be a finite number")
    try:
        return float(value)
    except OverflowError:
        raise ValueError(f"{field} must be a finite number") from None


def _input_digest(sample: dict) -> str | None:
    if sample.get("prompt") is not None or sample.get("reference") is not None:
        return _digest({"prompt": sample.get("prompt", ""), "reference": sample.get("reference", "")})
    return None


def redact_provenance(obj: Any) -> Any:
    """Redact credentials and home-directory prefixes in JSON-like metadata."""
    if isinstance(obj, str):
        return _HOME_PATH.sub("[REDACTED_HOME]", _TOKEN.sub("[REDACTED_TOKEN]", redact_secret_text(obj)))
    if isinstance(obj, dict):
        return {
            redact_provenance(key): "[REDACTED]" if isinstance(key, str) and key.lower() in _SECRET_KEYS
            else (value if key == "artifact_kind" and isinstance(value, str) and value in ARTIFACT_KINDS else redact_provenance(value))
            for key, value in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return type(obj)(redact_provenance(item) for item in obj)
    return obj


def validate_eval_run_payload(payload: dict) -> dict:
    """Validate an evaluation run and bind its identity to its inputs and parameters."""
    if not isinstance(payload, dict) or payload.get("schema", EVAL_RUN_SCHEMA) != EVAL_RUN_SCHEMA:
        raise ValueError(f"Expected schema {EVAL_RUN_SCHEMA}")
    samples = payload.get("samples")
    if not isinstance(samples, list) or len(samples) > MAX_SAMPLES:
        raise ValueError(f"samples must be a list of at most {MAX_SAMPLES} records")
    split = _normalize_split(payload.get("split", "unknown"))
    try:
        # Validate even metadata that will be redacted or replaced by derived fields.
        json.dumps(payload, sort_keys=True, allow_nan=False)
    except (ValueError, TypeError, RecursionError):
        raise ValueError("Eval run must contain finite JSON data") from None

    if "tool_call_breakdown" in payload:
        rates = payload["tool_call_breakdown"]
        if not isinstance(rates, dict) or any(not 0 <= _finite_score(v, "tool_call_breakdown") <= 1 for v in rates.values()):
            raise ValueError("tool_call_breakdown must contain rates between 0 and 1")
    inputs = {}
    for sample in samples:
        sample_id = sample.get("sample_id") if isinstance(sample, dict) else None
        if not isinstance(sample_id, str) or not sample_id.strip() or "\0" in sample_id:
            raise ValueError("Each sample must have a non-empty sample_id")
        if sample_id in inputs:
            raise ValueError("Duplicate sample_id in eval run")
        if "score" in sample:
            _finite_score(sample["score"])
        if "passed" in sample and type(sample["passed"]) is not bool:
            raise ValueError("sample passed must be a boolean")
        inputs[sample_id] = [sample.get("sample_digest"), _input_digest(sample)]

    suite = payload.get("suite", {key: payload.get(key) for key in ("suite_name", "rubric_id", "rubric_digest")})
    params = payload.get("eval_params", {})
    normalized = {
        **payload,
        "schema": EVAL_RUN_SCHEMA,
        "split": split,
        "suite_digest": _digest({"suite": suite, "inputs": inputs}),
        "eval_params_digest": _digest(params),
    }
    if "provenance" in payload:
        normalized["provenance"] = redact_provenance(payload["provenance"])
    return normalized


def check_split_contamination(samples, *, train_sample_digests=None, dev_sample_ids=None) -> tuple[str, list[str]]:
    """Check for overlap against the supplied training digests and dev IDs."""
    if isinstance(train_sample_digests, (str, bytes)) or isinstance(dev_sample_ids, (str, bytes)):
        raise TypeError("Expected collections of training digests and dev IDs")
    train = set(train_sample_digests or ())
    dev = set(dev_sample_ids or ())
    if any(not isinstance(value, str) or not value for value in train | dev):
        raise ValueError("Training digests and dev IDs must be non-empty strings")
    train_overlap = dev_overlap = missing_digests = 0
    for sample in samples:
        digests = {
            value for key in ("sample_digest", "digest", "doc_hash")
            if isinstance(value := sample.get(key), str) and value
        }
        if sample.get("prompt"):
            digests.add(_input_digest(sample))
        train_overlap += bool(train & digests)
        dev_overlap += sample.get("sample_id") in dev
        missing_digests += not digests

    reasons = []
    if train_overlap:
        reasons.append(f"{train_overlap} sample(s) overlap with training digests")
    if dev_overlap:
        reasons.append(f"{dev_overlap} sample(s) overlap with dev IDs")
    if reasons:
        return "CONTAMINATED", reasons
    if not train and not dev:
        return "CONTAMINATION_UNKNOWN", ["No training digests or dev IDs supplied"]
    if train and missing_digests:
        return "CONTAMINATION_UNKNOWN", [f"{missing_digests} sample(s) lack a digest for the training check"]
    return "CLEAN", []


def _summarize(samples: list[dict]) -> dict:
    count = len(samples)
    passed = sum(sample["passed"] for sample in samples)
    return {
        "sample_count": count,
        "passed_count": passed,
        "pass_rate": passed / count if count else None,
        "overall_score": mean(sample["score"] for sample in samples) if count else None,
    }
