"""Evaluation provenance and content-addressed rubric digests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .models import stable_digest


def compute_rubric_digest(rubric: Mapping[str, Any]) -> str:
    """Compute a deterministic digest of rubric rules and pass threshold independent of rubric_id."""
    payload = {
        "pass_threshold": rubric.get("pass_threshold", 70.0),
        "rules": list(rubric.get("rules") or ()),
    }
    return stable_digest("rubric_content", payload)


def extract_speech_profiles(speech_metrics: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Return normalized profile identifiers recorded in a speech_metrics summary."""
    if not isinstance(speech_metrics, Mapping):
        return ()
    profiles: list[str] = []
    reports = speech_metrics.get("groups")
    candidates = reports if isinstance(reports, Sequence) and not isinstance(reports, (str, bytes)) else (speech_metrics,)
    for report in candidates:
        if not isinstance(report, Mapping):
            continue
        config = report.get("normalization_config")
        if isinstance(config, Mapping):
            profile = config.get("profile")
            if isinstance(profile, str) and profile:
                profiles.append(profile)
            else:
                profiles.append("legacy_v1")
    return tuple(dict.fromkeys(profiles))


def compute_eval_provenance(
    rubric: Mapping[str, Any],
    samples: Sequence[Mapping[str, Any]],
    speech_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact provenance envelope binding rubric content, inputs, outputs, and speech profiles."""
    sample_inputs = [
        (
            sample.get("sample_id", ""),
            sample.get("prompt", ""),
            sample.get("reference", ""),
            bool(sample.get("reference_missing")),
        )
        for sample in samples
    ]
    sample_outputs = [
        (sample.get("sample_id", ""), sample.get("output", ""))
        for sample in samples
    ]
    return {
        "rubric_digest": compute_rubric_digest(rubric),
        "input_digest": stable_digest("eval_inputs", sample_inputs),
        "output_digest": stable_digest("eval_outputs", sample_outputs),
        "normalization_profiles": list(extract_speech_profiles(speech_metrics)),
    }
