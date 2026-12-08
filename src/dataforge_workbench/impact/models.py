"""Records shared by the Forge Impact import and evaluation workflows."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Self

from dataforge_workbench.studio.models import StudioError, utc_now_iso

IMPACT_ARTIFACT_SCHEMA = "dataforge.impact.artifact.v1"
IMPACT_EVAL_SCHEMA = "dataforge.impact.eval_run.v1"
IMPACT_COMPARISON_SCHEMA = "dataforge.impact.comparison.v1"
IMPACT_REPORT_SCHEMA = "dataforge.impact.report.v1"
IMPACT_SWEEP_SCHEMA = "dataforge.impact.lora_sweep.v1"

MODEL_FAMILIES = frozenset({"text_llm", "vlm", "whisper_asr"})
ARTIFACT_KINDS = frozenset({"hf_checkpoint", "peft_lora_adapter", "gguf_export", "hf_merged_export"})
TRAINER_SOURCES = frozenset({"unsloth", "axolotl", "llama_factory", "trl", "peft", "dataforge", "generic_hf", "unknown"})
VERIFICATION_TIERS = frozenset({"VERIFIED_LOCAL", "VERIFIED_HARNESS", "REPORT_ONLY_UNVERIFIED"})
COMPARISON_STATUSES = frozenset({"COMPARABLE", "STALE", "NOT_COMPARABLE", "INCONCLUSIVE", "CONTAMINATION_UNKNOWN"})
CONTAMINATION_STATUSES = frozenset({"CLEAN", "CONTAMINATION_UNKNOWN", "CONTAMINATED"})
GATE_VERDICTS = frozenset({"PASS", "FAIL", "INCONCLUSIVE"})


class ImpactError(StudioError):
    """Structured failure from Forge Impact."""


def canonical_sha256_json(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class _ImpactRecord:
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Self:
        return cls(**value)


@dataclass(frozen=True)
class ImpactArtifact(_ImpactRecord):
    artifact_id: str
    content_digest: str
    source_path: str
    artifact_kind: str
    model_family: str = "text_llm"
    trainer_source: str = "unknown"
    model_id: str | None = None
    model_revision: str | None = None
    base_artifact_id: str | None = None
    base_model_name_or_path: str | None = None
    base_revision: str | None = None
    lora_r: int | None = None
    lora_alpha: float | None = None
    target_modules: tuple[str, ...] = ()
    lora_scale: float = 1.0
    adapter_enabled: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    schema: str = IMPACT_ARTIFACT_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "target_modules": list(self.target_modules)}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Self:
        return cls(**{**value, "target_modules": tuple(value.get("target_modules", ()))})


@dataclass(frozen=True)
class ImpactEvalSample(_ImpactRecord):
    sample_id: str
    passed: bool | None = None
    score: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ImpactEvalRun(_ImpactRecord):
    eval_id: str
    artifact_id: str
    verification_tier: str = "REPORT_ONLY_UNVERIFIED"
    dataset_digest: str | None = None
    split: str | None = None
    harness: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    stale: bool = False
    stale_reason: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    schema: str = IMPACT_EVAL_SCHEMA


@dataclass(frozen=True)
class ImpactComparison(_ImpactRecord):
    comparison_id: str
    baseline_eval_id: str
    candidate_eval_id: str
    status: str = "INCONCLUSIVE"
    contamination_status: str = "CONTAMINATION_UNKNOWN"
    gate_verdict: str = "INCONCLUSIVE"
    metrics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    schema: str = IMPACT_COMPARISON_SCHEMA


@dataclass(frozen=True)
class LoraSweepPoint(_ImpactRecord):
    scale: float
    effective_scale: float
    result: Any = None


@dataclass(frozen=True)
class LoraSweepRecord(_ImpactRecord):
    sweep_id: str
    artifact_id: str
    points: tuple[LoraSweepPoint, ...]
    enabled: bool = True
    created_at: str = field(default_factory=utc_now_iso)
    schema: str = IMPACT_SWEEP_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "points": [point.to_dict() for point in self.points]}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Self:
        return cls(**{**value, "points": tuple(LoraSweepPoint.from_dict(point) for point in value["points"])})
