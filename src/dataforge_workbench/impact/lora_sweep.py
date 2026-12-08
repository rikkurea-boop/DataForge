"""Evaluate temporary LoRA configurations and persist their sweep results."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import replace
from itertools import islice
from typing import Any
from uuid import uuid4

from .models import ImpactArtifact, ImpactError, LoraSweepPoint, LoraSweepRecord
from .store import ImpactStore, _validate_scale

_MAX_SWEEP_POINTS = 32


def run_lora_scale_sweep(
    store: ImpactStore,
    artifact_id: str,
    *,
    scales: Iterable[float],
    enabled: bool = True,
    evaluator: Callable[[ImpactArtifact, float, bool], Any] | None = None,
) -> LoraSweepRecord:
    """Evaluate each scale and publish the sweep with its final adapter state."""
    artifact = store.get_artifact(artifact_id)
    if artifact is None or artifact.artifact_kind != "peft_lora_adapter":
        raise ImpactError("DF701", "LoRA sweep requires a registered PEFT LoRA adapter")
    if not isinstance(enabled, bool):
        raise ImpactError("DF701", "enabled must be a boolean")
    try:
        requested = list(islice(scales, _MAX_SWEEP_POINTS + 1))
    except TypeError as exc:
        raise ImpactError("DF701", "LoRA scales must be an iterable of numbers") from exc
    if not 1 <= len(requested) <= _MAX_SWEEP_POINTS:
        raise ImpactError("DF701", "LoRA sweep requires between 1 and 32 scales")
    if not artifact.lora_r or artifact.lora_r < 0 or artifact.lora_alpha is None:
        raise ImpactError("DF701", "LoRA sweep requires a positive rank and alpha metadata")

    scales = [_validate_scale(scale) for scale in requested]
    multiplier = _validate_scale(artifact.lora_alpha) / artifact.lora_r
    effective_scales = [multiplier * scale if enabled else 0.0 for scale in scales]
    if not all(math.isfinite(scale) for scale in effective_scales):
        raise ImpactError("DF701", "Effective LoRA scale must be finite")

    points = []
    for scale, effective_scale in zip(scales, effective_scales, strict=True):
        configured = replace(artifact, lora_scale=scale, adapter_enabled=enabled)
        result = None if evaluator is None else evaluator(configured, scale, enabled)
        points.append(LoraSweepPoint(scale=scale, effective_scale=effective_scale, result=result))
    sweep = LoraSweepRecord(
        sweep_id=f"imp_sweep_{uuid4().hex}", artifact_id=artifact_id, points=tuple(points), enabled=enabled,
    )

    with store.state_repo.transaction():
        if store.get_artifact(artifact_id) != artifact:
            raise ImpactError("DF701", "Adapter state changed during the LoRA sweep")
        for scale in scales:
            store.update_artifact_lora_state(artifact_id, lora_scale=scale, adapter_enabled=enabled)
        store.save_lora_sweep(sweep)
    return sweep
