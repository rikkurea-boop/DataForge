"""Post-clamp effective settings digest computation with provenance trust labels."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from dataforge_workbench.state.repository import canonical_json

from .models import LOCAL_EXECUTION_MODES, StudioError
from .training_config import _canonical_setting

TRUST_LOCAL_VERIFIED = "local_verified"
TRUST_REMOTE_SELF_REPORTED = "remote_self_reported"
_VALID_TRUST_LEVELS = frozenset({TRUST_LOCAL_VERIFIED, TRUST_REMOTE_SELF_REPORTED})


@dataclass(frozen=True)
class RuntimeEffectiveSettings:
    """Comparison between planned training settings and post-clamp runtime values."""

    planned_digest: str
    runtime_digest: str
    clamped_fields: dict[str, dict[str, Any]]
    effective_settings: dict[str, Any]
    trust_level: str

    @property
    def drifted(self) -> bool:
        return bool(self.clamped_fields)

    def to_dict(self) -> dict[str, Any]:
        return {
            "planned_digest": self.planned_digest,
            "runtime_digest": self.runtime_digest,
            "drifted": self.drifted,
            "clamped_fields": {k: dict(v) for k, v in self.clamped_fields.items()},
            "effective_settings": dict(self.effective_settings),
            "trust_level": self.trust_level,
        }


def compute_runtime_effective_settings(
    *,
    planned_settings: Mapping[str, Any],
    actual_overrides: Mapping[str, Any],
    dataset_sha256: str,
    planned_digest: str = "",
    trust_level: str = TRUST_LOCAL_VERIFIED,
    reasons: Mapping[str, str] | None = None,
) -> RuntimeEffectiveSettings:
    """Compute post-clamp ``effective_settings_digest`` matching training_config canonicalization."""
    if trust_level not in _VALID_TRUST_LEVELS:
        raise StudioError("DF618", f"Unsupported runtime trust_level: {trust_level!r}")
    if not isinstance(dataset_sha256, str) or not dataset_sha256.strip():
        raise StudioError("DF618", "dataset_sha256 is required to compute runtime_digest")
    if any(not isinstance(k, str) for k in planned_settings) or any(not isinstance(k, str) for k in actual_overrides):
        raise StudioError("DF618", "Effective settings keys must be strings")

    merged = {**planned_settings, **actual_overrides}
    clamped: dict[str, dict[str, Any]] = {}
    reason_map = reasons or {}
    for key, actual_val in actual_overrides.items():
        planned_canonical = _canonical_setting(planned_settings.get(key))
        actual_canonical = _canonical_setting(actual_val)
        if planned_canonical != actual_canonical:
            clamped[key] = {
                "planned": planned_canonical,
                "effective": actual_canonical,
                "reason": str(reason_map.get(key) or "runtime_clamp"),
            }

    try:
        canonical_merged = _canonical_setting(merged)
        payload = canonical_json(
            {
                "dataset_sha256": dataset_sha256,
                "settings": canonical_merged,
            }
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise StudioError("DF618", "Runtime effective settings must be serializable as finite JSON") from exc

    return RuntimeEffectiveSettings(
        planned_digest=str(planned_digest or ""),
        runtime_digest=f"sha256:{hashlib.sha256(payload).hexdigest()}",
        clamped_fields=clamped,
        effective_settings=canonical_merged,
        trust_level=trust_level,
    )


def reconcile_runtime_digest(
    planned_settings: Mapping[str, Any],
    *,
    reported_overrides: Mapping[str, Any],
    dataset_sha256: str,
    planned_digest: str = "",
    execution_mode: str = "local",
    reasons: Mapping[str, str] | None = None,
) -> RuntimeEffectiveSettings:
    """Reconcile runtime settings while labeling remote runner reports as ``remote_self_reported``."""
    trust_level = TRUST_LOCAL_VERIFIED if execution_mode in LOCAL_EXECUTION_MODES else TRUST_REMOTE_SELF_REPORTED
    return compute_runtime_effective_settings(
        planned_settings=planned_settings,
        actual_overrides=reported_overrides,
        dataset_sha256=dataset_sha256,
        planned_digest=planned_digest,
        trust_level=trust_level,
        reasons=reasons,
    )
