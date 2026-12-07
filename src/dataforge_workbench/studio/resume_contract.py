"""Fail-closed checkpoint resume contracts and Colab fallback verification."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataforge_workbench.security.paths import reject_link_ancestors

from .checkpoint_manifest import (
    CHECKPOINT_MANIFEST_FILENAME,
    CheckpointManifest,
    verify_checkpoint_manifest,
)
from .models import StudioError, _workspace_dir, validate_checkpoint_path


@dataclass(frozen=True)
class ResumeExpectation:
    """Expected bindings that a checkpoint must satisfy before resuming training."""

    recipe_id: str | None = None
    plan_digest: str | None = None
    dataset_digest: str | None = None
    effective_settings_digest: str | None = None
    base_model: str | None = None
    model_revision: str | None = None
    require_manifest: bool = True


@dataclass(frozen=True)
class ResumeDecision:
    """Resolved resume mode (``'fresh'`` or ``'resume'``) and verified checkpoint metadata."""

    mode: str
    checkpoint_path: str | None
    manifest: CheckpointManifest | None
    reason: str


def _normalized_opt(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise StudioError("DF618", "resume_from_checkpoint must be a string")
    validate_checkpoint_path(value)
    stripped = value.strip()
    return stripped or None


def _verify_resume_directory(
    raw_path: str,
    *,
    expectation: ResumeExpectation | None,
) -> tuple[Path, CheckpointManifest | None]:
    try:
        resolved = _workspace_dir(raw_path)
    except ValueError as exc:
        raise StudioError("DF618", f"Unsafe resume checkpoint path: {exc}") from exc
    if not resolved.exists() and not resolved.is_symlink():
        raise StudioError("DF618", "Resume checkpoint directory does not exist; refusing silent restart")
    try:
        reject_link_ancestors(resolved)
    except (OSError, ValueError) as exc:
        raise StudioError("DF618", f"Unsafe resume checkpoint path: {exc}") from exc
    if not resolved.is_dir():
        raise StudioError("DF618", "Resume checkpoint directory does not exist; refusing silent restart")

    has_manifest = (resolved / CHECKPOINT_MANIFEST_FILENAME).is_file()
    need_manifest = expectation.require_manifest if expectation is not None else has_manifest
    if not need_manifest and not has_manifest:
        return resolved, None

    exp = expectation or ResumeExpectation()
    manifest = verify_checkpoint_manifest(
        resolved,
        expected_plan_digest=exp.plan_digest,
        expected_dataset_digest=exp.dataset_digest,
        expected_effective_settings_digest=exp.effective_settings_digest,
        expected_base_model=exp.base_model,
        expected_recipe_id=exp.recipe_id,
        require_local_verification=True,
    )
    if exp.model_revision and manifest.model_revision != exp.model_revision:
        raise StudioError(
            "DF618",
            f"Checkpoint model_revision mismatch (expected {exp.model_revision!r}, got {manifest.model_revision!r})",
        )
    return resolved, manifest


def resolve_resume_decision(
    requested_checkpoint: str | None,
    *,
    fallback_checkpoint: str | None = None,
    expectation: ResumeExpectation | None = None,
    allow_fresh_on_missing_fallback: bool = False,
) -> ResumeDecision:
    """Fail-closed resolution of explicit or fallback resume checkpoints.

    Unlike legacy best-effort behavior, an explicit requested checkpoint OR a fallback
    checkpoint (unless ``allow_fresh_on_missing_fallback=True``) fails closed when
    missing, symlinked, tampered, or incompatible with ``expectation``.
    """
    explicit = _normalized_opt(requested_checkpoint)
    if explicit is not None:
        resolved, manifest = _verify_resume_directory(explicit, expectation=expectation)
        return ResumeDecision(
            mode="resume",
            checkpoint_path=str(resolved),
            manifest=manifest,
            reason="explicit_checkpoint_verified",
        )

    fallback = _normalized_opt(fallback_checkpoint)
    if fallback is not None:
        try:
            resolved_dir = _workspace_dir(fallback)
        except ValueError as exc:
            raise StudioError("DF618", f"Unsafe fallback checkpoint path: {exc}") from exc
        if not resolved_dir.exists():
            if allow_fresh_on_missing_fallback:
                return ResumeDecision(
                    mode="fresh",
                    checkpoint_path=None,
                    manifest=None,
                    reason="fallback_checkpoint_missing",
                )
            raise StudioError(
                "DF618",
                "Fallback resume checkpoint is missing; refusing silent restart from scratch",
            )
        resolved, manifest = _verify_resume_directory(fallback, expectation=expectation)
        return ResumeDecision(
            mode="resume",
            checkpoint_path=str(resolved),
            manifest=manifest,
            reason="fallback_checkpoint_verified",
        )

    return ResumeDecision(
        mode="fresh",
        checkpoint_path=None,
        manifest=None,
        reason="no_checkpoint_requested",
    )


def verify_colab_fallback_resume(
    fallback_state: Mapping[str, Any],
    *,
    require_resume_when_checkpoint_seen: bool = True,
) -> None:
    """Reject silent retrain-from-scratch when Colab fallback ran after a prior checkpoint."""
    if not isinstance(fallback_state, Mapping):
        raise StudioError("DF618", "fallback_state must be a mapping")
    if not require_resume_when_checkpoint_seen:
        return
    if fallback_state.get("fallback_triggered") and fallback_state.get("last_checkpoint"):
        last_ckpt = str(fallback_state.get("last_checkpoint") or "").strip()
        resumed = str(fallback_state.get("resumed_checkpoint") or "").strip()
        if not resumed or resumed != last_ckpt:
            raise StudioError(
                "DF618",
                "Colab fallback did not confirm checkpoint resume; refusing silent restart from scratch",
            )
