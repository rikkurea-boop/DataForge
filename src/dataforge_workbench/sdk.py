"""Standalone offline-capable Python SDK facade for DataForge (DF-067)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dataforge_workbench.impact.moe_eq4 import evaluate_llamacpp_eq4_gate
from dataforge_workbench.labs.forge_hub import (
    ForgeHubSharePackage,
    RevocationRegistry,
    create_share_package,
    verify_package_access,
)
from dataforge_workbench.labs.model_git import ModelGitStore
from dataforge_workbench.labs.multi_adapter import AdapterSpec, compose_adapters
from dataforge_workbench.labs.notebook_sync import (
    export_workspace_to_notebook,
    import_notebook_to_workspace,
)
from dataforge_workbench.studio.recipes_advanced import (
    build_adapter_comparison_spec,
    mask_responses_only,
)

SUPPORTED_API_VERSION = "1.4.0"
MIN_COMPATIBLE_API_VERSION = "1.0.0"


def _parse_semver(version: str) -> tuple[int, int, int]:
    parts = version.strip().split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"Invalid semver version '{version}'; expected MAJOR.MINOR.PATCH")
    return int(parts[0]), int(parts[1]), int(parts[2])


def check_compatibility(client_version: str) -> dict[str, Any]:
    """Check whether a client version is compatible with this SDK API version."""
    c_ver = _parse_semver(client_version)
    s_ver = _parse_semver(SUPPORTED_API_VERSION)
    m_ver = _parse_semver(MIN_COMPATIBLE_API_VERSION)

    if c_ver[0] != s_ver[0]:
        return {
            "compatible": False,
            "client_version": client_version,
            "supported_version": SUPPORTED_API_VERSION,
            "reason": "major_version_mismatch",
        }
    if c_ver < m_ver:
        return {
            "compatible": False,
            "client_version": client_version,
            "supported_version": SUPPORTED_API_VERSION,
            "reason": "below_minimum_compatible_version",
        }
    if c_ver > s_ver:
        return {
            "compatible": False,
            "client_version": client_version,
            "supported_version": SUPPORTED_API_VERSION,
            "reason": "client_newer_than_sdk",
        }
    return {
        "compatible": True,
        "client_version": client_version,
        "supported_version": SUPPORTED_API_VERSION,
        "reason": "ok",
    }


class DataForgeSDK:
    """Stable, offline-capable facade over DataForge labs, impact, and recipes."""

    def __init__(self, workspace: Path | str | None = None) -> None:
        self.workspace = Path(workspace) if workspace is not None else None

    def api_version(self) -> str:
        return SUPPORTED_API_VERSION

    def check_compatibility(self, client_version: str) -> dict[str, Any]:
        return check_compatibility(client_version)

    def create_model_git(
        self,
        db_path: Path | str,
        *,
        blob_root: Path | str | None = None,
    ) -> ModelGitStore:
        return ModelGitStore(db_path, blob_root=blob_root)

    def compose_adapters(
        self,
        adapters: list[AdapterSpec],
        *,
        work_dir: Path | str,
        source_artifact: Path | str,
        merge_weights: bool = False,
        adapter_paths: dict[str, Path | str] | None = None,
        merge_method: str = "iso_c",
        merge_alpha: float = 1.0,
    ) -> dict[str, Any]:
        """Validate adapter compatibility and write a provenance manifest with an isolated copy.

        In default mode (``merge_weights=False``), this does NOT mathematically merge
        adapter weights; it returns ``mode="manifest_and_copy"`` and
        ``weights_merged=False``. Pass ``merge_weights=True`` with real PEFT LoRA
        ``.safetensors`` files in ``adapter_paths`` to delegate weight merging to
        ``dataforge_workbench.studio.lora_surgery.merge_lora_safetensors_adapters``,
        producing a dense F32 LoRA delta file (distinct from a full merged base model).
        """
        return compose_adapters(
            adapters,
            work_dir=work_dir,
            source_artifact=source_artifact,
            merge_weights=merge_weights,
            adapter_paths=adapter_paths,
            merge_method=merge_method,
            merge_alpha=merge_alpha,
        )

    def build_recipe(self, **kwargs: Any) -> dict[str, Any]:
        return build_adapter_comparison_spec(**kwargs)

    def mask_responses_only(
        self,
        turns: list[dict[str, str]],
        *,
        ignore_index: int = -100,
    ) -> dict[str, Any]:
        return mask_responses_only(turns, ignore_index=ignore_index)

    def evaluate_moe_gate(self, **kwargs: Any) -> dict[str, Any]:
        return evaluate_llamacpp_eq4_gate(**kwargs)

    def create_share_package(
        self,
        bundle: dict[str, Any],
        *,
        include_fields: list[str],
        license_id: str,
        source_provenance: dict[str, Any],
    ) -> ForgeHubSharePackage:
        return create_share_package(
            bundle,
            include_fields=include_fields,
            license_id=license_id,
            source_provenance=source_provenance,
        )

    def verify_share_package(
        self,
        package: ForgeHubSharePackage,
        registry: RevocationRegistry,
    ) -> dict[str, Any]:
        return verify_package_access(package, registry)

    def export_notebook(self, workspace_state: dict[str, Any], path: Path | str) -> Path:
        """Export sanitized config, logs, and results to a ``state_sync_notebook`` snapshot.

        This writes a portable JSON-state snapshot (not a Colab training notebook)
        whose code cell decodes ``DATAFORGE_SNAPSHOT`` safely via ``json.loads(...)``.
        Secrets are stripped at all nesting levels while model fields such as
        ``max_tokens`` and ``tokenizer`` are preserved.
        """
        return export_workspace_to_notebook(workspace_state, path)

    def import_notebook(self, path: Path | str) -> dict[str, Any]:
        """Statically import config, logs, and results from a ``state_sync_notebook``.

        Reads ``metadata.dataforge_state`` as JSON only (never executes notebook
        cells), re-scrubs secrets at all nesting levels while preserving model
        config fields (``max_tokens``, ``tokenizer``, etc.), and returns provenance
        metadata distinguishing this snapshot from a Colab training notebook.
        """
        return import_notebook_to_workspace(path)


__all__ = [
    "MIN_COMPATIBLE_API_VERSION",
    "SUPPORTED_API_VERSION",
    "DataForgeSDK",
    "check_compatibility",
]
