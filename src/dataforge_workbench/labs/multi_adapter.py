"""Multi-adapter compatibility checking, provenance manifest, and isolated copy helper (DF-056, DF-101).

By default, ``compose_adapters()`` validates compatibility, writes a provenance
manifest, and copies ``source_artifact`` — it does NOT mathematically merge
adapter weights. To perform real LoRA weight merging on PEFT ``.safetensors``
adapter files, pass ``merge_weights=True`` together with ``adapter_paths``,
which delegates to
``dataforge_workbench.studio.lora_surgery.merge_lora_safetensors_adapters`` and
emits a dense F32 LoRA delta file (distinct from a full merged base model).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_CHUNK_SIZE = 1024 * 1024
MAX_CONSUMER_PARAMS_B = 70.0
_REAL_MERGE_BACKEND = "dataforge_workbench.studio.lora_surgery.merge_lora_safetensors_adapters"


@dataclass(frozen=True)
class AdapterSpec:
    adapter_id: str
    base_model: str
    rank: int
    target_modules: tuple[str, ...]
    scale: float
    sha256: str
    params_b: float


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_adapters(adapters: list[AdapterSpec]) -> None:
    if not adapters:
        raise ValueError("At least one adapter is required")
    base = adapters[0].base_model.strip()
    if not base:
        raise ValueError("base_model must be non-empty")
    seen_ids: set[str] = set()
    for spec in adapters:
        if spec.adapter_id in seen_ids:
            raise ValueError(f"Duplicate adapter_id '{spec.adapter_id}'")
        seen_ids.add(spec.adapter_id)
        if spec.base_model.strip() != base:
            raise ValueError(
                f"Incompatible base_model for '{spec.adapter_id}': {spec.base_model} != {base}"
            )
        if spec.rank <= 0:
            raise ValueError(f"Adapter '{spec.adapter_id}' rank must be > 0")
        if not spec.target_modules:
            raise ValueError(f"Adapter '{spec.adapter_id}' target_modules must be non-empty")
        if not (0.0 < spec.scale <= 4.0):
            raise ValueError(f"Adapter '{spec.adapter_id}' scale must be in (0, 4]")
        if spec.params_b <= 0 or spec.params_b > MAX_CONSUMER_PARAMS_B:
            raise ValueError(
                f"Adapter '{spec.adapter_id}' params_b={spec.params_b} exceeds <= {MAX_CONSUMER_PARAMS_B}B scope"
            )
        if len(spec.sha256.strip()) != 64:
            raise ValueError(f"Adapter '{spec.adapter_id}' sha256 must be 64 hex chars")


def compose_adapters(
    adapters: list[AdapterSpec],
    *,
    work_dir: Path | str,
    source_artifact: Path | str,
    deterministic_order: bool = True,
    merge_weights: bool = False,
    adapter_paths: dict[str, Path | str] | None = None,
    merge_method: str = "iso_c",
    merge_alpha: float = 1.0,
) -> dict[str, Any]:
    """Validate adapter compatibility and produce a manifest (+ isolated copy or real LoRA delta merge).

    Never mutates ``source_artifact``.

    - Default mode (``merge_weights=False``): validates compatibility, writes a
      reproducible provenance manifest, and copies ``source_artifact`` verbatim.
      Reports ``mode="manifest_and_copy"`` and ``weights_merged=False`` because
      weight coefficients (``scale``) are NOT applied to tensor bytes in this mode.
    - Real merge mode (``merge_weights=True``): requires at least 2 real PEFT
      LoRA ``.safetensors`` files in ``adapter_paths`` matching every
      ``AdapterSpec.sha256``, and delegates to
      ``dataforge_workbench.studio.lora_surgery.merge_lora_safetensors_adapters``.
      Emits a dense F32 LoRA delta file (NOT a full merged base model) and
      reports ``mode="lora_delta_merge"`` and ``weights_merged=True``.
    """
    _validate_adapters(adapters)
    src = Path(source_artifact)
    if not src.is_file():
        raise FileNotFoundError(f"Source artifact not found: {src}")

    if not merge_weights and adapter_paths is not None:
        raise ValueError(
            "Pass merge_weights=True when providing adapter_paths for real weight merging"
        )

    ordered = sorted(adapters, key=lambda a: a.adapter_id) if deterministic_order else list(adapters)
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_sha = _sha256_file(src)

    provenance = [
        {
            "order": idx,
            "adapter_id": spec.adapter_id,
            "base_model": spec.base_model,
            "rank": spec.rank,
            "target_modules": list(spec.target_modules),
            "scale": spec.scale,
            "sha256": spec.sha256.lower(),
            "params_b": spec.params_b,
        }
        for idx, spec in enumerate(ordered)
    ]
    manifest_core = {
        "schema_version": 1,
        "base_model": ordered[0].base_model,
        "source_artifact_sha256": source_sha,
        "deterministic_order": deterministic_order,
        "adapters": provenance,
    }
    composition_digest = hashlib.sha256(
        json.dumps(manifest_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    if merge_weights:
        if len(ordered) < 2:
            raise ValueError("Real adapter weight merging requires at least 2 adapters")
        if adapter_paths is None:
            raise ValueError(
                "Real adapter weight merging requires adapter_paths mapping each adapter_id "
                f"to a LoRA .safetensors file (delegates to {_REAL_MERGE_BACKEND})"
            )
        missing = [spec.adapter_id for spec in ordered if spec.adapter_id not in adapter_paths]
        if missing:
            raise ValueError(f"Missing adapter_paths entries for: {', '.join(missing)}")
        extra = sorted(set(adapter_paths) - {spec.adapter_id for spec in ordered})
        if extra:
            raise ValueError(f"Unknown adapter_paths entries: {', '.join(extra)}")

        ordered_paths: list[Path] = []
        for spec in ordered:
            path = Path(adapter_paths[spec.adapter_id])
            if not path.is_file():
                raise FileNotFoundError(
                    f"Adapter file not found for '{spec.adapter_id}': {path}"
                )
            actual_sha = _sha256_file(path)
            if actual_sha != spec.sha256.strip().lower():
                raise ValueError(
                    f"Adapter file SHA-256 mismatch for '{spec.adapter_id}': "
                    f"expected {spec.sha256.lower()}, got {actual_sha}"
                )
            ordered_paths.append(path)

        from dataforge_workbench.studio.lora_surgery import (
            merge_lora_safetensors_adapters,
        )

        merged_path = out_dir / "merged_lora_delta.safetensors"
        receipt_path = out_dir / "merged_lora_delta.safetensors.receipt.json"
        if merged_path.resolve() == src.resolve():
            raise ValueError("Merged delta output path must differ from source_artifact")

        merge_receipt = merge_lora_safetensors_adapters(
            ordered_paths,
            merged_path,
            method=merge_method,
            scales=[spec.scale for spec in ordered],
            alpha=merge_alpha,
            receipt_path=receipt_path,
        )
        merged_sha = _sha256_file(merged_path)
        if merged_sha != merge_receipt["output_digest"]:
            raise RuntimeError(
                f"Merged LoRA delta integrity check failed: expected {merge_receipt['output_digest']}, got {merged_sha}"
            )

        manifest: dict[str, Any] = {
            **manifest_core,
            "composition_digest": composition_digest,
            "mode": "lora_delta_merge",
            "weights_merged": True,
            "artifact_kind": "dense_f32_lora_delta",
            "real_merge_backend": _REAL_MERGE_BACKEND,
            "merge_method": merge_method,
            "merge_alpha": merge_alpha,
            "merged_artifact_path": str(merged_path),
            "merged_artifact_sha256": merged_sha,
            "merge_receipt": merge_receipt,
            "source_mutated": False,
            "composed_copy_path": None,
        }
    else:
        copy_path = out_dir / f"composed_{src.name}"
        shutil.copy2(src, copy_path)
        manifest = {
            **manifest_core,
            "composition_digest": composition_digest,
            "mode": "manifest_and_copy",
            "weights_merged": False,
            "artifact_kind": "source_copy_with_manifest",
            "real_merge_backend": _REAL_MERGE_BACKEND,
            "source_mutated": False,
            "composed_copy_path": str(copy_path),
        }

    manifest_path = out_dir / "composition_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest
