"""Weight artifact, checkpoint surgery, and steering vector operations for StudioService."""

from __future__ import annotations

import contextlib
import json
import re
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

from .finetune import safe_export_slug
from .local import resolve_local_python
from .models import (
    DEFAULT_BASE_MODELS,
    SteeringVectorArtifact,
    StudioError,
    StudioRunRecord,
    require_text,
    utc_now_iso,
)
from .weights import (
    edit_adapter_weights,
    edit_steering_vector,
    inspect_checkpoint_directory,
    inspect_steering_vector,
    inspect_weights_artifact,
    stream_bake_checkpoint_weights,
)


def resolve_weights_target(
    service: Any,
    *,
    run_id: str | None = None,
    artifact_path: str | None = None,
) -> tuple[Path, StudioRunRecord | None]:
    """Resolve and validate a `.safetensors` or `.zip` weights target from a run or path."""
    clean_run = (run_id or "").strip()
    clean_path = (artifact_path or "").strip()
    if clean_run:
        source_run = service._load_run(clean_run)
        if source_run.kind not in {"finetune", "weight_surgery"}:
            raise StudioError("DF618", f"Run {source_run.run_id} is not a weights run")
        raw = source_run.artifacts.get("adapter_zip_path") or source_run.artifacts.get("edited_weights_path")
        if not raw:
            raise StudioError(
                "DF102",
                f"Fine-tune run {source_run.run_id} does not have a local weights artifact",
            )
        target = Path(raw)
    elif clean_path:
        source_run = None
        target = Path(clean_path)
        if not target.is_absolute():
            raise StudioError("DF618", "Weight artifact path must be absolute")
    else:
        raise StudioError("DF618", "Provide either run_id or path to inspect weights")

    try:
        st = target.lstat()
    except OSError:
        raise StudioError("DF102", f"Weights file not found: {target}") from None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise StudioError("DF103", f"Weights path must be a regular non-symlink file: {target}")
    if target.suffix.lower() not in {".safetensors", ".zip"}:
        raise StudioError("DF103", f"Unsupported weights file suffix: {target.suffix}")
    return target, source_run


def weights_inspect(
    service: Any,
    *,
    run_id: str | None = None,
    artifact_path: str | None = None,
) -> dict[str, Any]:
    """Inspect a local checkpoint directory, `.safetensors` file, or adapter archive."""
    clean_run = (run_id or "").strip()
    clean_path = (artifact_path or "").strip()
    if not clean_run and clean_path:
        target_dir = Path(clean_path)
        if not target_dir.is_absolute():
            raise StudioError("DF618", "Weight artifact path must be absolute")
        try:
            st = target_dir.lstat()
        except OSError:
            raise StudioError("DF102", f"Weights path not found: {target_dir}") from None
        if stat.S_ISLNK(st.st_mode):
            raise StudioError("DF103", f"Weights path must not be a symlink: {target_dir}")
        if stat.S_ISDIR(st.st_mode):
            inspection = inspect_checkpoint_directory(target_dir)
            inferred_base: str | None = None
            cfg_json = target_dir / "config.json"
            if cfg_json.is_file():
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    cfg_data = json.loads(cfg_json.read_text(encoding="utf-8"))
                    if isinstance(cfg_data, Mapping):
                        raw_b = cfg_data.get("_name_or_path") or cfg_data.get("model_type")
                        if isinstance(raw_b, str) and raw_b.strip():
                            inferred_base = raw_b.strip()
            return {
                **inspection,
                "run_id": None,
                "base_model": inferred_base,
            }
    target, source_run = service._resolve_weights_target(run_id=run_id, artifact_path=artifact_path)
    inspection = inspect_weights_artifact(target)
    cfg = inspection.get("adapter_config")
    inferred_base = cfg.get("base_model_name_or_path") if isinstance(cfg, Mapping) else None
    return {
        **inspection,
        "run_id": source_run.run_id if source_run else None,
        "base_model": source_run.base_model if source_run else inferred_base,
    }


def weights_edit(
    service: Any,
    *,
    run_id: str | None = None,
    artifact_path: str | None = None,
    output_name: str,
    global_scale: float = 1.0,
    layer_scales: Mapping[str, float] | None = None,
    zero_modules: Sequence[str] = (),
) -> dict[str, Any]:
    """Scale or zero tensors in an adapter archive or `.safetensors` artifact and record a Studio run."""
    target, source_run = service._resolve_weights_target(run_id=run_id, artifact_path=artifact_path)
    clean_output = require_text(output_name, "output_name", max_chars=128)
    safe_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", clean_output).strip("._-") or "edited"
    now = utc_now_iso()
    new_run_id = f"ft-edit-{uuid4().hex}"
    suffix = target.suffix.lower()
    dst_path = service.studio_dir / "adapters" / new_run_id / f"{safe_slug}_adapter{suffix}"
    edit_summary = edit_adapter_weights(
        target,
        dst_path,
        global_scale=global_scale,
        layer_scales=layer_scales,
        zero_modules=zero_modules,
    )
    inspection = inspect_weights_artifact(dst_path)
    cfg = inspection.get("adapter_config")
    base_model = (
        source_run.base_model
        if source_run is not None
        else str((cfg or {}).get("base_model_name_or_path") or DEFAULT_BASE_MODELS[0])
    )
    artifacts: dict[str, Any] = {"source_run_id": source_run.run_id if source_run else ""}
    if suffix == ".zip":
        artifacts["adapter_zip_path"] = str(dst_path)
    else:
        artifacts["edited_weights_path"] = str(dst_path)

    run = StudioRunRecord(
        run_id=new_run_id,
        kind="finetune" if suffix == ".zip" else "weight_surgery",
        status="completed",
        execution_mode=source_run.execution_mode if source_run else "notebook_fallback",
        base_model=base_model,
        runtime_spec="local_weight_edit",
        created_at=now,
        updated_at=utc_now_iso(),
        config_summary={
            "output_name": clean_output,
            "edited_from": source_run.run_id if source_run else str(target),
            "global_scale": float(edit_summary["global_scale"]),
            "layer_scales": dict(edit_summary["layer_scales"]),
            "zero_modules": list(edit_summary["zero_modules"]),
            "modified_tensors": int(edit_summary["modified_tensors"]),
        },
        artifacts=artifacts,
    )
    service._save_run(run)
    return {
        "run": run.to_dict(),
        "edit_summary": edit_summary,
        "inspection": {
            **inspection,
            "run_id": new_run_id,
            "base_model": base_model,
        },
    }


def weights_stream_bake(
    service: Any,
    *,
    source_path: str,
    mode: str = "orthogonalize",
    output_name: str = "",
    vector_id: str | None = None,
    alpha: float = 1.0,
    layer_indices: Sequence[int] | None = None,
    target_submodules: Sequence[str] = ("o_proj", "down_proj"),
    layer_scale: float = 1.0,
) -> dict[str, Any]:
    """Run O(1) RAM shard-by-shard multi-layer weight surgery on local HF checkpoints."""
    clean_src = require_text(source_path, "source_path", max_chars=2048)
    src_path = Path(clean_src)
    try:
        st = src_path.lstat()
    except OSError:
        raise StudioError("DF102", f"Checkpoint path not found: {src_path}") from None
    if stat.S_ISLNK(st.st_mode):
        raise StudioError("DF103", f"Checkpoint path must not be a symlink: {src_path}")

    clean_mode = str(mode or "orthogonalize").strip().lower()
    clean_vec_id = (vector_id or "").strip()
    direction: list[float] | None = None
    vec: SteeringVectorArtifact | None = None
    if clean_vec_id:
        vec = service._load_vector(clean_vec_id)
        try:
            vec_payload = json.loads(Path(vec.vector_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StudioError("DF618", f"Invalid steering vector payload: {exc}") from exc
        raw_dir = vec_payload.get("vector") if isinstance(vec_payload, Mapping) else None
        if not isinstance(raw_dir, list) or not raw_dir:
            raw_dir = vec_payload.get("direction") if isinstance(vec_payload, Mapping) else None
        if isinstance(raw_dir, list) and raw_dir:
            direction = [float(x) for x in raw_dir]
    if clean_mode in {"orthogonalize", "bias_shift"} and not direction:
        raise StudioError(
            "DF618",
            f"Streaming {clean_mode} requires a vector_id with dense steering weights",
        )

    now = utc_now_iso()
    run_id = f"surg-{uuid4().hex}"
    slug = safe_export_slug(output_name.strip() or f"{src_path.name}-{clean_mode}", fallback=run_id)
    out_dir = service.exports_dir / f"{run_id}_{slug}"

    cfg = service.get_config()
    surgery = stream_bake_checkpoint_weights(
        source_path=src_path,
        output_dir=out_dir,
        mode=clean_mode,
        direction=direction,
        alpha=float(alpha) if not isinstance(alpha, bool) else float("nan"),
        layer_indices=layer_indices,
        target_submodules=target_submodules,
        layer_scale=layer_scale,
        numpy_python=resolve_local_python(cfg.local_python),
    )

    base_model = vec.base_model if vec is not None else src_path.name
    cfg_file = (src_path if src_path.is_dir() else src_path.parent) / "config.json"
    if vec is None and cfg_file.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(cfg_data, Mapping):
                cand = cfg_data.get("_name_or_path") or cfg_data.get("model_type")
                if isinstance(cand, str) and cand.strip():
                    base_model = cand.strip()

    run = StudioRunRecord(
        run_id=run_id,
        kind="weight_surgery",
        status="completed",
        execution_mode="local",
        base_model=base_model,
        runtime_spec="local_streaming_surgery",
        created_at=now,
        updated_at=utc_now_iso(),
        config_summary=dict(surgery),
        artifacts={
            "source_path": str(src_path),
            "output_dir": str(out_dir),
            "manifest_path": str(out_dir / "dataforge_weight_surgery_manifest.json"),
        },
    )
    service._save_run(run)
    return {
        "run": run.to_dict(),
        "surgery": surgery,
        "output_dir": str(out_dir),
    }


def vector_inspect(service: Any, *, vector_id: str) -> dict[str, Any]:
    """Inspect a saved steering vector's distribution and top neuron attributions."""
    vec = service._load_vector(vector_id)
    return inspect_steering_vector(vec.vector_path, meta=vec.to_dict())


def vector_edit(
    service: Any,
    *,
    vector_id: str,
    new_trait_name: str | None = None,
    scale: float = 1.0,
    clamp_abs: float | None = None,
    zero_neuron_indices: Sequence[int] = (),
    keep_top_k: int | None = None,
    normalize: bool = True,
) -> dict[str, Any]:
    """Edit a saved steering vector and register a derived ``SteeringVectorArtifact``."""
    src_vec = service._load_vector(vector_id)
    clean_trait = (
        require_text(new_trait_name, "new_trait_name", max_chars=128)
        if new_trait_name and new_trait_name.strip()
        else f"{src_vec.trait}-edited"
    )
    now = utc_now_iso()
    new_vector_id = f"vec-{uuid4().hex}"
    dst_weights_path = service.vectors_dir / "weights" / f"{new_vector_id}.json"
    inspection = edit_steering_vector(
        src_vec.vector_path,
        dst_weights_path,
        scale=scale,
        clamp_abs=clamp_abs,
        zero_neuron_indices=zero_neuron_indices,
        keep_top_k=keep_top_k,
        normalize=normalize,
        new_trait=clean_trait,
    )
    new_artifact = SteeringVectorArtifact(
        vector_id=new_vector_id,
        trait=clean_trait,
        base_model=src_vec.base_model,
        target_layers=src_vec.target_layers,
        layer_fraction=src_vec.layer_fraction,
        pair_count=src_vec.pair_count,
        vector_dim=int(inspection["vector_dim"]),
        top_neurons=tuple(inspection["top_neurons"]),
        vector_path=str(dst_weights_path),
        notebook_path=src_vec.notebook_path,
        source="local_vector_edit",
        created_at=now,
    )
    service._save_vector(new_artifact)
    return {
        "vector": new_artifact.to_dict(),
        "inspection": {**inspection, "vector_id": new_vector_id},
    }
