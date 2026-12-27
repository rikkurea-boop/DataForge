"""Move an approved Behavior Lab export to a separate LoRA training run."""

from collections.abc import Callable
from hashlib import file_digest
from os import fstat
from pathlib import Path

from .models import StudioError


def verify_artifact(path: str | Path, sha256: str) -> int:
    """Stream the exact bytes, even for checkpoints larger than memory."""
    with Path(path).open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != sha256:
            raise StudioError("DF618", "Artifact SHA-256 mismatch")
        return fstat(stream.fileno()).st_size


def prepare_training_handoff(
    *,
    dataset_path: str | Path,
    dataset_count: int,
    lora_recipe: dict,
    original_artifact_path: str | Path,
    original_sha256: str,
    serving_active: bool,
    serving_port: int,
    serving_model_id: str,
    serving_device: str,
    same_device: bool,
    release_inference_fn: Callable[[], bool] | None = None,
) -> dict:
    """Accept path/count from behavior.build_dataset. Release requires explicit success."""
    if type(serving_active) is not bool or type(same_device) is not bool:
        raise StudioError("DF618", "Explicit serving and device status required")
    if (
        type(dataset_count) is not int
        or dataset_count < 1
        or not isinstance(lora_recipe, dict)
        or not lora_recipe
    ):
        raise StudioError("DF618", "Approved records and a LoRA recipe are required")
    with Path(dataset_path).open(encoding="utf-8") as stream:
        if sum(bool(line.strip()) for line in stream) != dataset_count:
            raise StudioError("DF618", "Approved dataset count mismatch")
    size = verify_artifact(original_artifact_path, original_sha256)
    warning = None
    if serving_active:
        warning = (
            f"Clients using {serving_model_id} on port {serving_port} "
            f"may lose access to inference on {serving_device} during training."
        )
    released = False
    if serving_active and same_device:
        try:
            released = (
                release_inference_fn is not None and release_inference_fn() is True
            )
        except Exception as exc:
            raise StudioError("DF618", f"{warning} Inference release failed") from exc
        if not released:
            raise StudioError("DF618", f"{warning} Inference release unconfirmed")
    return {
        "status": "ready",
        "dataset_path": str(dataset_path),
        "dataset_count": dataset_count,
        "lora_recipe": dict(lora_recipe),
        "client_warning": warning,
        "inference_released": released,
        "original_artifact_path": str(original_artifact_path),
        "original_sha256": original_sha256,
        "original_size_bytes": size,
    }


def run_handoff_with_preservation(handoff: dict, train_fn: Callable) -> dict:
    """Give the trainer only dataset and recipe. Verify integrity on every exit."""
    path, digest = handoff["original_artifact_path"], handoff["original_sha256"]
    if handoff["status"] != "ready":
        raise StudioError("DF618", "Training handoff is not ready")
    size = verify_artifact(path, digest)
    try:
        result = train_fn(handoff["dataset_path"], dict(handoff["lora_recipe"]))
    finally:
        if verify_artifact(path, digest) != size:
            raise StudioError("DF618", "Original artifact size changed")
    return {
        "result": result,
        "original_preserved": True,
        "original_sha256": digest,
        "original_size_bytes": size,
    }


def handoff_behavior_dataset_to_studio(
    workspace: str | Path,
    *,
    out_dir: str | Path | None = None,
    format: str = "sft",
    objective: str | None = None,
    display_name: str | None = None,
    trait: str | None = None,
) -> dict:
    """Export approved Behavior Lab train cases (excluding holdout) and register them in Studio."""
    import json
    from uuid import uuid4

    from dataforge_workbench.behavior.dataset_builder import build_dataset
    from dataforge_workbench.behavior.store import BehaviorStore

    from .pairs import (
        ContrastivePair,
        StudioPairStore,
        export_preference_from_dataset_rows,
        import_sft_pairs_file,
    )
    from .models import stable_digest

    if format not in ("sft", "preference"):
        raise StudioError("DF618", "Expected sft or preference format")
    resolved_objective = (
        ("sft" if format == "sft" else "dpo")
        if objective is None
        else objective.strip().lower()
    )
    if format == "sft" and resolved_objective != "sft":
        raise StudioError("DF618", "SFT export format requires objective='sft'")
    if format == "preference" and resolved_objective not in ("dpo", "orpo"):
        raise StudioError("DF618", "Preference export format requires objective='dpo' or 'orpo'")

    ws = Path(workspace)
    export_dir = Path(out_dir) if out_dir is not None else ws / "behavior" / "exports" / uuid4().hex
    with BehaviorStore(ws) as store:
        export = build_dataset(store, export_dir, format=format)

    export_path = Path(export["path"])
    with export_path.open("rb") as stream:
        raw_bytes = stream.read()
        stream.seek(0)
        dataset_sha256 = file_digest(stream, "sha256").hexdigest()
    nonempty_lines = [line for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    if len(nonempty_lines) != export["count"]:
        raise StudioError("DF618", "Approved dataset count mismatch")

    if format == "sft":
        label = (display_name or "").strip() or f"Behavior Lab SFT ({export['count']})"
        imported = import_sft_pairs_file(ws, export_path, display_name=label)
        accepted = int(imported["accepted_count"])
        if accepted <= 0:
            raise StudioError("DF812", "No accepted SFT training pairs remained after QA filtering")
        return {
            "status": "ready",
            "format": "sft",
            "objective": "sft",
            "dataset_path": str(export_path),
            "dataset_count": export["count"],
            "accepted_count": accepted,
            "skipped_count": int(imported["skipped_count"]),
            "holdout_count": export["holdout_count"],
            "manifest_artifact_id": imported["manifest_artifact_id"],
            "dataset_id": imported["dataset_id"],
            "display_name": imported["display_name"],
            "preference_source": None,
            "pair_trait_filter": None,
            "sha256": dataset_sha256,
        }

    pair_trait = (trait or "").strip() or f"behavior_lab_{dataset_sha256[:12]}"
    rows = [json.loads(line) for line in nonempty_lines]
    pref_report = export_preference_from_dataset_rows(
        ws, rows, trait=pair_trait, output_name=pair_trait,
    )
    if pref_report["valid_count"] != len(rows):
        raise StudioError(
            "DF618",
            "Preference handoff rejected conflicting or invalid rows",
        )
    pair_store = StudioPairStore(ws)
    pending_pairs = [
        ContrastivePair(
            pair_id=stable_digest(
                "pair",
                {
                    "trait": pair_trait,
                    "prompt": row["prompt"].strip(),
                    "positive_response": row["chosen"].strip(),
                    "negative_response": row["rejected"].strip(),
                },
            ),
            trait=pair_trait,
            prompt=row["prompt"].strip(),
            positive_response=row["chosen"].strip(),
            negative_response=row["rejected"].strip(),
            source_dataset_id=pair_trait,
            source_record_id=f"behavior-{idx:06d}",
            tags=("behavior_lab", resolved_objective, "train"),
        )
        for idx, row in enumerate(rows)
    ]
    pair_store.add_pairs(pending_pairs)
    label = (display_name or "").strip() or f"Behavior Lab {resolved_objective.upper()} ({pref_report['valid_count']})"
    return {
        "status": "ready",
        "format": "preference",
        "objective": resolved_objective,
        "dataset_path": pref_report["path"],
        "dataset_count": export["count"],
        "accepted_count": int(pref_report["valid_count"]),
        "skipped_count": int(pref_report["dropped_count"]),
        "holdout_count": export["holdout_count"],
        "manifest_artifact_id": "",
        "dataset_id": pair_trait,
        "display_name": label,
        "preference_source": "pairs",
        "pair_trait_filter": pair_trait,
        "sha256": pref_report["sha256"],
    }
