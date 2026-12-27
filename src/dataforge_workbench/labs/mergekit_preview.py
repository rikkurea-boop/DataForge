"""MergeKit preview, resource estimator, license audit, and copy merge preview (DF-057, DF-101)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

_CHUNK_SIZE = 1024 * 1024
MAX_CONSUMER_PARAMS_B = 70.0
ALLOWED_LICENSES = frozenset({
    "apache-2.0",
    "mit",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc-by-4.0",
    "isc",
    "unlicense",
})
RESTRICTED_TOKENS = ("agpl", "gpl", "sspl", "non-commercial", "nc-", "proprietary")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file_exclusive_verified(src: Path, dst: Path) -> str:
    """Copy ``src`` to a non-existent ``dst`` in streaming chunks and verify SHA-256."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_digest = hashlib.sha256()
    try:
        with src.open("rb") as src_fh, dst.open("xb") as dst_fh:
            for chunk in iter(lambda: src_fh.read(_CHUNK_SIZE), b""):
                src_digest.update(chunk)
                dst_fh.write(chunk)
            dst_fh.flush()
            os.fsync(dst_fh.fileno())
    except FileExistsError:
        raise
    except BaseException:
        dst.unlink(missing_ok=True)
        raise

    src_sha = src_digest.hexdigest()
    dst_sha = _sha256_file(dst)
    if dst_sha != src_sha:
        dst.unlink(missing_ok=True)
        raise RuntimeError(
            f"Copied file integrity check failed for '{dst}': expected {src_sha}, got {dst_sha}"
        )
    try:
        shutil.copymode(src, dst)
    except OSError:
        pass
    return dst_sha


def _audit_license(license_id: str) -> tuple[bool, str]:
    normalized = license_id.strip().lower()
    if not normalized:
        return False, "missing_license"
    if any(token in normalized for token in RESTRICTED_TOKENS):
        return False, f"restricted_license:{normalized}"
    if normalized not in ALLOWED_LICENSES:
        return False, f"unapproved_license:{normalized}"
    return True, "approved"


def _render_yaml_preview(config: dict[str, Any]) -> str:
    lines = [
        f"merge_method: {config.get('merge_method', 'linear')}",
        f"dtype: {config.get('dtype', 'bfloat16')}",
        "models:",
    ]
    for model in config.get("models", []):
        lines.append(f"  - model: {model['model_id']}")
        if "weight" in model:
            lines.append("    parameters:")
            lines.append(f"      weight: {model['weight']}")
    return "\n".join(lines) + "\n"


def preview_mergekit_plan(config: dict[str, Any]) -> dict[str, Any]:
    """Validate consumer scope, estimate RAM/disk, and audit model licenses."""
    models = config.get("models")
    if not isinstance(models, list) or len(models) < 2:
        raise ValueError("MergeKit preview requires at least 2 models")

    dtype = str(config.get("dtype", "bfloat16")).strip().lower()
    bytes_per_param = 2 if dtype in {"float16", "bfloat16"} else 4

    total_params_b = 0.0
    max_single_params_b = 0.0
    license_findings: list[dict[str, Any]] = []
    license_ok = True

    for idx, entry in enumerate(models):
        model_id = str(entry.get("model_id", "")).strip()
        if not model_id:
            raise ValueError(f"models[{idx}].model_id is required")
        params_b = float(entry.get("params_b", 0.0))
        if params_b <= 0:
            raise ValueError(f"models[{idx}].params_b must be > 0")
        total_params_b += params_b
        max_single_params_b = max(max_single_params_b, params_b)
        ok, reason = _audit_license(str(entry.get("license", "")))
        if not ok:
            license_ok = False
        license_findings.append({"model_id": model_id, "license": entry.get("license", ""), "ok": ok, "reason": reason})

    if max_single_params_b > MAX_CONSUMER_PARAMS_B or total_params_b > MAX_CONSUMER_PARAMS_B:
        raise ValueError(
            f"MergeKit preview exceeds <= {MAX_CONSUMER_PARAMS_B}B consumer scope (total={total_params_b}B)"
        )

    # Approximate peak RAM = largest input + output buffer + 1.25x safety margin.
    estimated_disk_gb = round(max_single_params_b * bytes_per_param, 2)
    estimated_ram_gb = round((max_single_params_b * bytes_per_param * 2.0) * 1.15, 2)
    return {
        "schema_version": 1,
        "merge_method": str(config.get("merge_method", "linear")),
        "dtype": dtype,
        "model_count": len(models),
        "total_params_b": round(total_params_b, 3),
        "estimated_ram_gb": estimated_ram_gb,
        "estimated_disk_gb": estimated_disk_gb,
        "license_audit_passed": license_ok,
        "license_findings": license_findings,
        "yaml_preview": _render_yaml_preview(config),
    }


def execute_merge_preview_on_copy(
    config: dict[str, Any],
    *,
    source_files: dict[str, Path | str],
    output_dir: Path | str,
) -> dict[str, Any]:
    """Run an isolated copy merge preview without modifying source files."""
    plan = preview_mergekit_plan(config)
    if not plan["license_audit_passed"]:
        raise PermissionError("Merge preview blocked due to license audit failure")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    yaml_path = out / "mergekit_preview.yaml"
    yaml_path.write_text(plan["yaml_preview"], encoding="utf-8")

    copies_root = out / "copies"
    planned_copies: list[tuple[str, Path, Path]] = []
    for idx, (model_id, src_raw) in enumerate(sorted(source_files.items())):
        src = Path(src_raw)
        if not src.is_file():
            raise FileNotFoundError(f"Source file missing for '{model_id}': {src}")
        key_hash = hashlib.sha256(
            f"{model_id}\0{src.resolve()}".encode()
        ).hexdigest()[:12]
        dst = copies_root / f"{idx:03d}_{key_hash}" / src.name
        if dst.exists():
            raise FileExistsError(f"Refusing to overwrite existing preview copy: {dst}")
        planned_copies.append((model_id, src, dst))

    copied_hashes: dict[str, str] = {}
    copied_paths: dict[str, str] = {}
    for model_id, src, dst in planned_copies:
        dst_sha = _copy_file_exclusive_verified(src, dst)
        copied_hashes[model_id] = dst_sha
        copied_paths[model_id] = str(dst)

    unique_paths = set(copied_paths.values())
    if (
        len(copied_paths) != len(source_files)
        or len(unique_paths) != len(source_files)
        or len(copied_hashes) != len(source_files)
    ):
        raise RuntimeError(
            "Merge preview copy verification failed: copy count or unique paths mismatch"
        )

    report = {
        **plan,
        "source_mutated": False,
        "yaml_path": str(yaml_path),
        "copied_output_hashes": copied_hashes,
        "copied_output_paths": copied_paths,
        "copied_file_count": len(copied_paths),
    }
    report_path = out / "merge_preview_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report
