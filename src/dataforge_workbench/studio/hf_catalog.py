"""Pinned Hugging Face file catalogs and a workspace-local download ledger."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from dataforge_workbench.security.paths import (
    is_link_metadata,
    open_artifact_file,
    pin_artifact_directory,
)
from dataforge_workbench.security.secrets import redact_secret_text
from dataforge_workbench.state import LocalFileLock

from .models import StudioError, utc_now_iso

_QUANT_TIERS = {
    "ultra_compact": {
        "IQ1_S": 1.56, "IQ1_M": 1.75, "IQ2_XXS": 2.06, "IQ2_XS": 2.31, "IQ2_S": 2.5,
        "IQ2_M": 2.7, "Q2_K": 2.625, "Q3_K_S": 3.4375, "Q3_K_M": 3.4375,
        "Q3_K_L": 3.4375, "IQ3_XXS": 3.06, "IQ3_XS": 3.3, "IQ3_S": 3.5, "IQ3_M": 3.7,
    },
    "balanced": {
        "Q4_0": 4.5, "Q4_K_S": 4.5, "Q4_K_M": 4.5, "Q5_0": 5.5, "Q5_K_S": 5.5,
        "Q5_K_M": 5.5, "IQ4_XS": 4.25, "IQ4_NL": 4.5,
    },
    "high_quality": {"Q6_K": 6.5625, "Q8_0": 8.5},
    "lossless": {"F16": 16.0, "BF16": 16.0},
}
_QUANTS = {quant: (bits, tier) for tier, values in _QUANT_TIERS.items() for quant, bits in values.items()}
_QUANT_TAG = re.compile(r"(?<![A-Z0-9])(" + "|".join(sorted(_QUANTS, key=len, reverse=True)) + r")(?![A-Z0-9_])")
_SHARD = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf", re.IGNORECASE)
_PREFER_QUANTS = ("Q4_K_M", "Q5_K_M", "IQ4_XS")

CURATED_STARTER_FILTERS = {
    "all": {"safetensors_only": False},
    "gguf": {"has_gguf": True},
    "safetensors": {"safetensors_only": True},
    "vlm": {"model_family_hint": "vlm"},
    "whisper_asr": {"model_family_hint": "whisper_asr"},
    "vietnamese": {"language": "vi"},
}


def parse_gguf_quant(filename: str) -> dict[str, Any]:
    name = PurePosixPath(filename).name.upper()
    match = _QUANT_TAG.search(name.removesuffix(".GGUF")) if name.endswith(".GGUF") else None
    quant = match[1] if match else "UNKNOWN"
    bits, tier = _QUANTS.get(quant, (None, "unknown"))
    return {"quant": quant, "bits_per_weight": bits, "quality_tier": tier, "recommended": quant == "Q4_K_M"}


def recommend_gguf_quant(files: Sequence[dict[str, Any]]) -> None:
    available = {item["quant"] for item in files}
    preferred = next((quant for quant in _PREFER_QUANTS if quant in available), None)
    for item in files:
        item["recommended"] = item["quant"] == preferred


def gguf_shard_group(path: str) -> tuple[str, int] | None:
    match = _SHARD.fullmatch(path)
    return (match[1], int(match[3])) if match else None


def hf_file_size(entry: Mapping[str, Any]) -> int:
    lfs = entry.get("lfs")
    size = lfs.get("size") if isinstance(lfs, Mapping) else None
    if type(size) is not int or size < 0:
        size = entry.get("size")
    return size if type(size) is int and 0 < size < 2**63 else 0


def estimate_model_hardware_fit(
    file_bytes: int, *, vram_bytes: int | None = None, ram_bytes: int | None = None,
    unified_memory: bool = False, context_tokens: int = 4096,
) -> dict[str, Any]:
    estimated = max(0, int(file_bytes * 1.15) + int(context_tokens * 65_536))
    if unified_memory and ram_bytes:
        tier = "FULL_GPU_FIT" if estimated <= int(ram_bytes * 0.75) else "TOO_LARGE"
    elif vram_bytes and estimated <= int(vram_bytes * 0.90):
        tier = "FULL_GPU_FIT"
    elif vram_bytes and ram_bytes and estimated <= int((vram_bytes + ram_bytes) * 0.80):
        tier = "PARTIAL_OFFLOAD"
    elif ram_bytes and estimated <= int(ram_bytes * 0.80):
        tier = "CPU_ONLY"
    elif vram_bytes is None and ram_bytes is None:
        tier = "UNKNOWN"
    else:
        tier = "TOO_LARGE"
    return {
        "fit_tier": tier, "estimated_memory_bytes": estimated, "vram_bytes": vram_bytes,
        "ram_bytes": ram_bytes, "unified_memory": bool(unified_memory),
    }


def build_model_file_catalog(
    repo_id: str, revision: str, tree_entries: Sequence[Mapping[str, Any]], *,
    kind: str = "model", vram_bytes: int | None = None, ram_bytes: int | None = None,
    unified_memory: bool = False,
) -> dict[str, Any]:
    from .huggingface import classify_hf_repo_file

    if kind not in {"model", "dataset"}:
        raise StudioError("DF618", "kind must be 'model' or 'dataset'")

    def fit(size: int) -> dict[str, Any]:
        result = estimate_model_hardware_fit(
            size, vram_bytes=vram_bytes, ram_bytes=ram_bytes, unified_memory=unified_memory,
        )
        if not size:
            result["fit_tier"] = "UNKNOWN"
        return result

    gguf, safetensors, configs, datasets, blocked = [], [], [], [], []
    shard_groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for entry in tree_entries:
        if entry.get("type", "file") != "file":
            continue
        path = entry.get("path") or entry.get("rfilename")
        if not isinstance(path, str) or not path:
            continue
        try:
            allowed, reason = classify_hf_repo_file(path, kind=kind)
        except StudioError:
            allowed, reason = False, "unsafe_path"
        if not allowed:
            blocked.append({"path": path, "reason": reason})
            continue
        lfs = entry.get("lfs")
        oid = lfs.get("oid") if isinstance(lfs, Mapping) else None
        file = {
            "path": path, "size_bytes": hf_file_size(entry),
            "lfs_oid": oid if isinstance(oid, str) and re.fullmatch(r"[0-9a-f]{64}", oid) else None,
        }
        if reason == "gguf":
            variant = {**file, **parse_gguf_quant(path)}
            gguf.append(variant)
            if group := gguf_shard_group(path):
                shard_groups.setdefault(group, []).append(variant)
            else:
                variant["hardware_fit"] = fit(file["size_bytes"])
        elif reason == "safetensors" and path.lower().endswith(".safetensors"):
            safetensors.append(file)
        elif reason == "dataset_file":
            datasets.append(file)
        else:
            configs.append(file)

    for (_, shard_count), shards in shard_groups.items():
        paths = sorted(shard["path"] for shard in shards)
        total_size = sum(shard["size_bytes"] for shard in shards)
        complete = len(paths) == len(set(paths)) == shard_count
        fit_result = fit(total_size if complete and all(shard["size_bytes"] for shard in shards) else 0)
        for shard in shards:
            shard.update({"hardware_fit": fit_result, "shard_count": shard_count, "variant_size_bytes": total_size})
    recommend_gguf_quant(gguf)
    total_safetensors = sum(file["size_bytes"] for file in safetensors)
    return {
        "repo_id": repo_id, "revision": revision, "kind": kind, "gguf_variants": gguf,
        "safetensors_bundle": {
            "files": safetensors, "total_bytes": total_safetensors,
            "is_lora_adapter": any(PurePosixPath(file["path"]).name.lower() == "adapter_config.json" for file in configs),
            "hardware_fit": fit(total_safetensors if all(file["size_bytes"] for file in safetensors) else 0),
        },
        "config_files": configs, "dataset_files": datasets, "blocked_files": blocked,
    }


_MAX_DOWNLOADS = 100
_MAX_LEDGER_BYTES = 512 * 1024
_DOWNLOAD_ID = re.compile(r"[a-f0-9]{64}")
_ACTIVE = {"queued", "downloading", "finalizing"}
_STATUSES = _ACTIVE | {"completed", "failed", "cancelled"}


def _clean_download(entry: Mapping[str, Any]) -> dict[str, Any]:
    row = {
        key: redact_secret_text(value)[:limit]
        for key, limit in (("repo_id", 128), ("revision", 40), ("file", 256), ("updated_at", 64))
        if isinstance(value := entry.get(key), str)
    }
    row.update(download_id=entry["download_id"], status=entry["status"])
    if entry.get("kind") in ("model", "dataset"):
        row["kind"] = entry["kind"]
    for key in ("downloaded_bytes", "total_bytes"):
        value = entry.get(key)
        if value is None or type(value) is int and 0 <= value < 2**63:
            row[key] = value
    return row


def list_downloads(hf_dir: str | Path) -> list[dict[str, Any]]:
    try:
        with open_artifact_file((Path(hf_dir) / "downloads.json").absolute()) as stream:
            body = stream.read(_MAX_LEDGER_BYTES + 1)
        if len(body) > _MAX_LEDGER_BYTES:
            return []
        entries = json.loads(body)
    except (OSError, ValueError):
        return []
    if not isinstance(entries, list):
        return []
    return [
        _clean_download(row) for row in entries[:_MAX_DOWNLOADS]
        if isinstance(row, dict) and isinstance(row.get("download_id"), str)
        and _DOWNLOAD_ID.fullmatch(row["download_id"])
        and isinstance(row.get("status"), str) and row["status"] in _STATUSES
        and row.get("kind") in ("model", "dataset", None)
    ]


def _write_downloads(hf_dir: Path, entries: list[dict[str, Any]]) -> None:
    body = json.dumps(entries, separators=(",", ":")).encode("ascii")
    if len(body) > _MAX_LEDGER_BYTES:
        raise StudioError("DF618", "Hugging Face download ledger exceeds byte limit")
    with tempfile.NamedTemporaryFile(dir=hf_dir, prefix=".downloads-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(body)
            stream.close()
            os.replace(temporary, hf_dir / "downloads.json")
        finally:
            temporary.unlink(missing_ok=True)


def record_download_state(
    hf_dir: str | Path, download_id: str, *, status: str, restart: bool = False, **fields: Any,
) -> dict[str, Any]:
    if not _DOWNLOAD_ID.fullmatch(download_id) or status not in _STATUSES:
        raise StudioError("DF618", "Invalid Hugging Face download state")
    root = Path(hf_dir)
    with LocalFileLock(root / ".locks" / "downloads.lock", timeout=10):
        rows = list_downloads(root)
        previous = next((row for row in rows if row["download_id"] == download_id), {})
        if previous.get("status") == "cancelled" and not restart:
            return previous
        entry = _clean_download({
            **({} if restart else previous), **fields, "download_id": download_id,
            "status": status, "updated_at": utc_now_iso(),
        })
        others = [row for row in rows if row["download_id"] != download_id]
        active = [row for row in others if row["status"] in _ACTIVE]
        if len(active) >= _MAX_DOWNLOADS:
            raise StudioError("DF618", "Hugging Face download queue is full")
        keep = _MAX_DOWNLOADS - 1 - len(active)
        historical = [row for row in others if row["status"] not in _ACTIVE][:keep]
        _write_downloads(root, [entry, *active, *historical])
        return entry


def cancel_download(hf_dir: str | Path, download_id: str, *, cleanup_partial: bool = False) -> dict[str, Any]:
    if not _DOWNLOAD_ID.fullmatch(download_id):
        raise StudioError("DF618", "Invalid Hugging Face download ID")
    root = Path(hf_dir)
    with LocalFileLock(root / ".locks" / "downloads.lock", timeout=10):
        rows = list_downloads(root)
        entry = next((row for row in rows if row["download_id"] == download_id), None)
        if entry is None:
            raise StudioError("DF618", "Hugging Face download ID was not found")
        if entry["status"] in {"queued", "downloading"}:
            entry.update(status="cancelled", updated_at=utc_now_iso())
            _write_downloads(root, rows)
        if cleanup_partial and entry["status"] in {"cancelled", "failed"}:
            staging_root = root.absolute() / ".staging"
            pending = [staging_root / download_id]
            try:
                if staging_root.is_dir() and not is_link_metadata(staging_root.lstat()):
                    pending.extend(
                        candidate for candidate in staging_root.iterdir()
                        if candidate.name.startswith(f"{download_id[:16]}--") and not is_link_metadata(candidate.lstat())
                    )
            except OSError:
                pass
            while pending:
                directory = pending.pop()
                try:
                    with (
                        pin_artifact_directory(directory) as fd,
                        os.scandir(fd if fd is not None else directory) as entries,
                    ):
                        for path in entries:
                            if is_link_metadata(path.stat(follow_symlinks=False)):
                                continue
                            if path.is_dir(follow_symlinks=False):
                                pending.append(directory / path.name)
                            elif path.name.endswith(".part") and path.is_file(follow_symlinks=False):
                                try:
                                    target = path.name if fd is not None else directory / path.name
                                    os.unlink(target, dir_fd=fd)
                                except OSError:
                                    # The running transfer may have removed or still hold the file.
                                    continue
                except (OSError, ValueError):
                    continue
        return entry
