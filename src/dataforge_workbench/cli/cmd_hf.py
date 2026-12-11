"""Standalone commands for inspecting pinned Hugging Face downloads."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dataforge_workbench.security.paths import (
    contained_destination,
    open_artifact_file,
    reject_link_ancestors,
)
from dataforge_workbench.security.secrets import redact_secret_text
from dataforge_workbench.studio.hf_catalog import (
    build_model_file_catalog,
    cancel_download,
    list_downloads,
)
from dataforge_workbench.studio.huggingface import (
    HF_MAX_JSON_BYTES,
    HF_MAX_REPOSITORY_FILES,
)
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.service import StudioService


def _memory_bytes(value: int | None) -> int | None:
    if value is None:
        return None
    if not 0 <= value <= 2**32 - 1:
        raise StudioError("DF618", "Memory in MiB must be between 0 and 4294967295")
    return value * 1024**2


def _model_paths(directory: Path, files: list[Any]) -> dict[str, str | None]:
    paths: dict[str, str | None] = {"artifact_path": None, "base_model_path": None}
    names = [file["path"] for file in files if isinstance(file, Mapping) and isinstance(file.get("path"), str)]
    if any(name.lower().endswith(".safetensors") for name in names):
        paths["base_model_path"] = str(directory)
        if any(name.rsplit("/", 1)[-1] in {"config.json", "adapter_config.json"} for name in names):
            paths["artifact_path"] = str(directory)
        return paths

    ggufs = sorted(name for name in names if name.lower().endswith(".gguf"))
    if ggufs:
        try:
            file = contained_destination(directory, ggufs[0])
            reject_link_ancestors(file)
            if file.is_file():
                paths["base_model_path"] = str(file)
                if len(ggufs) == 1:
                    paths["artifact_path"] = str(file)
        except (OSError, ValueError):
            pass
    return paths


def _pulled_library(hf_dir: Path, kind: str) -> list[dict[str, Any]]:
    base = hf_dir / ("models" if kind == "model" else "datasets")
    try:
        reject_link_ancestors(base)
    except (OSError, ValueError):
        return []
    manifests = []
    for path in base.glob("*/manifest.json"):
        try:
            manifests.append((path.lstat().st_mtime_ns, path))
        except OSError:
            continue
    items = []
    for _, path in sorted(manifests, reverse=True)[:100]:
        try:
            with open_artifact_file(path) as stream:
                body = stream.read(HF_MAX_JSON_BYTES + 1)
            if len(body) > HF_MAX_JSON_BYTES:
                continue
            raw = json.loads(body)
            files = raw["files"]
            if not isinstance(files, list):
                continue
            item = {
                "repo_id": redact_secret_text(str(raw["repo_id"]))[:128],
                "kind": kind,
                "revision": str(raw["revision"])[:40],
                "local_dir": str(path.parent),
                "total_bytes": max(0, min(int(raw.get("total_bytes", 0)), 2**63 - 1)),
                "file_count": len(files),
                "pulled_at": str(raw.get("pulled_at", ""))[:64],
            }
        except (AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError):
            continue
        if kind == "model":
            item.update(_model_paths(path.parent, files))
        items.append(item)
    return items


def _hf_command(args: argparse.Namespace, json_output: bool) -> int:
    try:
        workspace = args.workspace.resolve()
        hf_dir = workspace / "studio" / "hf"
        if args.hf_command == "cancel":
            entry = cancel_download(hf_dir, args.download_id, cleanup_partial=args.cleanup_partial)
            result = {"ok": True, "download": entry}
        elif args.hf_command == "tree":
            service = StudioService(workspace)
            vram_bytes = _memory_bytes(args.vram_mb)
            ram_bytes = _memory_bytes(args.ram_mb)
            client = service._hf_client_factory(service._read_hf_token())
            entries = client.list_tree(args.repo_id, args.revision, kind=args.kind)
            if len(entries) > HF_MAX_REPOSITORY_FILES:
                raise StudioError("DF618", "Hugging Face repository exceeds file limit")
            result = build_model_file_catalog(
                args.repo_id.strip(), args.revision.strip(), entries, kind=args.kind,
                vram_bytes=vram_bytes, ram_bytes=ram_bytes, unified_memory=args.unified,
            )
            has_readme = any(
                isinstance(entry, Mapping)
                and str(entry.get("path") or entry.get("rfilename") or "").strip().lower() == "readme.md"
                for entry in entries
            )
            readme_markdown = ""
            if has_readme:
                try:
                    readme_markdown = client.fetch_readme(args.repo_id, args.revision, kind=args.kind)
                except Exception:
                    readme_markdown = ""
            result["readme_markdown"] = readme_markdown
        else:
            result = {
                "downloads": list_downloads(hf_dir),
                "pulled_models": _pulled_library(hf_dir, "model"),
                "pulled_datasets": _pulled_library(hf_dir, "dataset"),
            }
    except StudioError as exc:
        print(json.dumps({"ok": False, "error": redact_secret_text(exc.message), "code": exc.code}))
        return 1
    except (OSError, RuntimeError, ValueError):
        message = "Could not access the workspace Hugging Face download state"
        if json_output:
            print(json.dumps({"ok": False, "error": message, "code": "DF618"}))
        else:
            print(message, file=sys.stderr)
        return 1
    print(json.dumps(result, indent=None if json_output else 2, allow_nan=False))
    return 0
