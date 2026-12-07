"""Content-addressed local store for verified training checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from dataforge_workbench.security.paths import (
    contained_destination,
    open_artifact_file,
    reject_link_ancestors,
)
from dataforge_workbench.state.repository import canonical_json

from .checkpoint_manifest import (
    CHECKPOINT_MANIFEST_FILENAME,
    CheckpointManifest,
    verify_checkpoint_manifest,
    write_checkpoint_manifest,
)
from .models import StudioError, _workspace_dir

_INDEX_FILENAME = "index.json"
_STORE_DIRNAME = "store"
_STREAM_CHUNK_BYTES = 1024 * 1024


def _copy_verified_file(src: Path, dst: Path, *, expected_sha256: str, expected_size: int) -> None:
    """Stream-copy regular file without hardlinks/symlinks while verifying SHA-256."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    total = 0
    with open_artifact_file(src) as reader, dst.open("xb") as writer:
        while chunk := reader.read(_STREAM_CHUNK_BYTES):
            hasher.update(chunk)
            writer.write(chunk)
            total += len(chunk)
    actual_sha = f"sha256:{hasher.hexdigest()}"
    if actual_sha != expected_sha256 or total != expected_size:
        raise StudioError("DF618", f"Checkpoint file hash mismatch while storing {src.name!r}")


class CheckpointStore:
    """Immutable, content-addressed checkpoint store using verified file copies (never hardlinks)."""

    def __init__(self, root: str | Path) -> None:
        try:
            resolved = _workspace_dir(root)
            resolved.mkdir(parents=True, exist_ok=True)
            reject_link_ancestors(resolved)
        except (OSError, ValueError) as exc:
            raise StudioError("DF618", f"Invalid checkpoint store root: {exc}") from exc
        self._root = resolved
        self._store_dir = resolved / _STORE_DIRNAME
        self._store_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = resolved / _INDEX_FILENAME

    @property
    def root(self) -> Path:
        return self._root

    def _read_index(self) -> dict[str, dict[str, Any]]:
        if not self._index_path.exists():
            return {}
        try:
            with open_artifact_file(self._index_path) as handle:
                raw = json.load(handle)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise StudioError("DF618", f"Corrupt checkpoint store index: {exc}") from exc
        if not isinstance(raw, Mapping) or not isinstance(raw.get("checkpoints"), Mapping):
            raise StudioError("DF618", "Checkpoint store index must be a JSON object with 'checkpoints'")
        return {str(k): dict(v) for k, v in raw["checkpoints"].items() if isinstance(v, Mapping)}

    def _write_index(self, checkpoints: Mapping[str, Mapping[str, Any]]) -> None:
        payload = canonical_json({"checkpoints": dict(checkpoints)}) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".ckpt-idx-", suffix=".tmp", dir=self._root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self._index_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def put(self, source_dir: str | Path, manifest: CheckpointManifest) -> Path:
        """Verify and store checkpoint files under content-addressed storage via isolated copy."""
        try:
            src_root = _workspace_dir(source_dir)
            reject_link_ancestors(src_root)
        except (OSError, ValueError) as exc:
            raise StudioError("DF618", f"Unsafe checkpoint source directory: {exc}") from exc
        if not src_root.is_dir():
            raise StudioError("DF618", f"Checkpoint source directory does not exist: {src_root}")

        if (src_root / CHECKPOINT_MANIFEST_FILENAME).exists():
            verified = verify_checkpoint_manifest(
                src_root,
                expected_plan_digest=manifest.plan_digest or None,
                expected_dataset_digest=manifest.dataset_digest or None,
                expected_effective_settings_digest=manifest.effective_settings_digest or None,
                expected_base_model=manifest.base_model or None,
                expected_recipe_id=manifest.recipe_id or None,
                require_local_verification=True,
            )
            if verified.checkpoint_id != manifest.checkpoint_id:
                raise StudioError("DF618", "Checkpoint source manifest checkpoint_id does not match supplied manifest")
        else:
            verified = replace(manifest, provenance_trust="local_verified")

        digest_hex = verified.checkpoint_id.removeprefix("sha256:")
        target_dir = self._store_dir / digest_hex
        if target_dir.exists():
            verify_checkpoint_manifest(target_dir, require_local_verification=True)
        else:
            staging = Path(tempfile.mkdtemp(prefix=".ckpt-stage-", dir=self._store_dir))
            try:
                for entry in verified.files:
                    src_file = contained_destination(src_root, entry.rel_path)
                    dst_file = contained_destination(staging, entry.rel_path)
                    _copy_verified_file(
                        src_file,
                        dst_file,
                        expected_sha256=entry.sha256,
                        expected_size=entry.byte_size,
                    )
                local_manifest = replace(verified, provenance_trust="local_verified")
                write_checkpoint_manifest(staging, local_manifest)
                os.replace(staging, target_dir)
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                raise

        index = self._read_index()
        index[verified.checkpoint_id] = {
            "checkpoint_id": verified.checkpoint_id,
            "step": verified.step,
            "rel_path": f"{_STORE_DIRNAME}/{digest_hex}",
            "recipe_id": verified.recipe_id,
            "plan_digest": verified.plan_digest,
            "dataset_digest": verified.dataset_digest,
            "effective_settings_digest": verified.effective_settings_digest,
            "base_model": verified.base_model,
            "created_at": verified.created_at,
        }
        self._write_index(index)
        return target_dir

    def get(self, checkpoint_id: str, *, verify: bool = True) -> tuple[Path, CheckpointManifest]:
        """Retrieve a stored checkpoint directory and manifest, optionally verifying all hashes."""
        cid = str(checkpoint_id or "").lower()
        if not cid.startswith("sha256:") or len(cid) != 71:
            raise StudioError("DF618", f"Invalid checkpoint_id: {checkpoint_id!r}")
        target_dir = self._store_dir / cid.removeprefix("sha256:")
        if not target_dir.is_dir():
            raise StudioError("DF618", f"Checkpoint {cid} not found in store")
        if verify:
            manifest = verify_checkpoint_manifest(target_dir, require_local_verification=True)
        else:
            from .checkpoint_manifest import load_checkpoint_manifest

            manifest = load_checkpoint_manifest(target_dir)
        return target_dir, manifest

    def list_checkpoints(self) -> list[dict[str, Any]]:
        """Return indexed checkpoint summaries ordered newest/highest-step first."""
        entries = list(self._read_index().values())
        entries.sort(key=lambda item: (int(item.get("step") or 0), str(item.get("created_at") or "")), reverse=True)
        return entries

    def latest_compatible(
        self,
        *,
        plan_digest: str | None = None,
        dataset_digest: str | None = None,
        effective_settings_digest: str | None = None,
        base_model: str | None = None,
        recipe_id: str | None = None,
    ) -> tuple[Path, CheckpointManifest] | None:
        """Find and verify the highest-step stored checkpoint matching all provided compatibility criteria."""
        for entry in self.list_checkpoints():
            cid = str(entry.get("checkpoint_id") or "")
            checks = (
                (plan_digest, entry.get("plan_digest")),
                (dataset_digest, entry.get("dataset_digest")),
                (effective_settings_digest, entry.get("effective_settings_digest")),
                (base_model, entry.get("base_model")),
                (recipe_id, entry.get("recipe_id")),
            )
            if any(expected and actual != expected for expected, actual in checks):
                continue
            target_dir = self._store_dir / cid.removeprefix("sha256:")
            if not target_dir.is_dir():
                continue
            manifest = verify_checkpoint_manifest(
                target_dir,
                expected_plan_digest=plan_digest,
                expected_dataset_digest=dataset_digest,
                expected_effective_settings_digest=effective_settings_digest,
                expected_base_model=base_model,
                expected_recipe_id=recipe_id,
                require_local_verification=True,
            )
            return target_dir, manifest
        return None
