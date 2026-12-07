"""Content-addressed checkpoint manifests with provenance trust tracking."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataforge_workbench.security.paths import (
    contained_destination,
    destination_key,
    external_relative_path,
    open_artifact_file,
    reject_link_ancestors,
)
from dataforge_workbench.state.repository import canonical_json

from .models import StudioError, _workspace_dir, require_text, utc_now_iso

CHECKPOINT_MANIFEST_FILENAME = "checkpoint_manifest.json"
CHECKPOINT_MANIFEST_SCHEMA_VERSION = "1.0"
PROVENANCE_TRUST_LEVELS: tuple[str, ...] = ("local_verified", "remote_self_reported")
_STREAM_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class CheckpointFileEntry:
    """Integrity record for a single file inside a checkpoint directory."""

    rel_path: str
    sha256: str
    byte_size: int

    def __post_init__(self) -> None:
        rel = external_relative_path(require_text(self.rel_path, "rel_path", max_chars=512)).as_posix()
        sha = str(self.sha256 or "").lower()
        if not sha.startswith("sha256:") or len(sha) != 71:
            raise StudioError("DF618", f"Invalid checkpoint file sha256 digest for {rel!r}")
        if isinstance(self.byte_size, bool) or not isinstance(self.byte_size, int) or self.byte_size < 0:
            raise StudioError("DF618", f"Invalid checkpoint file byte_size for {rel!r}")
        object.__setattr__(self, "rel_path", rel)
        object.__setattr__(self, "sha256", sha)

    def to_dict(self) -> dict[str, Any]:
        return {"rel_path": self.rel_path, "sha256": self.sha256, "byte_size": self.byte_size}


@dataclass(frozen=True)
class CheckpointManifest:
    """Content-addressed checkpoint metadata binding weights to plan and dataset digests."""

    schema_version: str
    checkpoint_id: str
    step: int
    recipe_id: str
    plan_digest: str
    dataset_digest: str
    effective_settings_digest: str
    base_model: str
    model_revision: str
    adapter_format: str
    created_at: str
    files: tuple[CheckpointFileEntry, ...]
    provenance_trust: str = "local_verified"

    def __post_init__(self) -> None:
        if self.schema_version != CHECKPOINT_MANIFEST_SCHEMA_VERSION:
            raise StudioError("DF618", f"Unsupported checkpoint_manifest schema_version: {self.schema_version!r}")
        if isinstance(self.step, bool) or not isinstance(self.step, int) or self.step < 0:
            raise StudioError("DF618", "Checkpoint step must be a non-negative integer")
        if self.provenance_trust not in PROVENANCE_TRUST_LEVELS:
            raise StudioError("DF618", f"Invalid provenance_trust: {self.provenance_trust!r}")
        if not self.files:
            raise StudioError("DF618", "Checkpoint manifest must list at least one file")
        cid = str(self.checkpoint_id or "").lower()
        if not cid.startswith("sha256:") or len(cid) != 71:
            raise StudioError("DF618", "Invalid checkpoint_id digest")
        object.__setattr__(self, "checkpoint_id", cid)
        object.__setattr__(self, "files", tuple(self.files))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "checkpoint_id": self.checkpoint_id,
            "step": self.step,
            "recipe_id": self.recipe_id,
            "plan_digest": self.plan_digest,
            "dataset_digest": self.dataset_digest,
            "effective_settings_digest": self.effective_settings_digest,
            "base_model": self.base_model,
            "model_revision": self.model_revision,
            "adapter_format": self.adapter_format,
            "created_at": self.created_at,
            "provenance_trust": self.provenance_trust,
            "files": [entry.to_dict() for entry in self.files],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CheckpointManifest:
        if not isinstance(raw, Mapping):
            raise StudioError("DF618", "Checkpoint manifest root must be a JSON object")
        raw_files = raw.get("files")
        if not isinstance(raw_files, Sequence) or isinstance(raw_files, (str, bytes)) or not raw_files:
            raise StudioError("DF618", "Checkpoint manifest must contain a non-empty 'files' array")
        entries: list[CheckpointFileEntry] = []
        seen_keys: set[str] = set()
        for item in raw_files:
            if not isinstance(item, Mapping):
                raise StudioError("DF618", "Checkpoint manifest file entry must be an object")
            entry = CheckpointFileEntry(
                rel_path=str(item.get("rel_path") or ""),
                sha256=str(item.get("sha256") or ""),
                byte_size=item.get("byte_size"),  # type: ignore[arg-type]
            )
            key = destination_key(entry.rel_path)
            if key in seen_keys:
                raise StudioError("DF618", f"Duplicate checkpoint file path: {entry.rel_path!r}")
            seen_keys.add(key)
            entries.append(entry)
        entries.sort(key=lambda e: e.rel_path)
        return cls(
            schema_version=str(raw.get("schema_version") or ""),
            checkpoint_id=str(raw.get("checkpoint_id") or ""),
            step=raw.get("step"),  # type: ignore[arg-type]
            recipe_id=str(raw.get("recipe_id") or ""),
            plan_digest=str(raw.get("plan_digest") or ""),
            dataset_digest=str(raw.get("dataset_digest") or ""),
            effective_settings_digest=str(raw.get("effective_settings_digest") or ""),
            base_model=str(raw.get("base_model") or ""),
            model_revision=str(raw.get("model_revision") or ""),
            adapter_format=str(raw.get("adapter_format") or "peft_lora"),
            created_at=str(raw.get("created_at") or ""),
            provenance_trust=str(raw.get("provenance_trust") or "local_verified"),
            files=tuple(entries),
        )


def _compute_checkpoint_id(
    *,
    schema_version: str,
    step: int,
    recipe_id: str,
    plan_digest: str,
    dataset_digest: str,
    effective_settings_digest: str,
    base_model: str,
    model_revision: str,
    adapter_format: str,
    files: Sequence[CheckpointFileEntry],
) -> str:
    payload = canonical_json(
        {
            "schema_version": schema_version,
            "step": step,
            "recipe_id": recipe_id,
            "plan_digest": plan_digest,
            "dataset_digest": dataset_digest,
            "effective_settings_digest": effective_settings_digest,
            "base_model": base_model,
            "model_revision": model_revision,
            "adapter_format": adapter_format,
            "files": [entry.to_dict() for entry in sorted(files, key=lambda e: e.rel_path)],
        }
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _stream_sha256(path: Path) -> tuple[str, int]:
    hasher = hashlib.sha256()
    total = 0
    with open_artifact_file(path) as handle:
        while chunk := handle.read(_STREAM_CHUNK_BYTES):
            hasher.update(chunk)
            total += len(chunk)
    return f"sha256:{hasher.hexdigest()}", total


def _validated_checkpoint_dir(checkpoint_dir: str | Path) -> Path:
    try:
        root = _workspace_dir(checkpoint_dir)
        reject_link_ancestors(root)
    except (OSError, ValueError) as exc:
        raise StudioError("DF618", f"Unsafe checkpoint directory: {exc}") from exc
    if not root.is_dir():
        raise StudioError("DF618", f"Checkpoint directory does not exist: {root}")
    return root


def build_checkpoint_manifest(
    checkpoint_dir: str | Path,
    *,
    step: int,
    recipe_id: str,
    plan_digest: str = "",
    dataset_digest: str = "",
    effective_settings_digest: str = "",
    base_model: str = "",
    model_revision: str = "",
    adapter_format: str = "peft_lora",
    provenance_trust: str = "local_verified",
    created_at: str | None = None,
) -> CheckpointManifest:
    """Scan a checkpoint directory cleanly and construct its content-addressed manifest."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise StudioError("DF618", "Checkpoint step must be a non-negative integer")
    if provenance_trust not in PROVENANCE_TRUST_LEVELS:
        raise StudioError("DF618", f"Invalid provenance_trust: {provenance_trust!r}")
    root = _validated_checkpoint_dir(checkpoint_dir)

    candidates: list[tuple[str, Path]] = []
    seen_keys: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise StudioError("DF618", f"Symlinks are forbidden inside checkpoint directory: {path.name}")
        if path.is_dir():
            continue
        rel = external_relative_path(path.relative_to(root).as_posix()).as_posix()
        if rel == CHECKPOINT_MANIFEST_FILENAME:
            continue
        key = destination_key(rel)
        if key in seen_keys:
            raise StudioError("DF618", f"Duplicate checkpoint path key: {rel!r}")
        seen_keys.add(key)
        candidates.append((rel, path))

    if not candidates:
        raise StudioError("DF618", "Checkpoint directory contains no files")

    candidates.sort(key=lambda item: item[0])
    entries: list[CheckpointFileEntry] = []
    for rel, path in candidates:
        try:
            digest, size = _stream_sha256(path)
        except (OSError, ValueError) as exc:
            raise StudioError("DF618", f"Unreadable checkpoint file {rel!r}: {exc}") from exc
        entries.append(CheckpointFileEntry(rel_path=rel, sha256=digest, byte_size=size))

    cid = _compute_checkpoint_id(
        schema_version=CHECKPOINT_MANIFEST_SCHEMA_VERSION,
        step=step,
        recipe_id=str(recipe_id),
        plan_digest=str(plan_digest),
        dataset_digest=str(dataset_digest),
        effective_settings_digest=str(effective_settings_digest),
        base_model=str(base_model),
        model_revision=str(model_revision),
        adapter_format=str(adapter_format),
        files=entries,
    )
    return CheckpointManifest(
        schema_version=CHECKPOINT_MANIFEST_SCHEMA_VERSION,
        checkpoint_id=cid,
        step=step,
        recipe_id=str(recipe_id),
        plan_digest=str(plan_digest),
        dataset_digest=str(dataset_digest),
        effective_settings_digest=str(effective_settings_digest),
        base_model=str(base_model),
        model_revision=str(model_revision),
        adapter_format=str(adapter_format),
        created_at=created_at or utc_now_iso(),
        provenance_trust=provenance_trust,
        files=tuple(entries),
    )


def write_checkpoint_manifest(checkpoint_dir: str | Path, manifest: CheckpointManifest) -> Path:
    """Atomically write checkpoint_manifest.json inside ``checkpoint_dir``."""
    root = _validated_checkpoint_dir(checkpoint_dir)
    target = root / CHECKPOINT_MANIFEST_FILENAME
    payload = canonical_json(manifest.to_dict()) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".ckpt-manifest-", suffix=".tmp", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def load_checkpoint_manifest(checkpoint_dir: str | Path) -> CheckpointManifest:
    """Read and parse checkpoint_manifest.json safely using descriptor pinning."""
    root = _validated_checkpoint_dir(checkpoint_dir)
    manifest_path = root / CHECKPOINT_MANIFEST_FILENAME
    try:
        with open_artifact_file(manifest_path) as handle:
            raw = json.load(handle)
    except FileNotFoundError:
        raise StudioError("DF618", f"Missing required checkpoint manifest: {CHECKPOINT_MANIFEST_FILENAME}") from None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise StudioError("DF618", f"Unreadable or invalid checkpoint manifest: {exc}") from exc
    return CheckpointManifest.from_dict(raw)


def verify_checkpoint_manifest(
    checkpoint_dir: str | Path,
    *,
    expected_plan_digest: str | None = None,
    expected_dataset_digest: str | None = None,
    expected_effective_settings_digest: str | None = None,
    expected_base_model: str | None = None,
    expected_recipe_id: str | None = None,
    require_local_verification: bool = True,
) -> CheckpointManifest:
    """Fail-closed verification of checkpoint manifest, compatibility bindings, and file SHA-256 hashes."""
    root = _validated_checkpoint_dir(checkpoint_dir)
    manifest = load_checkpoint_manifest(root)

    expected_cid = _compute_checkpoint_id(
        schema_version=manifest.schema_version,
        step=manifest.step,
        recipe_id=manifest.recipe_id,
        plan_digest=manifest.plan_digest,
        dataset_digest=manifest.dataset_digest,
        effective_settings_digest=manifest.effective_settings_digest,
        base_model=manifest.base_model,
        model_revision=manifest.model_revision,
        adapter_format=manifest.adapter_format,
        files=manifest.files,
    )
    if manifest.checkpoint_id != expected_cid:
        raise StudioError("DF618", "Checkpoint manifest checkpoint_id does not match content digest")

    bindings = (
        ("plan_digest", expected_plan_digest, manifest.plan_digest),
        ("dataset_digest", expected_dataset_digest, manifest.dataset_digest),
        ("effective_settings_digest", expected_effective_settings_digest, manifest.effective_settings_digest),
        ("base_model", expected_base_model, manifest.base_model),
        ("recipe_id", expected_recipe_id, manifest.recipe_id),
    )
    for label, expected, actual in bindings:
        if expected is not None and str(expected).strip() and actual != expected:
            raise StudioError(
                "DF618",
                f"Checkpoint {label} mismatch (expected {expected!r}, got {actual!r})",
            )

    expected_rels: set[str] = set()
    for entry in manifest.files:
        try:
            target = contained_destination(root, entry.rel_path)
            actual_sha, actual_size = _stream_sha256(target)
        except FileNotFoundError:
            raise StudioError("DF618", f"Checkpoint missing listed file: {entry.rel_path}") from None
        except (OSError, ValueError) as exc:
            raise StudioError("DF618", f"Unsafe or unreadable checkpoint file {entry.rel_path!r}: {exc}") from exc
        if actual_sha != entry.sha256 or actual_size != entry.byte_size:
            raise StudioError("DF618", f"Checkpoint file integrity mismatch for {entry.rel_path!r}")
        expected_rels.add(entry.rel_path)

    for path in root.rglob("*"):
        if path.is_symlink():
            raise StudioError("DF618", f"Symlink detected inside verified checkpoint: {path.name}")
        if path.is_dir():
            continue
        rel = external_relative_path(path.relative_to(root).as_posix()).as_posix()
        if rel == CHECKPOINT_MANIFEST_FILENAME:
            continue
        if rel not in expected_rels:
            raise StudioError("DF618", f"Unexpected extra file in checkpoint directory: {rel!r}")

    trust = "local_verified" if require_local_verification else manifest.provenance_trust
    return CheckpointManifest(
        schema_version=manifest.schema_version,
        checkpoint_id=manifest.checkpoint_id,
        step=manifest.step,
        recipe_id=manifest.recipe_id,
        plan_digest=manifest.plan_digest,
        dataset_digest=manifest.dataset_digest,
        effective_settings_digest=manifest.effective_settings_digest,
        base_model=manifest.base_model,
        model_revision=manifest.model_revision,
        adapter_format=manifest.adapter_format,
        created_at=manifest.created_at,
        provenance_trust=trust,
        files=manifest.files,
    )
