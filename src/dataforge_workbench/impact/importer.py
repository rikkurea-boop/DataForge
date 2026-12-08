"""Read and register external model artifacts without loading model weights."""

from __future__ import annotations

import hashlib
import json
import re
import stat
import zipfile
import zlib
from collections.abc import Callable
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from dataforge_workbench.security.paths import (
    external_relative_path,
    open_artifact_file,
    regular_artifact_mode,
    reject_link_ancestors,
)
from dataforge_workbench.security.supply_chain import (
    MAX_ARCHIVE_METADATA_BYTES,
    UNSAFE_WEIGHT_EXTENSIONS,
    safe_zip_members,
    validate_hf_revision,
)
from dataforge_workbench.studio.models import StudioError, _workspace_dir

from .models import (
    ARTIFACT_KINDS,
    MODEL_FAMILIES,
    TRAINER_SOURCES,
    ImpactArtifact,
    ImpactError,
)
from .store import ImpactStore, _validate_scale

_CHUNK_SIZE = 1024 * 1024
_TRAINER_HINTS = {
    "unsloth": r"unsloth",
    "axolotl": r"axolotl",
    "llama_factory": r"llama[-_ ]?factory",
}


def _check_path_parts(parts: tuple[str, ...]) -> None:
    if any(part.casefold() == ".secrets" for part in parts):
        raise ValueError("Protected workspace paths are forbidden in artifacts")


def _directory_files(root: Path) -> dict[str, Callable[[], BinaryIO]]:
    files: dict[str, Callable[[], BinaryIO]] = {}
    directories = [root]
    while directories:
        directory = directories.pop()
        for entry in directory.iterdir():
            relative = entry.relative_to(root)
            _check_path_parts(relative.parts)
            mode = regular_artifact_mode(entry.lstat())
            if stat.S_ISDIR(mode):
                directories.append(entry)
            else:
                files[relative.as_posix()] = partial(open_artifact_file, entry)
    return files


def _archive_files(archive: zipfile.ZipFile) -> dict[str, Callable[[], BinaryIO]]:
    files: dict[str, Callable[[], BinaryIO]] = {}
    for member in safe_zip_members(archive):
        relative = external_relative_path(member.filename)
        _check_path_parts(relative.parts)
        if not member.is_dir():
            files[relative.as_posix()] = partial(archive.open, member)
    return files


def _hash_stream(source: BinaryIO, prefix: bytes = b"") -> bytes:
    digest = hashlib.sha256(prefix)
    while chunk := source.read(_CHUNK_SIZE):
        digest.update(chunk)
    return digest.digest()


def _model_config(names: list[str], filename: str, weights: list[PurePosixPath]) -> str | None:
    if filename in names:
        return filename
    configs = [
        name for name in names
        if PurePosixPath(name).name == filename
        and any(weight.is_relative_to(PurePosixPath(name).parent) for weight in weights)
    ]
    if len(configs) > 1:
        raise ValueError(f"Ambiguous model bundle with multiple {filename} files")
    return configs[0] if configs else None


def _unique_config_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key in model config")
    return result


def _find_trainer_hints(hints: set[str], text: str) -> None:
    hints.update(
        trainer for trainer, pattern in _TRAINER_HINTS.items() if re.search(pattern, text, re.IGNORECASE)
    )


def _inspect_bundle(
    files: dict[str, Callable[[], BinaryIO]], requested_kind: str | None,
) -> tuple[str, str, dict[str, Any], str]:
    names = sorted(files)
    weights = [PurePosixPath(name) for name in names if name.lower().endswith(".safetensors")]
    if not weights:
        if not any(name.lower().endswith(".gguf") for name in names) and any(
            PurePosixPath(name).suffix.lower() in UNSAFE_WEIGHT_EXTENSIONS for name in names
        ):
            raise ImpactError("DF701", "Pickle-only model weights are forbidden")
        raise ValueError("A model bundle must contain safetensors weights")

    adapter_config = _model_config(names, "adapter_config.json", weights)
    config_name = adapter_config or _model_config(names, "config.json", weights)
    if config_name is None:
        raise ValueError("Model bundle is missing adapter_config.json or config.json")
    kind = "peft_lora_adapter" if adapter_config else "hf_checkpoint"
    if kind == "hf_checkpoint" and requested_kind == "hf_merged_export":
        kind = requested_kind
    if requested_kind is not None and requested_kind != kind:
        raise ValueError(f"Requested artifact kind {requested_kind} does not match {kind}")

    digest = hashlib.sha256()
    config: dict[str, Any] = {}
    trainer_hints: set[str] = set()
    for name in names:
        _find_trainer_hints(trainer_hints, name)
        with files[name]() as source:
            prefix = b""
            if name == config_name:
                prefix = source.read(MAX_ARCHIVE_METADATA_BYTES + 1)
                if len(prefix) > MAX_ARCHIVE_METADATA_BYTES:
                    raise ValueError("Model config exceeds the metadata size limit")
                config = json.loads(prefix, object_pairs_hook=_unique_config_object)
                if not isinstance(config, dict):
                    raise ValueError("Model config must be a JSON object")
                _find_trainer_hints(trainer_hints, json.dumps(config, allow_nan=False))
            elif PurePosixPath(name).name.lower() == "readme.md":
                prefix = source.read(16 * 1024)
                _find_trainer_hints(trainer_hints, prefix.decode("utf-8", errors="replace"))
            file_digest = _hash_stream(source, prefix)
        # JSON quotes the path, then a fixed-width digest delimits each entry.
        digest.update(json.dumps(name, ensure_ascii=True).encode("ascii"))
        digest.update(file_digest)
    trainer = next((trainer for trainer in _TRAINER_HINTS if trainer in trainer_hints), "unknown")
    return kind, digest.hexdigest(), config, trainer


def _inspect(source: Path, requested_kind: str | None) -> tuple[str, str, dict[str, Any], str]:
    _check_path_parts(source.parts)
    reject_link_ancestors(source)
    mode = regular_artifact_mode(source.lstat())
    if stat.S_ISDIR(mode):
        return _inspect_bundle(_directory_files(source), requested_kind)
    with open_artifact_file(source) as stream:
        suffix = source.suffix.lower()
        if suffix == ".gguf":
            magic = stream.read(4)
            if magic != b"GGUF":
                raise ValueError("Invalid GGUF magic")
            if requested_kind not in (None, "gguf_export"):
                raise ValueError("GGUF file requires artifact kind gguf_export")
            return "gguf_export", _hash_stream(stream, magic).hex(), {}, "unknown"
        if suffix == ".zip":
            with zipfile.ZipFile(stream) as archive:
                return _inspect_bundle(_archive_files(archive), requested_kind)
        if suffix in UNSAFE_WEIGHT_EXTENSIONS:
            raise ImpactError("DF701", "Pickle-only model weights are forbidden")
    raise ValueError("Expected a safetensors model bundle, ZIP archive, or GGUF file")


def _config_text(config: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = config.get(key)
        if value is not None:
            if not isinstance(value, str):
                raise ValueError(f"Model config field {key} must be a string")
            if value.strip():
                return value.strip()
    return None


def _adapter_metadata(config: dict[str, Any]) -> dict[str, Any]:
    if _config_text(config, "peft_type") not in (None, "LORA"):
        raise ValueError("PEFT adapter must use LoRA")
    rank = config.get("r")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ValueError("LoRA r must be a positive integer")
    alpha = _validate_scale(config.get("lora_alpha"))
    targets = config.get("target_modules")
    if isinstance(targets, str):
        targets = [targets]
    if targets is None:
        targets = []
    if not isinstance(targets, list) or not all(isinstance(target, str) and target.strip() for target in targets):
        raise ValueError("LoRA target_modules must contain non-empty strings")
    return {
        "lora_r": rank,
        "lora_alpha": alpha,
        "target_modules": tuple(targets),
        "base_model_name_or_path": _config_text(config, "base_model_name_or_path"),
        "base_revision": _config_text(config, "base_model_revision", "base_revision", "revision"),
    }


def _commit_revision(revision: str | None, *, required: bool) -> str | None:
    try:
        return validate_hf_revision(revision, required=required)
    except StudioError:
        if required:
            raise
        return None


def _check_base(
    store: ImpactStore, adapter: ImpactArtifact, *, allow_unpinned_base: bool,
) -> None:
    revision = _commit_revision(adapter.base_revision, required=not allow_unpinned_base)
    if adapter.base_artifact_id is None:
        return
    base = store.get_artifact(adapter.base_artifact_id)
    if base is None or base.artifact_kind not in {"hf_checkpoint", "hf_merged_export"}:
        raise ImpactError("DF701", "Base artifact must be a registered Hugging Face checkpoint")
    if (
        base.model_family != adapter.model_family
        or not adapter.base_model_name_or_path
        or adapter.base_model_name_or_path not in {base.model_id, base.source_path}
    ):
        raise ImpactError("DF701", "LoRA adapter and base model identity mismatch")
    base_revision = _commit_revision(base.model_revision, required=not allow_unpinned_base)
    if revision and base_revision and revision != base_revision:
        raise ImpactError("DF701", "LoRA adapter and base model revision mismatch")


def import_external_artifact(
    store: ImpactStore,
    path: str | Path,
    *,
    artifact_kind: str | None = None,
    model_family: str = "text_llm",
    trainer_source: str = "unknown",
    base_artifact_id: str | None = None,
    allow_unpinned_base: bool = True,
) -> ImpactArtifact:
    """Identify a local checkpoint, validate its metadata, and register its digest."""
    if model_family not in MODEL_FAMILIES:
        raise ImpactError("DF701", f"Unsupported model family {model_family}")
    if artifact_kind is not None and artifact_kind not in ARTIFACT_KINDS:
        raise ImpactError("DF701", f"Unsupported artifact kind {artifact_kind}")
    if trainer_source not in TRAINER_SOURCES:
        raise ImpactError("DF701", f"Unsupported trainer source {trainer_source}")
    try:
        source = _workspace_dir(Path(path).expanduser())
        kind, digest, config, detected_trainer = _inspect(source, artifact_kind)
        adapter_metadata = {}
        if kind == "peft_lora_adapter":
            adapter_metadata = _adapter_metadata(config)
            if trainer_source == "unknown":
                trainer_source = detected_trainer
        elif base_artifact_id is not None:
            raise ValueError("base_artifact_id requires a PEFT LoRA adapter")
        artifact = ImpactArtifact(
            artifact_id=f"imp_art_{digest[:16]}",
            content_digest=digest,
            source_path=str(source),
            artifact_kind=kind,
            model_family=model_family,
            trainer_source=trainer_source,
            model_id=_config_text(config, "model_id", "repo_id", "_name_or_path", "name_or_path"),
            model_revision=_config_text(config, "_commit_hash", "model_revision", "commit_sha", "revision"),
            base_artifact_id=base_artifact_id,
            **adapter_metadata,
        )
        if kind == "peft_lora_adapter":
            _check_base(store, artifact, allow_unpinned_base=allow_unpinned_base)
    except ImpactError:
        raise
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, zlib.error) as exc:
        raise ImpactError("DF701", f"Cannot import model artifact: {exc}") from exc
    return store.register_artifact(artifact)
