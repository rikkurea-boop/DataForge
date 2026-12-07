from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Iterable, Iterator, Mapping
from contextlib import suppress
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.pipeline.signatures import compute_stage_signature


def _nfc(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, list):
        return [_nfc(item) for item in value]
    if isinstance(value, tuple):
        return [_nfc(item) for item in value]
    if isinstance(value, dict):
        return {unicodedata.normalize("NFC", str(key)): _nfc(item) for key, item in value.items()}
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(
        _nfc(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_bytes(value: Any) -> bytes:
    return canonical_json(value).encode("utf-8")


def digest_id(prefix: str, value: Any) -> str:
    return f"{prefix}:sha256:{hashlib.sha256(canonical_bytes(value)).hexdigest()}"


def sha256_bytes(value: bytes) -> str:
    return f"sha256:{hashlib.sha256(value).hexdigest()}"


def stage_signature(
    stage_class: str,
    stage_version: str,
    config: Mapping[str, Any],
    dependencies: Iterable[str],
) -> str:
    return compute_stage_signature(
        stage_class=stage_class,
        stage_version=stage_version,
        non_secret_config=dict(config),
        schema_version="1",
        input_dependency_hashes=list(dependencies),
    )


def validate_artifact(store: ArtifactStore, artifact: Artifact, ref: ArtifactRef, code: str) -> None:
    if artifact.artifact_id != ref.artifact_id or artifact.content_hash != ref.content_hash:
        raise ValueError(code)
    try:
        if not store.exists(ref):
            raise ValueError(code)
        if store.hash(ref) != ref.content_hash or store.stat(ref).size_bytes != artifact.size_bytes:
            raise ValueError(code)
    except (OSError, ValueError) as exc:
        raise ValueError(code) from exc


def one(inputs: Iterable[Any], code: str) -> Any:
    iterator = iter(inputs)
    try:
        value = next(iterator)
    except StopIteration as exc:
        raise ValueError(code) from exc
    try:
        next(iterator)
    except StopIteration:
        return value
    raise ValueError(code)


def close_temp(temp: Any) -> None:
    with suppress(OSError, ValueError):
        temp.discard()


def write_json_line(target: Any, value: Any) -> None:
    target.write(canonical_bytes(value) + b"\n")


def iter_jsonl(stream: Any) -> Iterator[dict[str, Any]]:
    for raw in stream:
        if not raw.endswith(b"\n") or raw.endswith(b"\r\n") or raw == b"\n":
            raise ValueError("non-canonical jsonl")
        try:
            value = json.loads(raw[:-1].decode("utf-8"))
            if not isinstance(value, dict) or canonical_bytes(value) + b"\n" != raw:
                raise ValueError("non-canonical jsonl")
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError("invalid jsonl") from exc
        yield value


def publish_bytes(
    store: ArtifactStore,
    payload: bytes,
    *,
    artifact_id: str,
    media_type: str,
    schema_id: str,
    schema_version: str,
    producer_stage_signature: str,
    metadata: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> tuple[Artifact, ArtifactRef]:
    temp = store.put_temp()
    try:
        temp.write(payload)
        temp.close()
        ref = store.publish_atomic(temp, artifact_id=artifact_id)
    except Exception:
        close_temp(temp)
        raise
    artifact = Artifact(
        artifact_id=ref.artifact_id,
        content_hash=ref.content_hash,
        size_bytes=store.stat(ref).size_bytes,
        media_type=media_type,
        schema_id=schema_id,
        schema_version=schema_version,
        producer_stage_signature=producer_stage_signature,
        metadata=dict(metadata),
        provenance=dict(provenance),
    )
    return artifact, ref
