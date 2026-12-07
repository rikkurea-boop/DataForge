from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.datasets.common import canonical_bytes
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.state.source import SourceMaterializationRecord

WORK_SPEC_SCHEMA = "dataforge.m8-work-spec.json"
WORK_SPEC_VERSION = "1"
MAX_WORK_SPEC_BYTES = 1024 * 1024
_SECRET_KEY = re.compile(
    r"(?:secret|password|passwd|token|api[_-]?key|authorization|cookie|credential)",
    re.IGNORECASE,
)


def validate_no_secrets(value: Any) -> None:
    if isinstance(value, Mapping):
        normalized: set[str] = set()
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError("work-spec object keys must be strings")
            key_nfc = unicodedata.normalize("NFC", key)
            if key_nfc in normalized:
                raise ValueError("work-spec has duplicate normalized keys")
            normalized.add(key_nfc)
            if _SECRET_KEY.search(key_nfc):
                raise ValueError("work-spec contains a forbidden credential field")
            validate_no_secrets(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            validate_no_secrets(child)
    elif value is None or isinstance(value, (str, bool, int, float)):
        return
    else:
        raise ValueError("work-spec contains a non-JSON value")


def build_work_spec(
    *,
    work_identity_hash: str,
    profile_identity_hash: str,
    profile_projection: Mapping[str, Any],
    runtime_options: Mapping[str, Any],
    materialization: SourceMaterializationRecord,
) -> dict[str, Any]:
    spec = {
        "schema_id": WORK_SPEC_SCHEMA,
        "schema_version": WORK_SPEC_VERSION,
        "task_kind": "SOURCE_PROFILE",
        "work_identity_hash": work_identity_hash,
        "profile_identity_hash": profile_identity_hash,
        "profile_projection": dict(profile_projection),
        "runtime_options": dict(runtime_options),
        "source": {
            "source_asset_id": materialization.source_asset_id,
            "source_content_hash": materialization.content_hash,
        },
        "physical_binding": {
            "materialization_id": materialization.materialization_id,
            "source_artifact_id": materialization.artifact_id,
            "source_artifact_hash": materialization.content_hash,
        },
    }
    validate_no_secrets(spec)
    payload = canonical_bytes(spec) + b"\n"
    if len(payload) > MAX_WORK_SPEC_BYTES:
        raise ValueError("M8 work-spec exceeds its fixed byte limit")
    return spec


def decode_work_spec(payload: bytes) -> dict[str, Any]:
    if len(payload) > MAX_WORK_SPEC_BYTES:
        raise ValueError("M8 work-spec exceeds its fixed byte limit")
    if not payload.endswith(b"\n") or payload.endswith(b"\r\n"):
        raise ValueError("M8 work-spec is not canonical JSON")
    try:
        decoded = json.loads(payload[:-1].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("M8 work-spec is invalid") from exc
    if not isinstance(decoded, dict) or canonical_bytes(decoded) + b"\n" != payload:
        raise ValueError("M8 work-spec is not canonical JSON")
    required = {
        "schema_id",
        "schema_version",
        "task_kind",
        "work_identity_hash",
        "profile_identity_hash",
        "profile_projection",
        "runtime_options",
        "source",
        "physical_binding",
    }
    if set(decoded) != required:
        raise ValueError("M8 work-spec has unsupported fields")
    if (
        decoded["schema_id"] != WORK_SPEC_SCHEMA
        or decoded["schema_version"] != WORK_SPEC_VERSION
    ):
        raise ValueError("M8 work-spec version is unsupported")
    if decoded["task_kind"] != "SOURCE_PROFILE":
        raise ValueError("M8 work-spec task kind is invalid")
    validate_no_secrets(decoded)
    return decoded


def publish_work_spec(
    store: ArtifactStore, spec: Mapping[str, Any]
) -> tuple[Artifact, ArtifactRef]:
    payload = canonical_bytes(dict(spec)) + b"\n"
    if len(payload) > MAX_WORK_SPEC_BYTES:
        raise ValueError("M8 work-spec exceeds its fixed byte limit")
    content_hash = f"sha256:{hashlib.sha256(payload).hexdigest()}"
    artifact_id = f"m8-work-spec:{content_hash}"
    temp = store.put_temp()
    try:
        temp.write(payload)
        temp.close()
        ref = store.publish_atomic(temp, artifact_id=artifact_id)
    except Exception:
        try:
            temp.close()
        except (OSError, ValueError):
            pass
        raise
    artifact = Artifact(
        artifact_id=ref.artifact_id,
        content_hash=ref.content_hash,
        size_bytes=store.stat(ref).size_bytes,
        media_type="application/json",
        schema_id=WORK_SPEC_SCHEMA,
        schema_version=WORK_SPEC_VERSION,
        producer_stage_signature="dataforge.m8.work-spec@1",
        metadata={"work_identity_hash": spec["work_identity_hash"]},
        provenance={"schema": "dataforge.m8-work-spec.provenance.v1"},
    )
    return artifact, ref


def read_work_spec(
    store: ArtifactStore,
    artifact: Artifact,
    *,
    expected_artifact_id: str,
    expected_content_hash: str | None = None,
) -> dict[str, Any]:
    if (
        artifact.artifact_id != expected_artifact_id
        or artifact.schema_id != WORK_SPEC_SCHEMA
        or artifact.schema_version != WORK_SPEC_VERSION
        or artifact.size_bytes < 1
        or artifact.size_bytes > MAX_WORK_SPEC_BYTES
    ):
        raise ValueError("M8 work-spec Artifact metadata is invalid")
    ref = ArtifactRef(artifact.artifact_id, artifact.content_hash)
    if (
        expected_content_hash is not None
        and artifact.content_hash != expected_content_hash
    ):
        raise ValueError("M8 work-spec hash binding is invalid")
    if artifact.artifact_id != f"m8-work-spec:{artifact.content_hash}":
        raise ValueError("M8 work-spec Artifact identity is invalid")
    if (
        not store.exists(ref)
        or store.hash(ref) != artifact.content_hash
        or store.stat(ref).size_bytes != artifact.size_bytes
    ):
        raise ValueError("M8 work-spec bytes failed integrity validation")
    payload = bytearray()
    with store.open(ref) as stream:
        while True:
            chunk = stream.read(64 * 1024)
            if not chunk:
                break
            payload.extend(chunk)
            if len(payload) > MAX_WORK_SPEC_BYTES:
                raise ValueError("M8 work-spec exceeds its fixed byte limit")
    if f"sha256:{hashlib.sha256(payload).hexdigest()}" != artifact.content_hash:
        raise ValueError("M8 work-spec byte hash is invalid")
    return decode_work_spec(bytes(payload))
