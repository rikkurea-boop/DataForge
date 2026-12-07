from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Iterator, Mapping
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import ArtifactRef

REQUEST_SCHEMA = "dataforge.teacher-request.ndjson"
RESPONSE_SCHEMA = "dataforge.teacher-response.ndjson"
RESULT_SCHEMA = "dataforge.teacher-result.ndjson"
MEDIA_TYPE = "application/x-ndjson"


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _identity_text(value: str) -> str:
    return unicodedata.normalize("NFC", value)


def json_value(value: Any) -> Any:
    encoded = canonical_json(value)
    return json.loads(encoded)


def request_signature(config, payload: Mapping[str, Any] | None = None) -> str:
    normalized_payload = json_value(payload or {})
    payload = {
        "schema": "dataforge.teacher-request-signature.v1",
        "payload": normalized_payload,
        "provider_id": _identity_text(config.provider_id),
        "model_id": _identity_text(config.model_id),
        "prompt_id": _identity_text(config.prompt_id),
        "prompt_version": _identity_text(config.prompt_version),
        "request_config": json_value(config.request_config),
    }
    return "teacher-request-signature:sha256:" + hashlib.sha256(
        canonical_json(payload).encode("utf-8")
    ).hexdigest()


def request_id(source_record_id: str, signature: str) -> str:
    payload = {
        "schema": "dataforge.teacher-request-entry.v1",
        "source_record_id": _identity_text(source_record_id),
        "request_signature": signature,
    }
    return "teacher-request:sha256:" + hashlib.sha256(
        canonical_json(payload).encode("utf-8")
    ).hexdigest()


def batch_identity(
    *,
    input_record_artifact_hash: str,
    config,
    ordered_request_ids: Iterator[str],
) -> str:
    hasher = hashlib.sha256()
    header = {
        "schema": "dataforge.teacher-batch.v1",
        "input_record_artifact_hash": input_record_artifact_hash,
        "provider_id": _identity_text(config.provider_id),
        "model_id": _identity_text(config.model_id),
        "prompt_id": _identity_text(config.prompt_id),
        "prompt_version": _identity_text(config.prompt_version),
        "request_config": json_value(config.request_config),
    }
    hasher.update((canonical_json(header) + "\n").encode("utf-8"))
    for value in ordered_request_ids:
        hasher.update(
            (canonical_json({"request_id": value}) + "\n").encode("utf-8")
        )
    return "teacher-batch:sha256:" + hasher.hexdigest()


def _line(value: Mapping[str, Any]) -> bytes:
    return (canonical_json(dict(value)) + "\n").encode("utf-8")


def iter_json_lines(store: ArtifactStore, ref: ArtifactRef) -> Iterator[dict[str, Any]]:
    with store.open(ref) as stream:
        for raw in stream:
            if not raw.endswith(b"\n") or raw.endswith(b"\r\n") or raw == b"\n":
                raise ValueError("non-canonical NDJSON line")
            try:
                value = json.loads(raw[:-1].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("invalid NDJSON line") from exc
            if not isinstance(value, dict) or _line(value) != raw:
                raise ValueError("non-canonical NDJSON object")
            yield value


def request_manifest(store: ArtifactStore, ref: ArtifactRef) -> dict[str, Any]:
    iterator = iter_json_lines(store, ref)
    try:
        line = next(iterator)
    except StopIteration as exc:
        raise ValueError("request manifest is missing") from exc
    if line.get("kind") != "manifest" or not isinstance(line.get("manifest"), dict):
        raise ValueError("request manifest is invalid")
    return line["manifest"]


def iter_request_sections(
    store: ArtifactStore, ref: ArtifactRef
) -> Iterator[tuple[str, dict[str, Any]]]:
    iterator = iter_json_lines(store, ref)
    try:
        manifest_line = next(iterator)
    except StopIteration as exc:
        raise ValueError("request manifest is missing") from exc
    if manifest_line.get("kind") != "manifest":
        raise ValueError("request manifest is invalid")
    yield "manifest", manifest_line["manifest"]
    for line in iterator:
        kind = line.get("kind")
        if kind == "expected" and isinstance(line.get("request_id"), str):
            yield "expected", line
        elif kind == "request" and isinstance(line.get("request"), dict):
            yield "request", line
        else:
            raise ValueError("request section is invalid")


def iter_response_rows(
    store: ArtifactStore, ref: ArtifactRef
) -> tuple[dict[str, Any], Iterator[dict[str, Any]]]:
    iterator = iter_json_lines(store, ref)
    try:
        first = next(iterator)
    except StopIteration as exc:
        raise ValueError("response manifest is missing") from exc
    if first.get("kind") != "response_manifest" or not isinstance(first.get("manifest"), dict):
        raise ValueError("response manifest is invalid")

    def rows() -> Iterator[dict[str, Any]]:
        for line in iterator:
            if line.get("kind") != "response" or not isinstance(line.get("response"), dict):
                raise ValueError("response row is invalid")
            yield line["response"]

    return first["manifest"], rows()


def result_line(result: Mapping[str, Any]) -> bytes:
    return _line(dict(result))
