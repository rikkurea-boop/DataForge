import hashlib
import json
import unicodedata
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

from .base import ConnectionConfig


def normalized_connection_identity(connection: ConnectionConfig) -> Mapping[str, Any]:
    identity: dict[str, Any] = {
        "kind": connection.kind,
        "endpoint": connection.endpoint,
    }
    if connection.namespace is not None:
        identity["namespace"] = connection.namespace
    if connection.options:
        try:
            identity["options"] = json.loads(
                json.dumps(
                    connection.options,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("connection options must be JSON-safe") from exc
    return identity


def compute_connection_id(
    *, kind: str, endpoint_identity: str, namespace: str | None = None
) -> str:
    value: dict[str, Any] = {
        "kind": kind,
        "endpoint_identity": endpoint_identity,
        "namespace": namespace,
    }
    return "connection:" + _digest(value)


def compute_local_source_version(*, size_bytes: int, mtime_ns: int) -> str:
    return "local:v1:" + _digest(
        {"size_bytes": size_bytes, "mtime_ns": mtime_ns}
    )


def safe_local_locator(connection_id: str, logical_path: str) -> str:
    normalized = unicodedata.normalize("NFC", logical_path)
    if normalized == ".":
        return f"local://{connection_id}/."
    segments = normalized.split("/")
    if (
        normalized.startswith("/")
        or any(segment in {"", ".", ".."} for segment in segments)
    ):
        raise ValueError("local logical path must be a normalized relative path")
    encoded = "/".join(quote(segment, safe="-._~") for segment in segments)
    return f"local://{connection_id}/{encoded}"


def compute_source_id(
    *,
    connector_kind: str,
    connection_identity: Mapping[str, Any],
    provider_item_key: str,
    connection_id: str | None = None,
) -> str:
    resolved_connection_id = connection_id or "connection:" + _digest(connection_identity)
    return "source:" + _digest(
        {
            "connector_kind": connector_kind,
            "connection_id": resolved_connection_id,
            "provider_item_key": provider_item_key,
        }
    )


def compute_source_asset_id(
    *,
    source_id: str,
    source_version: str | None,
    content_hash: str,
) -> str:
    return "asset:" + _digest(
        {
            "source_id": source_id,
            "source_version": source_version,
            "content_hash": content_hash,
        }
    )


def compute_artifact_id(
    *,
    source_id: str,
    source_version: str | None,
    content_hash: str,
) -> str:
    return "source-artifact:" + _digest(
        {
            "source_id": source_id,
            "source_version": source_version,
            "content_hash": content_hash,
        }
    )


def compute_materialization_id(
    *, source_asset_id: str, artifact_id: str, generation: int
) -> str:
    return "source-materialization:" + _digest(
        {
            "source_asset_id": source_asset_id,
            "artifact_id": artifact_id,
            "generation": generation,
        }
    )


def _digest(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return f"sha256:{hashlib.sha256(encoded.encode('utf-8')).hexdigest()}"
