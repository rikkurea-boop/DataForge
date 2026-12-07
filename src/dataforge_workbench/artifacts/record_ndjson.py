from __future__ import annotations

import json
from collections.abc import Iterator
from typing import BinaryIO

from dataforge_workbench.domain.record import Record

_FIELDS = frozenset(
    {"id", "asset_id", "content", "media_refs", "metadata", "extensions", "lineage"}
)


def _canonical_object(record: Record) -> dict[str, object]:
    return {
        "id": record.id,
        "asset_id": record.asset_id,
        "content": record.content,
        "media_refs": list(record.media_refs),
        "metadata": dict(record.metadata),
        "extensions": dict(record.extensions),
        "lineage": dict(record.lineage),
    }


def encode_record(record: Record) -> bytes:
    return (
        json.dumps(
            _canonical_object(record),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def _record_from_object(value: object) -> Record:
    if not isinstance(value, dict) or set(value) != _FIELDS:
        raise ValueError("Record NDJSON object has an invalid field set")
    if not isinstance(value["id"], str) or not isinstance(value["asset_id"], str):
        raise TypeError("Record identity fields must be strings")
    if not isinstance(value["content"], str):
        raise TypeError("Record content must be a string")
    media_refs = value["media_refs"]
    if not isinstance(media_refs, list) or not all(isinstance(item, str) for item in media_refs):
        raise ValueError("Record media_refs must be an array of strings")
    for field in ("metadata", "extensions", "lineage"):
        if not isinstance(value[field], dict):
            raise TypeError(f"Record {field} must be an object")
    record = Record(
        id=value["id"],
        asset_id=value["asset_id"],
        content=value["content"],
        media_refs=tuple(media_refs),
        metadata=value["metadata"],
        extensions=value["extensions"],
        lineage=value["lineage"],
    )
    return record


class RecordNDJSONWriter:
    """Streaming canonical Record writer for an Artifact temp writer or binary stream."""

    def __init__(self, target: BinaryIO):
        self._target = target
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    def write(self, record: Record) -> None:
        self._target.write(encode_record(record))
        self._count += 1


def iter_record_ndjson(stream: BinaryIO) -> Iterator[Record]:
    while True:
        line = stream.readline()
        if line == b"":
            return
        if not line.endswith(b"\n") or line == b"\n" or line.endswith(b"\r\n"):
            raise ValueError("Record NDJSON line is not canonical")
        payload = line[:-1]
        try:
            text = payload.decode("utf-8", errors="strict")
            value = json.loads(text)
            record = _record_from_object(value)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError("Record NDJSON line is invalid") from exc
        if encode_record(record) != line:
            raise ValueError("Record NDJSON line is not canonical")
        yield record
