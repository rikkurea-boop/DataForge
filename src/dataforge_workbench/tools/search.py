from __future__ import annotations

import hashlib
import io
import json
import re
import unicodedata
from bisect import insort
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from threading import Lock
from typing import Any

from dataforge_workbench.artifacts.local import ArtifactCollisionError, LocalArtifactStore, artifact_dependency_fingerprint
from dataforge_workbench.artifacts.record_ndjson import encode_record, iter_record_ndjson
from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.datasets.common import canonical_bytes, digest_id
from dataforge_workbench.domain.artifact import ArtifactRef

from .api import ToolError, make_cursor, page_limit, read_cursor

LEXICAL_INDEX_SCHEMA = "dataforge.lexical-index.ndjson"
LEXICAL_INDEX_VERSION = "1"
LEXICAL_MANIFEST_SCHEMA = "dataforge.lexical-index-manifest.json"
LEXICAL_MANIFEST_VERSION = "1"
ANALYZER_ID = f"lexical-v1-nfkc-casefold-cjk-bigram-all-terms-u{unicodedata.unidata_version}"
RANKING_ID = "exact-token-prefix-substring-overlap-slot-ordinal-record-id-v2"
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_RECORD_LINE_BYTES = 1024 * 1024
# Derived parser bound: leaves room for term-array expansion from a valid Record line.
MAX_INDEX_LINE_BYTES = 8 * MAX_RECORD_LINE_BYTES
MAX_CANONICAL_INPUT_BYTES = 1024 * 1024 * 1024
MAX_INDEX_BYTES = 1024 * 1024 * 1024
MAX_RECORD_ARTIFACTS = 64
MAX_RECORDS = 100_000
MAX_QUERY_CHARS = 512
MAX_SOURCE_FILTERS = 64
MAX_SNIPPET_CHARS = 240
_VERIFIED_CORPORA: OrderedDict[tuple, tuple] = OrderedDict()
_VERIFICATION_LOCK = Lock()
_MAX_VERIFIED_CORPORA = 128


class SearchFailure(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _sha256(value: bytes) -> str:
    return f"sha256:{hashlib.sha256(value).hexdigest()}"


def _canonical_line(value: Mapping[str, Any]) -> bytes:
    return canonical_bytes(dict(value)) + b"\n"


def _cjk_family(char: str) -> bool:
    point = ord(char)
    return (
        0x3040 <= point <= 0x30FF
        or 0x3400 <= point <= 0x9FFF
        or 0xAC00 <= point <= 0xD7AF
        or 0xF900 <= point <= 0xFAFF
        or 0x1100 <= point <= 0x11FF
        or 0x20000 <= point <= 0x2FA1F
    )


def tokenize(text: str) -> tuple[str, ...]:
    """Versioned deterministic lexical projection; canonical Records stay untouched."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    terms: set[str] = set()
    word: list[str] = []
    cjk: list[str] = []

    def flush_word() -> None:
        if word:
            terms.add("".join(word))
            word.clear()

    def flush_cjk() -> None:
        if not cjk:
            return
        if len(cjk) == 1:
            terms.add(cjk[0])
        else:
            terms.update(cjk[index] + cjk[index + 1] for index in range(len(cjk) - 1))
        cjk.clear()

    for char in normalized:
        if _cjk_family(char):
            flush_word()
            cjk.append(char)
        elif unicodedata.category(char)[0] in {"L", "N"}:
            flush_cjk()
            word.append(char)
        else:
            flush_word()
            flush_cjk()
    flush_word()
    flush_cjk()
    return tuple(sorted(terms))


def _validate_record_count(count: int) -> None:
    if type(count) is not int or count < 0 or count > MAX_RECORDS:
        raise SearchFailure("DF602")


def _validate_corpus_limits(
    store: ArtifactStore, refs: Sequence[tuple[str, ArtifactRef]]
) -> int:
    if len(refs) > MAX_RECORD_ARTIFACTS:
        raise SearchFailure("DF602")
    total_bytes = 0
    try:
        for _slot, ref in refs:
            size = store.stat(ref).size_bytes
            if type(size) is not int or size < 0:
                raise SearchFailure("DF606")
            total_bytes += size
            if total_bytes > MAX_CANONICAL_INPUT_BYTES:
                raise SearchFailure("DF602")
    except SearchFailure:
        raise
    except (OSError, ValueError):
        raise SearchFailure("DF606") from None
    return total_bytes


def _manifest_payload(store: ArtifactStore, ref: ArtifactRef) -> dict[str, Any]:
    if not store.exists(ref):
        raise SearchFailure("DF606")
    try:
        size = store.stat(ref).size_bytes
        if size > MAX_MANIFEST_BYTES:
            raise SearchFailure("DF606")
        if store.hash(ref) != ref.content_hash:
            raise SearchFailure("DF606")
        with store.open(ref) as stream:
            raw = stream.read(MAX_MANIFEST_BYTES + 1)
        if len(raw) > MAX_MANIFEST_BYTES or len(raw) != size:
            raise SearchFailure("DF606")
        value = json.loads(raw.decode("utf-8", errors="strict"))
    except SearchFailure:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        raise SearchFailure("DF606") from None
    canonical = canonical_bytes(value)
    if not isinstance(value, dict) or raw not in (canonical, canonical + b"\n"):
        raise SearchFailure("DF606")
    return value


def _ref(value: Any) -> ArtifactRef:
    if (
        not isinstance(value, dict)
        or set(value) != {"artifact_id", "content_hash"}
        or not isinstance(value.get("artifact_id"), str)
        or re.fullmatch(
            r"[A-Za-z][A-Za-z0-9_-]*(?::[A-Za-z0-9._+-]+)+",
            value["artifact_id"],
        ) is None
        or not isinstance(value.get("content_hash"), str)
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", value["content_hash"])
    ):
        raise ToolError("DF600", field="manifest_ref")
    return ArtifactRef(value["artifact_id"], value["content_hash"])


def _verified_corpus(
    store: ArtifactStore, manifest_ref: ArtifactRef
) -> tuple[str, tuple[tuple[str, ArtifactRef], ...]]:
    value = _manifest_payload(store, manifest_ref)
    schema_id = value.get("schema_id")
    if schema_id == "dataforge.dataset-manifest.json" and value.get("schema_version") == "1":
        from dataforge_workbench.datasets.verify import verify_dataset_manifest

        verify_manifest = verify_dataset_manifest
        try:
            record_values = (("source", value["inputs"]["record_artifact"]),)
        except (KeyError, TypeError):
            raise SearchFailure("DF606") from None
    elif schema_id == "dataforge.m11-dataset-manifest.json" and value.get("schema_version") == "1":
        from dataforge_workbench.datasets.m11 import verify_m11_dataset_manifest

        verify_manifest = verify_m11_dataset_manifest
        try:
            inputs = value["inputs"]
            record_values = tuple(
                (slot, inputs[key])
                for slot, key in (
                    ("source", "source_record_artifact"),
                    ("target", "target_record_artifact"),
                )
                if inputs.get(key) is not None
            )
        except (KeyError, TypeError, AttributeError):
            raise SearchFailure("DF606") from None
    else:
        raise SearchFailure("DF608")

    refs: list[tuple[str, ArtifactRef]] = []
    try:
        for slot, item in record_values:
            refs.append((slot, _ref(item)))
    except (ToolError, TypeError, ValueError):
        raise SearchFailure("DF606") from None
    if not refs:
        raise SearchFailure("DF606")
    _validate_corpus_limits(store, refs)
    fingerprint = None
    cache_key = None
    if isinstance(store, LocalArtifactStore):
        cache_key = (str(store.objects_dir.resolve()), manifest_ref.artifact_id, manifest_ref.content_hash)
        try:
            fingerprint = artifact_dependency_fingerprint(store, manifest_ref, value)
        except OSError:
            pass
        with _VERIFICATION_LOCK:
            if fingerprint is not None and _VERIFIED_CORPORA.get(cache_key) == fingerprint:
                _VERIFIED_CORPORA.move_to_end(cache_key)
                return value["dataset_id"], tuple(refs)
            _VERIFIED_CORPORA.pop(cache_key, None)
    try:
        verification = verify_manifest(store, value)
    except (KeyError, OSError, TypeError, ValueError):
        raise SearchFailure("DF606") from None
    if not verification.ok:
        raise SearchFailure("DF606")
    dataset_id = value.get("dataset_id")
    if not isinstance(dataset_id, str) or not dataset_id:
        raise SearchFailure("DF606")
    if fingerprint is not None:
        try:
            unchanged = artifact_dependency_fingerprint(store, manifest_ref, value) == fingerprint
        except OSError:
            unchanged = False
        if unchanged:
            with _VERIFICATION_LOCK:
                _VERIFIED_CORPORA[cache_key] = fingerprint
                _VERIFIED_CORPORA.move_to_end(cache_key)
                while len(_VERIFIED_CORPORA) > _MAX_VERIFIED_CORPORA:
                    _VERIFIED_CORPORA.popitem(last=False)
    return dataset_id, tuple(refs)


def _index_identity(dataset_id: str, refs: Sequence[tuple[str, ArtifactRef]]) -> str:
    semantic_refs = [
        {"slot": slot, "content_hash": ref.content_hash} for slot, ref in refs
    ]
    return digest_id(
        "lexical-index",
        {
            "schema": "dataforge.lexical-index-identity.v1",
            "dataset_id": dataset_id,
            "record_artifacts": semantic_refs,
            "analyzer_id": ANALYZER_ID,
            "snippet_char_limit": MAX_SNIPPET_CHARS,
            "ranking_id": RANKING_ID,
            "index_schema": f"{LEXICAL_INDEX_SCHEMA}@{LEXICAL_INDEX_VERSION}",
            "manifest_schema": f"{LEXICAL_MANIFEST_SCHEMA}@{LEXICAL_MANIFEST_VERSION}",
        },
    )


def _manifest_id(identity: str) -> str:
    return f"m12-lexical-index-manifest:{identity}"


def _recovery_manifest_id(
    identity: str, previous_artifact_id: str, previous_content_hash: str
) -> str:
    generation = digest_id(
        "lexical-index-rebuild",
        {
            "schema": "dataforge.lexical-index-rebuild.v1",
            "index_identity": identity,
            "previous_artifact_id": previous_artifact_id,
            "previous_artifact_content_hash": previous_content_hash,
        },
    )
    return f"m12-lexical-index-manifest-rebuild:{generation}"


def _recovery_data_id(identity: str, manifest_id: str) -> str:
    generation = digest_id(
        "lexical-index-rebuild-data",
        {"schema": "dataforge.lexical-index-rebuild-data.v1", "index_identity": identity, "manifest_id": manifest_id},
    )
    return f"m12-lexical-index-rebuild:{generation}"


def _data_id(identity: str) -> str:
    return f"m12-lexical-index:{identity}"


def _verify_manifest_checksum(value: Any, identity: str) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    expected_keys = {
        "schema_id", "schema_version", "index_identity", "dataset_id",
        "analyzer_id", "ranking_id", "index_artifact_id", "index_content_hash",
        "index_size_bytes", "record_count", "manifest_sha256",
    }
    if set(value) != expected_keys:
        return None
    checksum = value.get("manifest_sha256")
    payload = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if (
        value.get("schema_id") != LEXICAL_MANIFEST_SCHEMA
        or value.get("schema_version") != LEXICAL_MANIFEST_VERSION
        or value.get("index_identity") != identity
        or value.get("analyzer_id") != ANALYZER_ID
        or value.get("ranking_id") != RANKING_ID
        or not isinstance(value.get("dataset_id"), str)
        or not isinstance(value.get("index_artifact_id"), str)
        or not isinstance(value.get("index_content_hash"), str)
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", value["index_content_hash"])
        or type(value.get("index_size_bytes")) is not int
        or value["index_size_bytes"] < 1
        or type(value.get("record_count")) is not int
        or value["record_count"] < 0
        or checksum != _sha256(canonical_bytes(payload))
    ):
        return None
    return value


def _read_index_manifest(
    store: ArtifactStore, identity: str, *, manifest_id: str | None = None
) -> dict[str, Any] | None:
    ref = ArtifactRef(manifest_id or _manifest_id(identity), "sha256:" + "0" * 64)
    if not store.exists(ref):
        return None
    try:
        size = store.stat(ref).size_bytes
        if size > 64 * 1024:
            return None
        with store.open(ref) as stream:
            raw = stream.read(64 * 1024 + 1)
        if len(raw) != size or len(raw) > 64 * 1024:
            return None
        value = json.loads(raw.decode("utf-8", errors="strict"))
        if not isinstance(value, dict) or canonical_bytes(value) != raw:
            return None
        return _verify_manifest_checksum(value, identity)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None


def _read_line(stream: Any, max_bytes: int) -> bytes:
    line = stream.readline(max_bytes + 1)
    if line and (len(line) > max_bytes or not line.endswith(b"\n") or line.endswith(b"\r\n")):
        raise SearchFailure("DF605")
    return line


def _parse_json_line(line: bytes) -> dict[str, Any]:
    try:
        value = json.loads(line[:-1].decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise SearchFailure("DF605") from None
    if not isinstance(value, dict) or _canonical_line(value) != line:
        raise SearchFailure("DF605")
    return value


def _iter_documents(stream: Any, *, identity: str, dataset_id: str, expected_hash: str | None = None) -> Iterator[dict[str, Any]]:
    digest = hashlib.sha256()
    header_raw = _read_line(stream, MAX_INDEX_LINE_BYTES)
    header = _parse_json_line(header_raw)
    if set(header) != {
        "row_type", "schema_id", "schema_version", "index_identity",
        "dataset_id", "analyzer_id", "ranking_id",
    } or header != {
        "row_type": "header",
        "schema_id": LEXICAL_INDEX_SCHEMA,
        "schema_version": LEXICAL_INDEX_VERSION,
        "index_identity": identity,
        "dataset_id": dataset_id,
        "analyzer_id": ANALYZER_ID,
        "ranking_id": RANKING_ID,
    }:
        raise SearchFailure("DF605")
    digest.update(header_raw)
    count = 0
    while True:
        raw = _read_line(stream, MAX_INDEX_LINE_BYTES)
        if not raw:
            raise SearchFailure("DF605")
        row = _parse_json_line(raw)
        if row.get("row_type") == "trailer":
            if (
                set(row) != {"row_type", "record_count", "body_sha256"}
                or type(row.get("record_count")) is not int
                or row["record_count"] != count
                or row.get("body_sha256") != f"sha256:{digest.hexdigest()}"
                or stream.read(1)
            ):
                raise SearchFailure("DF605")
            digest.update(raw)
            if expected_hash is not None and f"sha256:{digest.hexdigest()}" != expected_hash:
                raise SearchFailure("DF605")
            return
        if set(row) != {
            "row_type", "source_slot", "ordinal", "source_asset_id", "record_id",
            "record_content_sha256", "terms", "snippet",
        }:
            raise SearchFailure("DF605")
        if (
            row.get("row_type") != "document"
            or row.get("source_slot") not in {"source", "target"}
            or type(row.get("ordinal")) is not int
            or row["ordinal"] < 0
            or not isinstance(row.get("source_asset_id"), str)
            or not isinstance(row.get("record_id"), str)
            or not isinstance(row.get("record_content_sha256"), str)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", row["record_content_sha256"])
            or not isinstance(row.get("terms"), list)
            or not all(isinstance(term, str) and term for term in row["terms"])
            or row["terms"] != sorted(set(row["terms"]))
            or not isinstance(row.get("snippet"), str)
            or len(row["snippet"]) > MAX_SNIPPET_CHARS
            or count >= MAX_RECORDS
        ):
            raise SearchFailure("DF605")
        count += 1
        digest.update(raw)
        yield row


def _build_index(
    store: ArtifactStore,
    refs: Sequence[tuple[str, ArtifactRef]],
    *,
    identity: str,
    dataset_id: str,
    data_artifact_id: str,
) -> tuple[ArtifactRef, int, int]:
    temp = store.put_temp()
    digest = hashlib.sha256()
    size = 0
    count = 0

    def write(row: Mapping[str, Any], *, body: bool = True) -> None:
        nonlocal size
        line = _canonical_line(row)
        if len(line) > MAX_INDEX_LINE_BYTES:
            raise SearchFailure("DF602")
        size += len(line)
        if size > MAX_INDEX_BYTES:
            raise SearchFailure("DF602")
        temp.write(line)
        if body:
            digest.update(line)

    try:
        write(
            {
                "row_type": "header",
                "schema_id": LEXICAL_INDEX_SCHEMA,
                "schema_version": LEXICAL_INDEX_VERSION,
                "index_identity": identity,
                "dataset_id": dataset_id,
                "analyzer_id": ANALYZER_ID,
                "ranking_id": RANKING_ID,
            }
        )
        for slot, ref in refs:
            with store.open(ref) as stream:
                ordinal = 0
                while True:
                    raw = stream.readline(MAX_RECORD_LINE_BYTES + 1)
                    if raw == b"":
                        break
                    if len(raw) > MAX_RECORD_LINE_BYTES or not raw.endswith(b"\n"):
                        raise SearchFailure("DF606")
                    try:
                        records = iter_record_ndjson(io.BytesIO(raw))
                        record = next(records)
                    except StopIteration:
                        raise SearchFailure("DF606") from None
                    except (TypeError, ValueError):
                        raise SearchFailure("DF606") from None
                    try:
                        next(records)
                    except StopIteration:
                        pass
                    else:
                        raise SearchFailure("DF606")
                    if encode_record(record) != raw:
                        raise SearchFailure("DF606")
                    _validate_record_count(count + 1)
                    terms = tokenize(record.content)
                    content_hash = _sha256(record.content.encode("utf-8"))
                    snippet = " ".join(record.content.split())[:MAX_SNIPPET_CHARS]
                    write(
                        {
                            "row_type": "document",
                            "source_slot": slot,
                            "ordinal": ordinal,
                            "source_asset_id": record.asset_id,
                            "record_id": record.id,
                            "record_content_sha256": content_hash,
                            "terms": list(terms),
                            "snippet": snippet,
                        }
                    )
                    ordinal += 1
                    count += 1
        write(
            {
                "row_type": "trailer",
                "record_count": count,
                "body_sha256": f"sha256:{digest.hexdigest()}",
            },
            body=False,
        )
        temp.close()
        with temp.open_for_read() as stream:
            content_hash = _sha256_stream(stream)
        ref = store.publish_atomic(temp, artifact_id=data_artifact_id)
        if ref.content_hash != content_hash:
            raise SearchFailure("DF605")
        return ref, count, size
    except BaseException:
        try:
            temp.close()
        except (OSError, ValueError):
            pass
        raise


def _sha256_stream(stream: Any) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _publish_manifest(
    store: ArtifactStore,
    *,
    identity: str,
    dataset_id: str,
    index_ref: ArtifactRef,
    size: int,
    count: int,
    artifact_id: str,
) -> None:
    value = {
        "schema_id": LEXICAL_MANIFEST_SCHEMA,
        "schema_version": LEXICAL_MANIFEST_VERSION,
        "index_identity": identity,
        "dataset_id": dataset_id,
        "analyzer_id": ANALYZER_ID,
        "ranking_id": RANKING_ID,
        "index_artifact_id": index_ref.artifact_id,
        "index_content_hash": index_ref.content_hash,
        "index_size_bytes": size,
        "record_count": count,
    }
    value["manifest_sha256"] = _sha256(canonical_bytes(value))
    temp = store.put_temp()
    try:
        temp.write(canonical_bytes(value))
        temp.close()
        store.publish_atomic(temp, artifact_id=artifact_id)
    except BaseException:
        try:
            temp.close()
        except (OSError, ValueError):
            pass
        raise


def _load_cached_index(
    store: ArtifactStore, *, identity: str, dataset_id: str,
    manifest_id: str | None = None,
    validate: bool = True,
) -> tuple[dict[str, Any], ArtifactRef] | None:
    manifest = _read_index_manifest(store, identity, manifest_id=manifest_id)
    if manifest is None or manifest.get("dataset_id") != dataset_id:
        return None
    ref = ArtifactRef(manifest["index_artifact_id"], manifest["index_content_hash"])
    try:
        if (
            not store.exists(ref)
            or store.stat(ref).size_bytes != manifest["index_size_bytes"]
            or manifest["index_size_bytes"] > MAX_INDEX_BYTES
        ):
            return None
        if validate:
            with store.open(ref) as stream:
                for _row in _iter_documents(stream, identity=identity, dataset_id=dataset_id, expected_hash=ref.content_hash):
                    pass
    except (OSError, ValueError):
        return None
    return manifest, ref


def _get_or_build_index(
    store: ArtifactStore,
    refs: Sequence[tuple[str, ArtifactRef]],
    *,
    identity: str,
    dataset_id: str,
    validate: bool = True,
) -> tuple[dict[str, Any], ArtifactRef]:
    manifest_id = _manifest_id(identity)
    data_id = _data_id(identity)
    recovering = False
    for _ in range(8):
        cached = _load_cached_index(
            store, identity=identity, dataset_id=dataset_id, manifest_id=manifest_id, validate=validate,
        )
        if cached is not None:
            return cached
        prior_ref = ArtifactRef(manifest_id, "sha256:" + "0" * 64)
        if not store.exists(prior_ref):
            if manifest_id == _manifest_id(identity) and not recovering:
                base_data_ref = ArtifactRef(_data_id(identity), "sha256:" + "0" * 64)
                if store.exists(base_data_ref):
                    try:
                        previous_hash = store.hash(base_data_ref)
                    except (OSError, ValueError):
                        raise SearchFailure("DF605") from None
                    manifest_id = _recovery_manifest_id(
                        identity, base_data_ref.artifact_id, previous_hash
                    )
                    data_id = _recovery_data_id(identity, manifest_id)
                    recovering = True
                    continue
            break
        try:
            previous_hash = store.hash(prior_ref)
        except (OSError, ValueError):
            raise SearchFailure("DF605") from None
        manifest_id = _recovery_manifest_id(identity, manifest_id, previous_hash)
        data_id = _recovery_data_id(identity, manifest_id)
        recovering = True
    else:
        raise SearchFailure("DF605")
    try:
        index_ref, count, size = _build_index(
            store, refs, identity=identity, dataset_id=dataset_id,
            data_artifact_id=data_id,
        )
    except Exception as exc:
        if isinstance(exc, SearchFailure):
            raise
        if not isinstance(exc, ArtifactCollisionError) or recovering:
            raise SearchFailure("DF607") from None
        recovering = True
        # A competing immutable publication won the first attempt; retry at a
        # deterministic recovery identity derived from that manifest's bytes.
        base_ref = ArtifactRef(data_id, "sha256:" + "0" * 64)
        try:
            prior_hash = store.hash(base_ref)
        except (OSError, ValueError):
            raise SearchFailure("DF607") from None
        manifest_id = _recovery_manifest_id(identity, _manifest_id(identity), prior_hash)
        data_id = _recovery_data_id(identity, manifest_id)
        try:
            index_ref, count, size = _build_index(
                store, refs, identity=identity, dataset_id=dataset_id,
                data_artifact_id=data_id,
            )
        except Exception:  # noqa: BLE001 - do not expose ArtifactStore/provider exception text
            raise SearchFailure("DF607") from None
    try:
        _publish_manifest(
            store, identity=identity, dataset_id=dataset_id, index_ref=index_ref,
            size=size, count=count, artifact_id=manifest_id,
        )
    except ArtifactCollisionError:
        # Immutable publication collision means a prior corrupt generation exists.
        if not recovering:
            try:
                base_ref = ArtifactRef(_manifest_id(identity), "sha256:" + "0" * 64)
                prior_hash = store.hash(base_ref)
                retry_manifest_id = _recovery_manifest_id(
                    identity, _manifest_id(identity), prior_hash
                )
                retry_data_id = _recovery_data_id(identity, retry_manifest_id)
                retry_ref, retry_count, retry_size = _build_index(
                    store, refs, identity=identity, dataset_id=dataset_id,
                    data_artifact_id=retry_data_id,
                )
                _publish_manifest(
                    store, identity=identity, dataset_id=dataset_id,
                    index_ref=retry_ref, size=retry_size, count=retry_count,
                    artifact_id=retry_manifest_id,
                )
                index_ref, count, size, manifest_id = retry_ref, retry_count, retry_size, retry_manifest_id
                recovering = True
            except Exception:  # noqa: BLE001 - expose only the catalog corruption code
                raise SearchFailure("DF605") from None
        else:
            raise SearchFailure("DF605") from None
    except Exception as exc:
        if isinstance(exc, SearchFailure):
            raise
        raise SearchFailure("DF605") from None
    manifest = {
        "schema_id": LEXICAL_MANIFEST_SCHEMA,
        "schema_version": LEXICAL_MANIFEST_VERSION,
        "index_identity": identity,
        "dataset_id": dataset_id,
        "analyzer_id": ANALYZER_ID,
        "ranking_id": RANKING_ID,
        "index_artifact_id": index_ref.artifact_id,
        "index_content_hash": index_ref.content_hash,
        "index_size_bytes": size,
        "record_count": count,
        "manifest_artifact_id": manifest_id,
    }
    return manifest, index_ref


def _normalize_query(value: Any) -> tuple[str, ...]:
    if not isinstance(value, str) or not value.strip():
        raise ToolError("DF600", field="query")
    if len(value) > MAX_QUERY_CHARS:
        raise ToolError("DF602", field="query")
    terms = tokenize(value)
    if not terms:
        raise ToolError("DF600", field="query")
    return terms


def _page_top(
    stream: Any,
    *,
    identity: str,
    dataset_id: str,
    query_terms: tuple[str, ...],
    source_filters: tuple[str, ...],
    after: tuple[int, str, int, str] | None,
    limit: int,
    expected_hash: str | None = None,
) -> list[tuple[tuple[int, str, int, str], dict[str, Any]]]:
    from dataforge_workbench.tools.api import MAX_PAGE_SIZE

    wanted = set(query_terms)
    best: list[tuple[tuple[int, str, int, str], dict[str, Any]]] = []
    for row in _iter_documents(stream, identity=identity, dataset_id=dataset_id, expected_hash=expected_hash):
        if source_filters and row["source_asset_id"] not in source_filters:
            continue
        corpus_terms = set(row["terms"])
        exact = wanted.intersection(corpus_terms)
        prefix: set[str] = set()
        substring: set[str] = set()
        matched_terms = set(exact)
        for query_term in wanted.difference(exact):
            if len(query_term) >= 2:
                matches = {term for term in corpus_terms if term.startswith(query_term)}
                if matches:
                    prefix.add(query_term)
                    matched_terms.update(matches)
                    continue
            if len(query_term) >= 3:
                matches = {term for term in corpus_terms if query_term in term}
                if matches:
                    substring.add(query_term)
                    matched_terms.update(matches)
        if not matched_terms:
            continue
        # All exact query tokens outrank a single exact token, then prefix,
        # substring, and partial exact-token overlap. Ties use corpus order.
        if len(query_terms) > 1 and len(exact) == len(query_terms):
            tier = 6
        elif len(query_terms) == 1 and exact:
            tier = 5
        elif prefix:
            tier = 4
        elif substring:
            tier = 3
        elif exact:
            tier = 2
        else:
            continue
        coverage = len(exact | prefix | substring)
        score = tier * 1_000_000 + coverage * 1_000 + len(exact)
        sort_key = (-score, row["source_slot"], row["ordinal"], row["record_id"])
        if after is not None and sort_key <= (-after[0], after[1], after[2], after[3]):
            continue
        result = {
            "source_slot": row["source_slot"],
            "ordinal": row["ordinal"],
            "source_asset_id": row["source_asset_id"],
            "record_id": row["record_id"],
            "record_content_sha256": row["record_content_sha256"],
            "snippet": row["snippet"],
            "score": score,
            "matched_terms": sorted(matched_terms),
        }
        insort(best, (sort_key, result))
        if len(best) > min(MAX_PAGE_SIZE, limit + 1):
            best.pop()
    return best


def search_corpus(
    store: ArtifactStore,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    allowed = {"schema_version", "manifest_ref", "query", "source_asset_ids", "limit", "cursor"}
    if set(payload) - allowed or not {"schema_version", "manifest_ref", "query"}.issubset(payload):
        raise ToolError("DF600")
    manifest_ref = _ref(payload["manifest_ref"])
    query_terms = _normalize_query(payload["query"])
    limit = page_limit(payload.get("limit"), default=10, maximum=50)
    source_values = payload.get("source_asset_ids", [])
    if (
        not isinstance(source_values, list)
        or len(source_values) > MAX_SOURCE_FILTERS
        or any(
            not isinstance(item, str)
            or re.fullmatch(r"asset:[A-Za-z0-9._+-]+(?::[A-Za-z0-9._+-]+)*", item) is None
            or len(item) > 256
            for item in source_values
        )
        or len(set(source_values)) != len(source_values)
    ):
        raise ToolError("DF602", field="source_asset_ids")
    source_filters = tuple(sorted(source_values))
    dataset_id, refs = _verified_corpus(store, manifest_ref)
    identity = _index_identity(dataset_id, refs)
    cursor_binding = {
        "schema_version": "dataforge.tools.cursor.v1",
        "tool": "search_corpus",
        "index_identity": identity,
        "dataset_id": dataset_id,
        "query_sha256": _sha256(canonical_bytes(list(query_terms))),
        "source_filters_sha256": _sha256(canonical_bytes(list(source_filters))),
        "limit": limit,
    }
    after = None
    if "cursor" in payload:
        cursor = read_cursor(payload["cursor"], cursor_binding, max_bytes=2048)
        position = cursor.get("last")
        if (
            not isinstance(position, list)
            or len(position) != 4
            or type(position[0]) is not int
            or not isinstance(position[1], str)
            or type(position[2]) is not int
            or not isinstance(position[3], str)
        ):
            raise ToolError("DF603")
        after = (position[0], position[1], position[2], position[3])
    try:
        for attempt in range(2):
            index_manifest, index_ref = _get_or_build_index(
                store, refs, identity=identity, dataset_id=dataset_id, validate=bool(attempt),
            )
            try:
                with store.open(index_ref) as stream:
                    page = _page_top(
                        stream, identity=identity, dataset_id=dataset_id,
                        query_terms=query_terms, source_filters=source_filters,
                        after=after, limit=limit, expected_hash=index_ref.content_hash,
                    )
                break
            except SearchFailure:
                if attempt:
                    raise
    except ToolError:
        raise
    except SearchFailure as exc:
        if exc.code == "DF605":
            raise
        raise
    except OSError:
        raise SearchFailure("DF604") from None
    results = []
    artifact_by_slot = dict(refs)
    for key, row in page[:limit]:
        record_ref = artifact_by_slot.get(row["source_slot"])
        if record_ref is None:
            raise SearchFailure("DF605")
        results.append(
            {
                "dataset_id": dataset_id,
                "manifest_artifact_id": manifest_ref.artifact_id,
                "manifest_content_hash": manifest_ref.content_hash,
                "index_identity": identity,
                "index_artifact_id": index_ref.artifact_id,
                "record_artifact_id": record_ref.artifact_id,
                "record_artifact_hash": record_ref.content_hash,
                "source_asset_id": row["source_asset_id"],
                "record_id": row["record_id"],
                "record_content_sha256": row["record_content_sha256"],
                "snippet": row["snippet"],
                "score": row["score"],
                "matched_terms": row["matched_terms"],
            }
        )
    next_cursor = None
    if len(page) > limit and results:
        last = page[limit - 1][0]
        next_cursor = make_cursor(
            {**cursor_binding, "last": [-last[0], last[1], last[2], last[3]]},
            max_bytes=2048,
        )
    return {
        "dataset_id": dataset_id,
        "index_identity": identity,
        "index_artifact_id": index_ref.artifact_id,
        "index_manifest_artifact_id": index_manifest.get("manifest_artifact_id", _manifest_id(identity)),
        "analyzer_id": ANALYZER_ID,
        "ranking_id": RANKING_ID,
        "results": results,
        "page": {
            "limit": limit,
            "next_cursor": next_cursor,
            "end": next_cursor is None,
        },
    }
