"""Bounded Dataset and canonical Review read/write operations for Desktop."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import unicodedata
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from threading import Lock
from typing import Any
from urllib.parse import unquote, urlsplit

from dataforge_workbench.artifacts.local import LocalArtifactStore, artifact_dependency_fingerprint as _dataset_fingerprint
from dataforge_workbench.datasets.common import canonical_bytes
from dataforge_workbench.datasets.m11 import verify_m11_dataset_manifest
from dataforge_workbench.datasets.models import QAResultArtifact, TrainingCandidateArtifact
from dataforge_workbench.datasets.verify import verify_dataset_manifest
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.reviews.coordinator import (
    ReviewCoordinator,
    _artifact_row_index,
    _candidate_parser_for_artifact,
    _parse_qa,
    _parse_selection,
)
from dataforge_workbench.reviews.models import ReviewSelectionArtifact
from dataforge_workbench.state import (
    ReviewRepository,
    SQLiteSourceStateRepository,
    SQLiteStateRepository,
    StateError,
    StoredReviewItem,
)

_DATASET_SCHEMAS = (
    "dataforge.dataset-manifest.json",
    "dataforge.m11-dataset-manifest.json",
)
_MAX_MANIFEST_BYTES = 1024 * 1024
_MAX_RECORD_LINE_BYTES = 1024 * 1024
_MAX_PAGE_SIZE = 50
_MAX_PREVIEW_CHARS = 240
_MAX_DISPLAY_NAME_CHARS = 120
_CURSOR_RE = re.compile(r"^(?:0|[1-9][0-9]{0,8})$")
_SECRET_QUERY_RE = re.compile(r"(?:token|secret|signature|sig|auth|credential|password|api[_-]?key)\s*=", re.IGNORECASE)
_TITLE_KEYS = ("source_title", "title", "display_name", "source_name")
_FILENAME_KEYS = ("original_filename", "filename", "file_name")


# Cache only successful verification; every dependency's file identity is checked on reuse.
_VERIFIED_DATASETS: OrderedDict[tuple, tuple] = OrderedDict()
_VERIFICATION_LOCK = Lock()
_MAX_VERIFIED_DATASETS = 128
_PAGE_OFFSETS: OrderedDict[tuple, int] = OrderedDict()
_MAX_PAGE_OFFSETS = 512




class DesktopDataError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _limit(value: str, *, default: int = 20) -> int:
    if value == "":
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise DesktopDataError("DF618") from None
    maximum = _MAX_PAGE_SIZE if default == 50 else 20
    if not 1 <= parsed <= maximum:
        raise DesktopDataError("DF618")
    return parsed


def _decode_dataset_cursor(value: str) -> tuple[str, str] | None:
    if not value:
        return None
    if len(value) > 512:
        raise DesktopDataError("DF603")
    try:
        encoded = value.encode("ascii")
        padded = encoded + b"=" * (-len(encoded) % 4)
        raw = base64.b64decode(padded, altchars=b"-_", validate=True)
        parsed = json.loads(raw.decode("utf-8", errors="strict"))
    except (UnicodeEncodeError, UnicodeDecodeError, ValueError, json.JSONDecodeError):
        raise DesktopDataError("DF603") from None
    if (
        not isinstance(parsed, list)
        or len(parsed) != 2
        or not all(isinstance(item, str) and item for item in parsed)
        or len(parsed[0]) > 128
        or len(parsed[1]) > 256
    ):
        raise DesktopDataError("DF603")
    return parsed[0], parsed[1]


def _encode_dataset_cursor(published_at: str, artifact_id: str) -> str:
    raw = json.dumps([published_at, artifact_id], separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _preview(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return text if len(text) <= _MAX_PREVIEW_CHARS else text[:_MAX_PREVIEW_CHARS] + "…"


def _artifact_ref(value: Any) -> ArtifactRef:
    if (
        not isinstance(value, dict)
        or not {"artifact_id", "content_hash"}.issubset(value)
        or set(value) - {"artifact_id", "content_hash", "record_count"}
        or not isinstance(value.get("artifact_id"), str)
        or not isinstance(value.get("content_hash"), str)
        or (
            "record_count" in value
            and (not isinstance(value["record_count"], int) or value["record_count"] < 0)
        )
    ):
        raise DesktopDataError("DF475")
    return ArtifactRef(value["artifact_id"], value["content_hash"])


def _artifact_refs(value: dict[str, Any]) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for section in ("inputs", "intermediates"):
        rows = value.get(section)
        if not isinstance(rows, dict):
            continue
        for slot, raw_ref in rows.items():
            if raw_ref is None:
                continue
            try:
                ref = _artifact_ref(raw_ref)
            except DesktopDataError:
                continue
            result.append(
                {
                    "role": f"{section}.{slot}",
                    "artifact_id": ref.artifact_id,
                    "content_hash": ref.content_hash,
                }
            )
    return result[:16]


def _clean_display_label(value: Any, *, filename: bool = False) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or _SECRET_QUERY_RE.search(text):
        return None
    if filename:
        if "://" in text:
            return None
        text = PurePosixPath(text.replace("\\", "/")).name
        text = Path(text).stem or text
    else:
        if "://" in text or "/" in text or "\\" in text or text.startswith("~"):
            return None
    text = " ".join(text.split())
    if not text or any(unicodedata.category(char) in {"Cc", "Cf", "Cs"} for char in text):
        return None
    return text[:_MAX_DISPLAY_NAME_CHARS].rstrip() or None


def _source_filename(locator: Any) -> str | None:
    if not isinstance(locator, str):
        return None
    try:
        parts = urlsplit(locator)
    except ValueError:
        return None
    if parts.query or parts.fragment or parts.username or parts.password:
        return None
    if parts.scheme == "local":
        logical_path = unquote(parts.path.lstrip("/"))
        if not logical_path or logical_path.startswith(("/", "\\")):
            return None
        if any(part in {"", ".", ".."} for part in logical_path.split("/")):
            return None
    elif parts.scheme in {"http", "https"} and parts.hostname:
        logical_path = unquote(parts.path.lstrip("/"))
    else:
        return None
    return _clean_display_label(logical_path, filename=True)


def _name_from_metadata(metadata: Any) -> str | None:
    if not isinstance(metadata, dict):
        return None
    for key in _TITLE_KEYS:
        value = _clean_display_label(metadata.get(key))
        if value:
            return value
    for key in _FILENAME_KEYS:
        value = _clean_display_label(metadata.get(key), filename=True)
        if value:
            return value
    return None


def _fallback_dataset_name(dataset_id: Any, profile_id: Any) -> str:
    profile = {
        "source_only": "Source-only dataset",
        "teacher_pair": "Teacher-pair dataset",
        "source_pair": "Source-pair dataset",
        "parallel_book_dataset": "Parallel book dataset",
    }.get(profile_id)
    if profile:
        return profile
    identifier = dataset_id.rsplit(":", 1)[-1] if isinstance(dataset_id, str) else ""
    suffix = identifier[-8:] if identifier else "unknown"
    return f"Dataset {suffix}"


class DatasetReviewService:
    """Thin Desktop facade. Canonical state remains in M1/M7/M10/M8 services."""

    def __init__(
        self,
        state_db: str | Path,
        artifact_root: str | Path,
        *,
        start_worker: Callable[[str], None] | None = None,
    ) -> None:
        self.state_db = Path(state_db)
        self.artifact_root = Path(artifact_root)
        self.start_worker = start_worker or (lambda _job_id: None)

    def _open(self) -> tuple[SQLiteSourceStateRepository, LocalArtifactStore]:
        state: SQLiteSourceStateRepository | None = None
        try:
            state = SQLiteSourceStateRepository(self.state_db)
            store = LocalArtifactStore(self.artifact_root, create=False)
            return state, store
        except Exception:  # noqa: BLE001 - hide local DB/filesystem details at the IPC boundary.
            if state is not None:
                state.close()
            raise DesktopDataError("DF003") from None

    @staticmethod
    def _read_manifest(
        state: SQLiteStateRepository,
        store: LocalArtifactStore,
        artifact_id: str,
    ) -> tuple[Artifact, ArtifactRef, dict[str, Any]]:
        try:
            artifact_record = state.get_artifact_record(artifact_id)
        except StateError:
            raise DesktopDataError("DF475") from None
        artifact = artifact_record.artifact
        if artifact.schema_id not in _DATASET_SCHEMAS or artifact.schema_version != "1":
            raise DesktopDataError("DF475")
        ref = ArtifactRef(artifact.artifact_id, artifact.content_hash)
        try:
            if not store.exists(ref):
                raise DesktopDataError("DF476")
            stat = store.stat(ref)
            if stat.size_bytes != artifact.size_bytes or stat.size_bytes > _MAX_MANIFEST_BYTES:
                raise DesktopDataError("DF475")
            with store.open(ref) as stream:
                raw = stream.read(_MAX_MANIFEST_BYTES + 1)
            if len(raw) > _MAX_MANIFEST_BYTES or len(raw) != stat.size_bytes:
                raise DesktopDataError("DF475")
            if f"sha256:{hashlib.sha256(raw).hexdigest()}" != artifact.content_hash:
                raise DesktopDataError("DF477")
            value = json.loads(raw.decode("utf-8", errors="strict"))
            if not isinstance(value, dict):
                raise DesktopDataError("DF475")
            canonical = canonical_bytes(value)
            if raw not in (canonical, canonical + b"\n"):
                raise DesktopDataError("DF475")
        except DesktopDataError:
            raise
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            raise DesktopDataError("DF475") from None
        if value.get("schema_id") != artifact.schema_id or value.get("schema_version") != "1":
            raise DesktopDataError("DF475")
        verifier = (
            verify_dataset_manifest
            if artifact.schema_id == "dataforge.dataset-manifest.json"
            else verify_m11_dataset_manifest
        )
        cache_key = (str(store.objects_dir.resolve()), ref.artifact_id, ref.content_hash)
        try:
            fingerprint = _dataset_fingerprint(store, ref, value)
        except OSError:
            fingerprint = None
        with _VERIFICATION_LOCK:
            if fingerprint is not None and _VERIFIED_DATASETS.get(cache_key) == fingerprint:
                _VERIFIED_DATASETS.move_to_end(cache_key)
                return artifact, ref, value
            _VERIFIED_DATASETS.pop(cache_key, None)
        try:
            result = verifier(store, value)
        except Exception:  # noqa: BLE001 - malformed artifacts must fail closed.
            raise DesktopDataError("DF475") from None
        if not result.ok:
            code = next((item for item in result.findings if item in {"DF475", "DF476", "DF477", "DF478", "DF479", "DF480", "DF481", "DF809", "DF810", "DF812"}), "DF475")
            raise DesktopDataError(code)
        try:
            unchanged = fingerprint is not None and _dataset_fingerprint(store, ref, value) == fingerprint
        except OSError:
            unchanged = False
        if unchanged:
            with _VERIFICATION_LOCK:
                _VERIFIED_DATASETS[cache_key] = fingerprint
                _VERIFIED_DATASETS.move_to_end(cache_key)
                while len(_VERIFIED_DATASETS) > _MAX_VERIFIED_DATASETS:
                    _VERIFIED_DATASETS.popitem(last=False)
        return artifact, ref, value

    @staticmethod
    def _inferred_display_name(
        state: SQLiteSourceStateRepository,
        value: dict[str, Any],
    ) -> str:
        dataset_id = value.get("dataset_id")
        references: list[dict[str, Any]] = []
        for section in ("inputs", "intermediates"):
            rows = value.get(section)
            if not isinstance(rows, dict):
                continue
            preferred = (
                ("record_artifact", "source_record_artifact", "target_record_artifact")
                if section == "inputs"
                else ("source_pair_evidence_artifact",)
            )
            references.extend(rows[key] for key in preferred if isinstance(rows.get(key), dict))

        for reference in references:
            artifact_id = reference.get("artifact_id")
            if not isinstance(artifact_id, str):
                continue
            try:
                source_artifact = state.get_artifact_record(artifact_id).artifact
            except StateError:
                continue
            for metadata in (source_artifact.metadata, source_artifact.provenance):
                title = _name_from_metadata(metadata)
                if title:
                    return title
            if source_artifact.source_asset_id:
                try:
                    materializations = state.source_materialization_rows(
                        source_asset_id=source_artifact.source_asset_id
                    )
                except StateError:
                    materializations = ()
                for materialization in materializations:
                    for metadata in (materialization.metadata, materialization.provenance):
                        title = _name_from_metadata(metadata)
                        if title:
                            return title
                    title = _source_filename(materialization.source_locator)
                    if title:
                        return title
            title = _source_filename(source_artifact.provenance.get("source_locator"))
            if title:
                return title
        return _fallback_dataset_name(dataset_id, value.get("profile_id"))

    @classmethod
    def _display_name(
        cls,
        state: SQLiteSourceStateRepository,
        value: dict[str, Any],
    ) -> str:
        dataset_id = value.get("dataset_id")
        if isinstance(dataset_id, str):
            stored = state.get_dataset_display_name(dataset_id)
            if stored:
                return stored
        return cls._inferred_display_name(state, value)

    @classmethod
    def _summary(
        cls,
        state: SQLiteSourceStateRepository,
        artifact: Artifact,
        published_at: str,
        value: dict[str, Any],
    ) -> dict[str, Any]:
        exports = value.get("exports", {})
        display_name = cls._display_name(state, value)
        return {
            "manifest_artifact_id": artifact.artifact_id,
            "manifest_content_hash": artifact.content_hash,
            "dataset_id": value.get("dataset_id"),
            "display_name": display_name,
            "manifest_schema": artifact.schema_id,
            "published_at": published_at,
            "verification_state": "VALID",
            "diagnostic_code": None,
            "counts": value.get("counts"),
            "split_counts": {
                name: row.get("record_count") if isinstance(row, dict) else None
                for name, row in exports.items()
            },
            "profile_id": value.get("profile_id"),
            "quality_ceiling": "SILVER",
        }

    @classmethod
    def _backfill_dataset_names(
        cls,
        state: SQLiteSourceStateRepository,
        store: LocalArtifactStore,
    ) -> None:
        after = None
        while True:
            records = state.list_unindexed_dataset_manifest_records_page(after=after, limit=21)
            if not records:
                return
            for record in records:
                try:
                    _artifact, _ref, manifest = cls._read_manifest(
                        state, store, record.artifact.artifact_id
                    )
                except DesktopDataError:
                    continue
                dataset_id = manifest.get("dataset_id")
                if (
                    not isinstance(dataset_id, str)
                    or record.artifact.metadata.get("dataset_id") != dataset_id
                ):
                    continue
                inferred = cls._inferred_display_name(state, manifest)
                state.set_auto_dataset_display_name(dataset_id, inferred)
            last = records[-1]
            after = (last.published_at, last.artifact.artifact_id)
            if len(records) < 21:
                return

    def dataset_list(self, *, limit: str, cursor: str) -> dict[str, Any]:
        page_limit = _limit(limit)
        after = _decode_dataset_cursor(cursor)
        state, store = self._open()
        try:
            self._backfill_dataset_names(state, store)
            records = state.list_artifact_records_page(
                schema_ids=_DATASET_SCHEMAS, after=after, limit=page_limit + 1
            )
            has_more = len(records) > page_limit
            summaries: list[dict[str, Any]] = []
            for record in records[:page_limit]:
                artifact = record.artifact
                try:
                    _verified, _ref, manifest = self._read_manifest(state, store, artifact.artifact_id)
                    summaries.append(self._summary(state, artifact, record.published_at, manifest))
                except DesktopDataError as exc:
                    summaries.append(
                        {
                            "manifest_artifact_id": artifact.artifact_id,
                            "manifest_content_hash": artifact.content_hash,
                            "dataset_id": None,
                            "display_name": None,
                            "manifest_schema": artifact.schema_id,
                            "published_at": record.published_at,
                            "verification_state": "FAILED",
                            "diagnostic_code": exc.code,
                            "counts": None,
                            "split_counts": None,
                            "profile_id": None,
                            "quality_ceiling": "UNAVAILABLE",
                        }
                    )
            next_cursor = ""
            if has_more and records:
                last = records[page_limit - 1]
                next_cursor = _encode_dataset_cursor(last.published_at, last.artifact.artifact_id)
            return {"datasets": summaries, "next_cursor": next_cursor, "end": not has_more, "limit": page_limit}
        except DesktopDataError:
            raise
        except Exception:  # noqa: BLE001 - hide storage details from the desktop response.
            raise DesktopDataError("DF499") from None
        finally:
            state.close()

    def dataset_search_names(self, *, query: str, limit: str, cursor: str) -> dict[str, Any]:
        name_query = query.strip() if isinstance(query, str) else ""
        if not name_query or len(name_query) > 512:
            raise DesktopDataError("DF618")
        page_limit = _limit(limit)
        after = _decode_dataset_cursor(cursor)
        state, store = self._open()
        try:
            self._backfill_dataset_names(state, store)
            scan_after = after
            summaries: list[dict[str, Any]] = []
            result_keys: list[tuple[str, str]] = []
            has_more = False
            while len(summaries) <= page_limit:
                names = state.search_dataset_display_names_page(
                    name_query, after=scan_after, limit=page_limit + 1
                )
                if not names:
                    break
                for display_name, dataset_id in names:
                    scan_after = (display_name, dataset_id)
                    record = state.latest_dataset_manifest_record(dataset_id)
                    if record is None:
                        continue
                    try:
                        artifact, _ref, manifest = self._read_manifest(
                            state, store, record.artifact.artifact_id
                        )
                    except DesktopDataError:
                        continue
                    if (
                        manifest.get("dataset_id") != dataset_id
                        or artifact.metadata.get("dataset_id") != dataset_id
                    ):
                        continue
                    summaries.append(
                        self._summary(state, artifact, record.published_at, manifest)
                    )
                    result_keys.append((display_name, dataset_id))
                    if len(summaries) > page_limit:
                        has_more = True
                        break
                if has_more or len(names) < page_limit + 1:
                    break
            next_cursor = ""
            if has_more:
                next_cursor = _encode_dataset_cursor(*result_keys[page_limit - 1])
            return {
                "datasets": summaries[:page_limit],
                "next_cursor": next_cursor,
                "end": not has_more,
                "limit": page_limit,
            }
        except DesktopDataError:
            raise
        except Exception:  # noqa: BLE001 - hide storage details at the desktop boundary.
            raise DesktopDataError("DF499") from None
        finally:
            state.close()

    def dataset_get(self, *, manifest_artifact_id: str) -> dict[str, Any]:
        state, store = self._open()
        try:
            artifact, _ref, value = self._read_manifest(state, store, manifest_artifact_id)
            summary = self._summary(
                state,
                artifact,
                state.get_artifact_record(artifact.artifact_id).published_at,
                value,
            )
            return {
                **summary,
                "policies": value.get("policies"),
                "split": value.get("split"),
                "provenance": _artifact_refs(value),
                "exports": value.get("exports"),
            }
        except DesktopDataError:
            raise
        except Exception:  # noqa: BLE001 - hide storage details from the desktop response.
            raise DesktopDataError("DF499") from None
        finally:
            state.close()

    def dataset_rename(self, *, manifest_artifact_id: str, display_name: str) -> dict[str, Any]:
        name = display_name.strip() if isinstance(display_name, str) else ""
        if (
            not name
            or len(name) > _MAX_DISPLAY_NAME_CHARS
            or _SECRET_QUERY_RE.search(name)
            or "://" in name
            or "/" in name
            or "\\" in name
            or name.startswith("~")
            or any(unicodedata.category(char) in {"Cc", "Cf", "Cs"} for char in name)
        ):
            raise DesktopDataError("DF618")
        try:
            if len(name.encode("utf-8")) > 480:
                raise DesktopDataError("DF618")
        except UnicodeEncodeError:
            raise DesktopDataError("DF618") from None
        state, store = self._open()
        try:
            artifact, _ref, manifest = self._read_manifest(state, store, manifest_artifact_id)
            dataset_id = manifest.get("dataset_id")
            if not isinstance(dataset_id, str) or not dataset_id:
                raise DesktopDataError("DF475")
            state.set_dataset_display_name(dataset_id, name)
            summary = self._summary(
                state,
                artifact,
                state.get_artifact_record(artifact.artifact_id).published_at,
                manifest,
            )
            return {
                **summary,
                "policies": manifest.get("policies"),
                "split": manifest.get("split"),
                "provenance": _artifact_refs(manifest),
                "exports": manifest.get("exports"),
            }
        except DesktopDataError:
            raise
        except Exception:  # noqa: BLE001 - hide storage details from the desktop response.
            raise DesktopDataError("DF499") from None
        finally:
            state.close()

    def dataset_page(
        self, *, manifest_artifact_id: str, split: str, limit: str, cursor: str
    ) -> dict[str, Any]:
        if split not in {"train", "validation", "test"}:
            raise DesktopDataError("DF618")
        page_limit = _limit(limit, default=50)
        if cursor and _CURSOR_RE.fullmatch(cursor) is None:
            raise DesktopDataError("DF603")
        start = int(cursor or "0")
        state, store = self._open()
        try:
            _artifact, _manifest_ref, manifest = self._read_manifest(state, store, manifest_artifact_id)
            export = manifest["exports"].get(split)
            if not isinstance(export, dict):
                raise DesktopDataError("DF475")
            record_count = export.get("record_count")
            if (
                not isinstance(record_count, int)
                or record_count < 0
                or start > record_count
            ):
                raise DesktopDataError("DF603")
            ref = _artifact_ref(export)
            if not store.exists(ref):
                raise DesktopDataError("DF476")
            rows: list[dict[str, Any]] = []
            export_schema = manifest["schema_id"]
            expected_keys = (
                {"id", "input", "output", "source_group_id", "source_record_id"}
                if export_schema == "dataforge.dataset-manifest.json"
                else {"schema", "training_record_id", "input", "output", "source_group_id", "source_record_id", "source_pair_evidence_id"}
            )
            file_stat = store._path_for_id(ref.artifact_id).stat()
            identity = (str(self.artifact_root.resolve()), ref.artifact_id, ref.content_hash,
                        file_stat.st_dev, file_stat.st_ino, file_stat.st_size,
                        file_stat.st_mtime_ns, file_stat.st_ctime_ns)
            with _VERIFICATION_LOCK:
                boundary = max((key[-1] for key in _PAGE_OFFSETS if key[:-1] == identity and key[-1] <= start), default=0)
                offset = _PAGE_OFFSETS.get((*identity, boundary), 0)
            with store.open(ref) as stream:
                stream.seek(offset)
                ordinal = boundary
                while ordinal < start:
                    if not _read_bounded_line(stream):
                        raise DesktopDataError("DF478")
                    ordinal += 1
                while len(rows) < page_limit:
                    raw = _read_bounded_line(stream)
                    if not raw:
                        break
                    try:
                        row = json.loads(raw.decode("utf-8", errors="strict"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        raise DesktopDataError("DF475") from None
                    if not isinstance(row, dict) or set(row) != expected_keys:
                        raise DesktopDataError("DF475")
                    if export_schema == "dataforge.m11-dataset-manifest.json" and row["schema"] != "dataforge.m11-training-example.v1":
                        raise DesktopDataError("DF475")
                    record_id = row.get("id", row.get("training_record_id"))
                    rows.append(
                        {
                            "record_id": record_id,
                            "input_preview": _preview(row.get("input")),
                            "output_preview": _preview(row.get("output")),
                            "source_record_id": row.get("source_record_id"),
                            "source_group_id": row.get("source_group_id"),
                            "source_pair_evidence_id": row.get("source_pair_evidence_id"),
                            "qa_status": "ACCEPT",
                        }
                    )
                    ordinal += 1
                end_offset = stream.tell()
            with _VERIFICATION_LOCK:
                _PAGE_OFFSETS[(*identity, ordinal)] = end_offset
                _PAGE_OFFSETS.move_to_end((*identity, ordinal))
                while len(_PAGE_OFFSETS) > _MAX_PAGE_OFFSETS:
                    _PAGE_OFFSETS.popitem(last=False)
            next_start = start + len(rows)
            next_cursor = str(next_start) if next_start < record_count else ""
            return {
                "dataset_id": manifest["dataset_id"],
                "split": split,
                "total_count": record_count,
                "start_ordinal": start,
                "rows": rows,
                "previous_cursor": str(max(0, start - page_limit)) if start else "",
                "next_cursor": next_cursor,
                "end": not next_cursor,
                "limit": page_limit,
            }
        except DesktopDataError:
            raise
        except (OSError, ValueError, KeyError, TypeError):
            raise DesktopDataError("DF475") from None
        finally:
            state.close()

    def review_list(self, *, state_filter: str, limit: str, cursor: str) -> dict[str, Any]:
        page_limit = _limit(limit)
        if len(cursor) > 256:
            raise DesktopDataError("DF618")
        state, store = self._open()
        try:
            repository = ReviewRepository(state)
            requested_state = state_filter or None
            page = repository.list_items_page(
                state=requested_state, after_review_id=cursor or None, limit=page_limit + 1
            )
            has_more = len(page) > page_limit
            selected = page[:page_limit]
            groups: dict[tuple[str, str, str, str, str, str], list[StoredReviewItem]] = {}
            for item in selected:
                key = (
                    item.candidate_artifact_id,
                    item.candidate_artifact_hash,
                    item.qa_artifact_id,
                    item.qa_artifact_hash,
                    item.selection_artifact_id,
                    item.selection_artifact_hash,
                )
                groups.setdefault(key, []).append(item)
            summaries: dict[str, dict[str, Any]] = {}
            coordinator = ReviewCoordinator(state, store, repository)
            for key, items in groups.items():
                candidate_artifact = self._verified_artifact(state, store, key[0], key[1], "dataforge.training-candidate.ndjson", "DF433")
                self._verified_artifact(state, store, key[2], key[3], "dataforge.qa-result.ndjson", "DF433")
                self._verified_artifact(state, store, key[4], key[5], "dataforge.review-selection.ndjson", "DF433")
                candidate_parser = _candidate_parser_for_artifact(candidate_artifact, "DF431")
                with (
                    _artifact_row_index(store, ArtifactRef(key[0], key[1]), candidate_parser) as candidates,
                    _artifact_row_index(store, ArtifactRef(key[2], key[3]), _parse_qa) as qas,
                    _artifact_row_index(store, ArtifactRef(key[4], key[5]), _parse_selection) as selections,
                ):
                    for item in items:
                        candidate = candidates.get(item.candidate_id)
                        qa = qas.get(item.candidate_id)
                        selection = selections.get(item.candidate_id)
                        if (
                            candidate is None or qa is None or selection is None
                            or qa.qa_result_id != item.qa_result_id
                            or selection.selection_id != item.selection_id
                            or qa.status != item.qa_status
                        ):
                            raise DesktopDataError("DF431")
                        review = coordinator.review_item(item, candidate, qa, selection)
                        summaries[item.review_id] = self._review_summary(item, review)
            next_cursor = selected[-1].review_id if has_more and selected else ""
            return {"items": [summaries[item.review_id] for item in selected], "next_cursor": next_cursor, "end": not has_more, "limit": page_limit}
        except DesktopDataError:
            raise
        except Exception as exc:  # noqa: BLE001 - translate unexpected review/storage errors to stable diagnostics.
            code = getattr(exc, "diagnostic_code", None)
            raise DesktopDataError(code if isinstance(code, str) and code.startswith("DF4") else "DF449") from None
        finally:
            state.close()

    @staticmethod
    def _verified_artifact(
        state: SQLiteStateRepository,
        store: LocalArtifactStore,
        artifact_id: str,
        content_hash: str,
        schema_id: str,
        error_code: str,
    ) -> Artifact:
        try:
            artifact = state.get_artifact(artifact_id)
            ref = ArtifactRef(artifact_id, content_hash)
            if artifact.content_hash != content_hash or artifact.schema_id != schema_id or artifact.schema_version not in {"1", "2"}:
                raise DesktopDataError(error_code)
            if not store.exists(ref) or store.stat(ref).size_bytes != artifact.size_bytes or store.hash(ref) != content_hash:
                raise DesktopDataError(error_code)
            return artifact
        except DesktopDataError:
            raise
        except Exception:  # noqa: BLE001 - keep physical-storage details out of IPC.
            raise DesktopDataError(error_code) from None

    @staticmethod
    def _review_summary(item: StoredReviewItem, review: Any) -> dict[str, Any]:
        value = dict(review.original_value)
        findings = review.evidence.get("findings", [])
        return {
            "review_id": item.review_id,
            "candidate_id": item.candidate_id,
            "qa_result_id": item.qa_result_id,
            "qa_status": item.qa_status,
            "state": item.state,
            "version": item.version,
            "updated_at": item.updated_at,
            "mode": value.get("mode"),
            "source_preview": _preview(value.get("input")),
            "output_preview": _preview(value.get("target")),
            "source_record_id": value.get("source_record_id"),
            "source_group_id": value.get("source_group_id"),
            "findings": findings[:20] if isinstance(findings, list) else [],
        }

    def review_get(self, *, review_id: str) -> dict[str, Any]:
        state, store = self._open()
        try:
            repository = ReviewRepository(state)
            try:
                item = repository.get_item(review_id)
            except Exception as exc:  # noqa: BLE001 - a missing/stale row has one stable public diagnostic.
                code = getattr(exc, "diagnostic_code", None)
                raise DesktopDataError(code if code in {"DF434"} else "DF434") from None
            candidate_artifact = self._verified_artifact(state, store, item.candidate_artifact_id, item.candidate_artifact_hash, "dataforge.training-candidate.ndjson", "DF431")
            self._verified_artifact(state, store, item.qa_artifact_id, item.qa_artifact_hash, "dataforge.qa-result.ndjson", "DF431")
            self._verified_artifact(state, store, item.selection_artifact_id, item.selection_artifact_hash, "dataforge.review-selection.ndjson", "DF431")
            coordinator = ReviewCoordinator(state, store, repository)
            candidate_parser = _candidate_parser_for_artifact(candidate_artifact, "DF431")
            with (
                _artifact_row_index(store, ArtifactRef(item.candidate_artifact_id, item.candidate_artifact_hash), candidate_parser) as candidates,
                _artifact_row_index(store, ArtifactRef(item.qa_artifact_id, item.qa_artifact_hash), _parse_qa) as qas,
                _artifact_row_index(store, ArtifactRef(item.selection_artifact_id, item.selection_artifact_hash), _parse_selection) as selections,
            ):
                candidate = candidates.get(item.candidate_id)
                qa = qas.get(item.candidate_id)
                selection = selections.get(item.candidate_id)
                if candidate is None or qa is None or selection is None or qa.qa_result_id != item.qa_result_id or selection.selection_id != item.selection_id:
                    raise DesktopDataError("DF431")
                review = coordinator.review_item(item, candidate, qa, selection)
            decision = repository.decision(item.decision_id) if item.decision_id else None
            replacement = self._replacement_detail(state, store, item)
            events = [
                {
                    "event_seq": event.event_seq,
                    "event_type": event.event_type,
                    "state_after": event.state_after,
                    "item_version": event.item_version,
                    "created_at": event.created_at,
                    "reason_code": event.reason_code,
                }
                for event in repository.events_page(review_id)
            ]
            original = dict(review.original_value)
            return {
                **self._review_summary(item, review),
                "candidate": {
                    "mode": candidate.mode,
                    "input_preview": _preview(candidate.input),
                    "editable_input": (
                        candidate.input
                        if isinstance(candidate.input, str)
                        and len(candidate.input.encode("utf-8")) <= 65536
                        else None
                    ),
                    "edit_available": (
                        isinstance(candidate.input, str)
                        and len(candidate.input.encode("utf-8")) <= 65536
                    ),
                    "target_preview": _preview(candidate.target),
                    "target_is_null": candidate.target is None,
                    "lineage": {
                        key: candidate.lineage.get(key)
                        for key in ("record_artifact_id", "record_artifact_hash", "teacher_result_artifact_id", "teacher_result_artifact_hash", "source_pair_evidence_id")
                        if candidate.lineage.get(key) is not None
                    },
                },
                "qa": {
                    "status": qa.status,
                    "qa_result_id": qa.qa_result_id,
                    "policy_id": qa.qa_policy_id,
                    "findings": [
                        {"validator_id": finding.validator_id, "severity": finding.severity, "detail_code": finding.detail_code}
                        for finding in qa.findings[:20]
                    ],
                },
                "decision": None if decision is None else {
                    "action": decision.action,
                    "decision_id": decision.decision_id,
                    "actor_ref": decision.actor_ref,
                    "accepted_at": decision.accepted_at,
                },
                "replacement": replacement,
                "events": events,
                "provenance": {
                    "candidate_artifact_id": item.candidate_artifact_id,
                    "candidate_artifact_hash": item.candidate_artifact_hash,
                    "qa_artifact_id": item.qa_artifact_id,
                    "qa_artifact_hash": item.qa_artifact_hash,
                    "selection_artifact_id": item.selection_artifact_id,
                    "selection_artifact_hash": item.selection_artifact_hash,
                    "source_asset_id": original.get("source_asset_id"),
                    "source_record_id": original.get("source_record_id"),
                },
            }
        except DesktopDataError:
            raise
        except Exception as exc:  # noqa: BLE001 - stable diagnostics, never raw backend exception text.
            code = getattr(exc, "diagnostic_code", None)
            raise DesktopDataError(code if isinstance(code, str) and code.startswith("DF4") else "DF449") from None
        finally:
            state.close()

    def _replacement_detail(
        self,
        state: SQLiteStateRepository,
        store: LocalArtifactStore,
        item: StoredReviewItem,
    ) -> dict[str, Any] | None:
        if item.replacement_artifact_id is None:
            return None
        artifact = self._verified_artifact(state, store, item.replacement_artifact_id, item.replacement_artifact_hash or "", "dataforge.training-candidate.ndjson", "DF445")
        parser = _candidate_parser_for_artifact(artifact, "DF445")
        with _artifact_row_index(store, ArtifactRef(item.replacement_artifact_id, item.replacement_artifact_hash or ""), parser) as index:
            candidate = index.get(item.replacement_candidate_id or "")
            if candidate is None:
                raise DesktopDataError("DF446")
        reqa = None
        if item.reqa_artifact_id and item.reqa_artifact_hash:
            self._verified_artifact(state, store, item.reqa_artifact_id, item.reqa_artifact_hash, "dataforge.qa-result.ndjson", "DF448")
            with _artifact_row_index(store, ArtifactRef(item.reqa_artifact_id, item.reqa_artifact_hash), _parse_qa) as qa_index:
                qa = qa_index.get(item.replacement_candidate_id or "")
                if qa is None or qa.qa_result_id != item.reqa_result_id:
                    raise DesktopDataError("DF448")
                reqa = {
                    "status": qa.status,
                    "qa_result_id": qa.qa_result_id,
                    "policy_id": qa.qa_policy_id,
                    "findings": [
                        {"validator_id": finding.validator_id, "severity": finding.severity, "detail_code": finding.detail_code}
                        for finding in qa.findings[:20]
                    ],
                }
        return {
            "candidate_id": candidate.candidate_id,
            "input_preview": _preview(candidate.input),
            "target_preview": _preview(candidate.target),
            "artifact_id": item.replacement_artifact_id,
            "artifact_hash": item.replacement_artifact_hash,
            "reqa": reqa,
            "accepted_artifact_id": item.accepted_artifact_id,
            "accepted_artifact_hash": item.accepted_artifact_hash,
        }

    def review_action(
        self,
        *,
        review_id: str,
        expected_version: str,
        action: str,
        input_value: str = "",
        reason_code: str = "",
    ) -> dict[str, Any]:
        try:
            version = int(expected_version)
        except (TypeError, ValueError):
            raise DesktopDataError("DF618") from None
        if version < 1 or action not in {"ACCEPT", "REJECT", "EDIT"}:
            raise DesktopDataError("DF618")
        if action == "EDIT" and len(input_value.encode("utf-8")) > 65536:
            raise DesktopDataError("DF618")
        if action == "REJECT" and reason_code and (len(reason_code) > 128 or " " in reason_code):
            raise DesktopDataError("DF618")
        state, store = self._open()
        try:
            repository = ReviewRepository(state)
            try:
                stored = repository.get_item(review_id)
            except Exception:  # noqa: BLE001 - a missing/stale row has one stable public diagnostic.
                raise DesktopDataError("DF434") from None
            if stored.version != version:
                raise DesktopDataError("DF436")
            if stored.state not in {"OPEN", "CLAIMED"}:
                raise DesktopDataError("DF435")
            coordinator = ReviewCoordinator(state, store, repository)
            candidate_artifact = self._verified_artifact(state, store, stored.candidate_artifact_id, stored.candidate_artifact_hash, "dataforge.training-candidate.ndjson", "DF438")
            qa_artifact = self._verified_artifact(state, store, stored.qa_artifact_id, stored.qa_artifact_hash, "dataforge.qa-result.ndjson", "DF438")
            selection_artifact = self._verified_artifact(state, store, stored.selection_artifact_id, stored.selection_artifact_hash, "dataforge.review-selection.ndjson", "DF438")
            candidate_parser = _candidate_parser_for_artifact(candidate_artifact, "DF438")
            with (
                _artifact_row_index(store, ArtifactRef(stored.candidate_artifact_id, stored.candidate_artifact_hash), candidate_parser) as candidates_index,
                _artifact_row_index(store, ArtifactRef(stored.qa_artifact_id, stored.qa_artifact_hash), _parse_qa) as qa_index,
                _artifact_row_index(store, ArtifactRef(stored.selection_artifact_id, stored.selection_artifact_hash), _parse_selection) as selection_index,
            ):
                candidate = candidates_index.get(stored.candidate_id)
                qa = qa_index.get(stored.candidate_id)
                selection_row = selection_index.get(stored.candidate_id)
            if candidate is None or qa is None or selection_row is None or qa.qa_result_id != stored.qa_result_id or selection_row.selection_id != stored.selection_id:
                raise DesktopDataError("DF438")
            candidates = TrainingCandidateArtifact(
                candidate_artifact,
                ArtifactRef(stored.candidate_artifact_id, stored.candidate_artifact_hash),
                int(candidate_artifact.metadata.get("candidate_count", candidates_index.count)),
                candidate.mode,
                candidate_artifact,
                None,
            )
            qa_count = int(qa_artifact.metadata.get("candidate_count", qa_artifact.metadata.get("candidate", qa_index.count)))
            qas = QAResultArtifact(
                qa_artifact,
                ArtifactRef(stored.qa_artifact_id, stored.qa_artifact_hash),
                qa_count,
                int(qa_artifact.metadata.get("accepted_count", qa_artifact.metadata.get("accepted", 0))),
                int(qa_artifact.metadata.get("rejected_count", qa_artifact.metadata.get("rejected", 0))),
                int(qa_artifact.metadata.get("suspicious_count", qa_artifact.metadata.get("suspicious", 0))),
            )
            selection = ReviewSelectionArtifact(
                selection_artifact,
                ArtifactRef(stored.selection_artifact_id, stored.selection_artifact_hash),
                int(selection_artifact.metadata.get("candidate_count", candidates.candidate_count)),
                int(selection_artifact.metadata.get("selection_count", selection_index.count)),
                str(selection_artifact.metadata.get("selection_policy_id", selection_row.selection_policy_id)),
            )
            package_ref = repository.package_for_selection(
                stored.selection_artifact_id, stored.selection_artifact_hash
            )
            if package_ref is None:
                package = coordinator.export_package(selection, candidates, qas, include_claimed=True)
            else:
                package = coordinator.load_package(package_ref.artifact_id)
                if package.ref.content_hash != package_ref.content_hash:
                    raise DesktopDataError("DF441")
            package_item = next(
                (row for row in coordinator.iter_package_items(package) if row.get("review_id") == review_id),
                None,
            )
            if package_item is None or package_item.get("expected_version") != version:
                raise DesktopDataError("DF444")
            edit_value = None
            if action == "EDIT":
                edit_value = {"input": input_value, "target": candidate.target}
            row = {
                "type": "decision",
                "package_ordinal": package_item["package_ordinal"],
                "review_id": review_id,
                "expected_version": version,
                "action": action,
                "edit_value": edit_value,
                "reason_codes": [reason_code] if reason_code else [],
            }
            payload = coordinator.manual.decision_file_payload(package.package_id, [row])
            decisions = coordinator.import_decision_file(package, payload)
            if len(decisions) != 1 or decisions[0].action.value != action:
                raise DesktopDataError("DF438")
            replacement_job_id = None
            if action == "EDIT":
                from dataforge_workbench.multiworker.service import MultiworkerService

                try:
                    workspace = self.state_db.parent.parent
                    with MultiworkerService(workspace, state_db=self.state_db, artifact_root=self.artifact_root) as service:
                        submitted = service.submit_review_replacements([review_id])
                        replacement_job_id = submitted["job_id"]
                    self.start_worker(replacement_job_id)
                except Exception:  # noqa: BLE001 - decision is durable; avoid leaking coordinator internals.
                    # The canonical decision is already durable. The caller must
                    # reload before offering another action; never replay blindly.
                    raise DesktopDataError("DF027") from None
            result = self.review_get(review_id=review_id)
            result["replacement_job_id"] = replacement_job_id
            return result
        except DesktopDataError:
            raise
        except Exception as exc:  # noqa: BLE001 - stable diagnostics, never raw backend exception text.
            code = getattr(exc, "diagnostic_code", None)
            if isinstance(code, str) and re.fullmatch(r"DF[0-9]{3}", code):
                raise DesktopDataError(code) from None
            raise DesktopDataError("DF449") from None
        finally:
            state.close()


def _read_bounded_line(stream: Any) -> bytes:
    raw = stream.readline(_MAX_RECORD_LINE_BYTES + 1)
    if len(raw) > _MAX_RECORD_LINE_BYTES or (raw and not raw.endswith(b"\n")):
        raise DesktopDataError("DF475")
    return raw
