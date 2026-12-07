from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import uuid
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.connectors import (
    ConnectionConfig,
    ConnectorError,
    ConnectorErrorKind,
    ConnectorRegistry,
    LocalMaterializer,
    MaterializeContext,
    MaterializedSource,
    SourceDescriptor,
    create_builtin_registry,
)
from dataforge_workbench.connectors.identity import compute_connection_id, compute_source_id
from dataforge_workbench.diagnostics.catalog import make_finding
from dataforge_workbench.domain.artifact import Artifact
from dataforge_workbench.domain.asset import SourceAsset
from dataforge_workbench.state import (
    RunLockBusyError,
    SourceHistoryConflictError,
    SQLiteSourceStateRepository,
    StateError,
    source_lock,
)
from dataforge_workbench.state.repository import utc_now

from .models import SourceIngestionResult


class SourceIngestionService:
    """Coordinates local source probing, reuse, publication, and history."""

    def __init__(
        self,
        *,
        state: SQLiteSourceStateRepository,
        store: ArtifactStore,
        registry: ConnectorRegistry | None = None,
        lock_root: Path | None = None,
        lock_timeout: float = 30.0,
    ) -> None:
        self.state = state
        self.store = store
        self.registry = registry or create_builtin_registry()
        store_root = getattr(store, "root", None)
        self.lock_root = Path(lock_root or (store_root / "locks" if store_root else Path.cwd() / "locks"))
        self.lock_timeout = lock_timeout
        self._diagnostics = ()

    @property
    def diagnostics(self):
        return self._diagnostics

    def ingest(self, connection: ConnectionConfig) -> tuple[SourceIngestionResult, ...]:
        try:
            registration = self.registry.resolve(connection.kind)
            indexer = registration.create_indexer()
            materializer = registration.create_materializer()
            descriptors = indexer.index(connection)
            results = [
                self.ingest_descriptor(
                    descriptor,
                    connection,
                    materializer=materializer,
                )
                for descriptor in descriptors
            ]
            self._diagnostics = tuple(getattr(indexer, "diagnostics", ()))
            return tuple(results)
        except ConnectorError:
            raise
        except Exception as exc:
            raise ConnectorError(
                ConnectorErrorKind.INTERNAL,
                "source connector operation failed",
                diagnostic_code="DF199",
            ) from exc

    def ingest_descriptor(
        self,
        descriptor: SourceDescriptor,
        connection: ConnectionConfig,
        *,
        materializer=None,
    ) -> SourceIngestionResult:
        if materializer is None:
            materializer = self.registry.resolve(connection.kind).create_materializer()
        try:
            with source_lock(
                self.lock_root,
                descriptor.source_id,
                timeout=self.lock_timeout,
            ):
                return self._ingest_locked(descriptor, connection, materializer)
        except ConnectorError:
            raise
        except RunLockBusyError as exc:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_LOCK_BUSY,
                "source advisory lock was busy",
                diagnostic_code="DF108",
            ) from exc
        except StateError as exc:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_STATE_INVALID,
                "source state operation failed",
                diagnostic_code="DF109",
            ) from exc
        except OSError as exc:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_LOCK_BUSY,
                "source advisory lock could not be acquired",
                diagnostic_code="DF108",
            ) from exc
        except Exception as exc:
            raise ConnectorError(
                ConnectorErrorKind.INTERNAL,
                "source ingestion failed",
                diagnostic_code="DF199",
            ) from exc

    def ingest_plugin_source(
        self,
        *,
        source_locator: str,
        plugin_id: str,
        plugin_version: str,
        plugin_source: str,
        plugin_revision: str,
        logical_suffix: str,
        staging_root: Path,
        probe: Callable[[], Mapping[str, object]] | None = None,
        acquire: Callable[[Path], Mapping[str, object]],
        extract: Callable[[Path, Path, Mapping[str, object]], Mapping[str, object]] | None = None,
    ) -> SourceIngestionResult:
        """Acquire and commit one plugin source under the existing M3 lock/history."""
        from dataforge_workbench.connectors.identity import compute_source_asset_id
        from dataforge_workbench.domain.artifact import ArtifactRef
        from dataforge_workbench.plugins.url import canonicalize_url

        try:
            canonical, connection_id, source_id = _plugin_source_identity(
                source_locator, plugin_id
            )
            if logical_suffix not in {".txt", ".md", ".html"}:
                raise ValueError
            staging_root = Path(staging_root)
            if staging_root.is_symlink():
                raise ValueError
            staging_root.mkdir(parents=True, exist_ok=True, mode=0o700)
            with (
                source_lock(self.lock_root, source_id, timeout=self.lock_timeout),
                tempfile.TemporaryDirectory(prefix="source-", dir=staging_root) as raw_dir,
            ):
                    stage = Path(raw_dir)
                    response_path = stage / "response.bin"
                    if probe is not None and not isinstance(probe(), Mapping):
                        raise ValueError("plugin probe metadata is invalid")
                    acquired = dict(acquire(response_path))
                    raw_hash, raw_size = _hash_regular_file(response_path, 32 * 1024 * 1024)
                    content_type = _safe_header(acquired.get("content_type"), 128).lower()
                    final_url = _safe_header(acquired.get("final_url"), 4096)
                    status = acquired.get("status")
                    declared_size = acquired.get("size_bytes")
                    if (
                        acquired.get("content_sha256") != raw_hash
                        or isinstance(status, bool)
                        or not isinstance(status, int)
                        or status != 200
                        or not final_url
                        or canonicalize_url(final_url) != final_url
                        or isinstance(declared_size, bool)
                        or not isinstance(declared_size, int)
                        or declared_size != raw_size
                        or content_type not in {
                            "text/plain", "text/markdown", "text/x-markdown",
                            "text/html", "application/octet-stream",
                        }
                    ):
                        raise ValueError("plugin response hash does not match staged bytes")
                    artifact_path = response_path
                    artifact_suffix = logical_suffix
                    artifact_media_type = content_type
                    operation = "acquire"
                    extraction: Mapping[str, object] = {}
                    if extract is not None:
                        extracted_path = stage / "extracted.md"
                        extraction = extract(response_path, extracted_path, acquired)
                        if not isinstance(extraction, Mapping):
                            raise ValueError("plugin extraction metadata is invalid")
                        extracted_suffix = extraction.get("logical_suffix")
                        if extracted_suffix not in {".txt", ".md"}:
                            raise ValueError("plugin extraction suffix is invalid")
                        artifact_path = extracted_path
                        artifact_suffix = extracted_suffix
                        artifact_media_type = (
                            "text/plain; charset=utf-8"
                            if extracted_suffix == ".txt"
                            else "text/markdown; charset=utf-8"
                        )
                        operation = "extract"
                    content_hash, size_bytes = _hash_regular_file(
                        artifact_path, 32 * 1024 * 1024
                    )
                    if extract is not None and (
                        extraction.get("content_sha256") != content_hash
                        or isinstance(extraction.get("size_bytes"), bool)
                        or not isinstance(extraction.get("size_bytes"), int)
                        or extraction.get("size_bytes") != size_bytes
                        or isinstance(extraction.get("block_count"), bool)
                        or not isinstance(extraction.get("block_count"), int)
                        or extraction["block_count"] < 0
                    ):
                        raise ValueError("plugin extraction output does not match staged bytes")
                    source_asset_id = compute_source_asset_id(
                        source_id=source_id,
                        source_version=None,
                        content_hash=content_hash,
                    )
                    history = self.state.source_materialization_rows(
                        source_asset_id=source_asset_id
                    )
                    if history and self._artifact_is_valid(history[0]):
                        row = history[0]
                        asset = SourceAsset(
                            id=row.source_asset_id,
                            kind=row.connector_kind,
                            source_locator=row.source_locator,
                            source_version=row.source_version,
                            content_hash=row.content_hash,
                            metadata=dict(row.metadata),
                            provenance=row.provenance,
                        )
                        return SourceIngestionResult(
                            materialized=MaterializedSource(
                                asset=asset,
                                artifact=ArtifactRef(row.artifact_id, row.content_hash),
                            ),
                            materialization_id=row.materialization_id,
                            reused=True,
                        )

                    generation = self.state.latest_generation(source_asset_id) + 1
                    writer = self.store.put_temp()
                    copied_hash = hashlib.sha256()
                    copied_size = 0
                    try:
                        with artifact_path.open("rb") as stream:
                            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                                writer.write(chunk)
                                copied_hash.update(chunk)
                                copied_size += len(chunk)
                        writer.close()
                        if (
                            f"sha256:{copied_hash.hexdigest()}" != content_hash
                            or copied_size != size_bytes
                        ):
                            raise ValueError("staged source changed during publication")
                        artifact_id = f"source-artifact:{uuid.uuid4().hex}"
                        artifact_ref = self.store.publish_atomic(
                            writer, artifact_id=artifact_id
                        )
                    except Exception:
                        _cleanup_artifact_writer(writer)
                        raise

                    materialization_id = _materialization_id(
                        source_asset_id, artifact_ref.artifact_id, generation
                    )
                    acquired_at = utc_now()
                    etag = _safe_header(acquired.get("etag"), 512)
                    last_modified = _safe_header(acquired.get("last_modified"), 128)
                    response_content_length = _safe_header(acquired.get("content_length"), 32)
                    config_fingerprint = "sha256:" + hashlib.sha256(
                        json.dumps(
                            {
                                "plugin_id": plugin_id,
                                "plugin_version": plugin_version,
                                "operation": operation,
                                "policy": "url-text-v1",
                            },
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                    ).hexdigest()
                    provenance = {
                        "schema": "dataforge.plugin.provenance.v1",
                        "plugin_id": plugin_id,
                        "plugin_version": plugin_version,
                        "source": plugin_source,
                        "revision": plugin_revision,
                        "operation": operation,
                        "original_url": canonical,
                        "acquired_at": acquired_at,
                        "response_content_type": content_type,
                        "original_response_sha256": raw_hash,
                        "configuration_fingerprint": config_fingerprint,
                        "materialization_id": materialization_id,
                    }
                    metadata = {
                        "logical_suffix": artifact_suffix,
                        "response_content_type": content_type,
                        "response_final_url": final_url,
                        "response_status": status,
                        "response_content_length": response_content_length,
                        "response_etag": etag,
                        "response_last_modified": last_modified,
                        "plugin_id": plugin_id,
                        "plugin_version": plugin_version,
                        "extraction_block_count": extraction.get("block_count", 0),
                        "extraction_content_sha256": extraction.get("content_sha256", ""),
                    }
                    artifact = Artifact(
                        artifact_id=artifact_ref.artifact_id,
                        content_hash=content_hash,
                        size_bytes=size_bytes,
                        media_type=artifact_media_type,
                        source_asset_id=source_asset_id,
                        metadata={
                            "source_id": source_id,
                            "source_version": None,
                            "source_asset_id": source_asset_id,
                        },
                        provenance={
                            "connector_kind": "plugin",
                            "connection_id": connection_id,
                            "source_id": source_id,
                            "source_locator": canonical,
                            "materialization_id": materialization_id,
                            "contract": "m3-plugin-v1",
                            "plugin": provenance,
                        },
                    )
                    asset = SourceAsset(
                        id=source_asset_id,
                        kind="plugin",
                        source_locator=canonical,
                        source_version=None,
                        content_hash=content_hash,
                        metadata=metadata,
                        provenance=provenance,
                    )
                    self.state.commit_materialization(
                        artifact=artifact,
                        materialization_id=materialization_id,
                        connector_kind="plugin",
                        connection_id=connection_id,
                        source_id=source_id,
                        source_locator=canonical,
                        source_version=None,
                        content_hash=content_hash,
                        source_asset_id=source_asset_id,
                        generation=generation,
                        metadata=dict(asset.metadata),
                        provenance=dict(asset.provenance),
                        materialized_at=acquired_at,
                    )
                    return SourceIngestionResult(
                        materialized=MaterializedSource(asset=asset, artifact=artifact_ref),
                        materialization_id=materialization_id,
                        reused=False,
                    )
        except ConnectorError:
            raise
        except RunLockBusyError as exc:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_LOCK_BUSY,
                "source advisory lock was busy",
                diagnostic_code="DF108",
            ) from exc
        except SourceHistoryConflictError as exc:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_HISTORY_CONFLICT,
                "source history identity conflicts with immutable state",
                diagnostic_code="DF107",
            ) from exc
        except StateError as exc:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_STATE_INVALID,
                "source state operation failed",
                diagnostic_code="DF109",
            ) from exc
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ConnectorError(
                ConnectorErrorKind.MATERIALIZATION_FAILED,
                "plugin source could not be materialized",
                diagnostic_code="DF106",
            ) from exc

    def inspect_plugin_source(
        self,
        *,
        source_locator: str,
        plugin_id: str,
        inspect: Callable[[str], Mapping[str, object]],
    ) -> Mapping[str, object]:
        """Run one explicitly requested plugin probe under the M3 source lock."""
        from dataforge_workbench.plugins.models import PluginError

        try:
            canonical, _connection_id, source_id = _plugin_source_identity(
                source_locator, plugin_id
            )
            with source_lock(self.lock_root, source_id, timeout=self.lock_timeout):
                result = inspect(canonical)
                if not isinstance(result, Mapping):
                    raise TypeError("plugin inspection metadata must be an object")
                return result
        except ConnectorError:
            raise
        except RunLockBusyError as exc:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_LOCK_BUSY,
                "source advisory lock was busy",
                diagnostic_code="DF108",
            ) from exc
        except OSError as exc:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_LOCK_BUSY,
                "source advisory lock could not be acquired",
                diagnostic_code="DF108",
            ) from exc
        except PluginError:
            raise
        except (ValueError, TypeError, KeyError) as exc:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_UNSUPPORTED,
                "plugin source could not be inspected",
                diagnostic_code="DF103",
            ) from exc
        except Exception as exc:
            raise ConnectorError(
                ConnectorErrorKind.INTERNAL,
                "plugin source inspection failed",
                diagnostic_code="DF199",
            ) from exc

    def _ingest_locked(
        self,
        descriptor: SourceDescriptor,
        connection: ConnectionConfig,
        materializer,
    ) -> SourceIngestionResult:
        if not isinstance(materializer, LocalMaterializer):
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_UNSUPPORTED,
                "M3 source ingestion requires the local materializer",
                diagnostic_code="DF103",
            )
        probe = materializer.probe(descriptor, connection)
        source_asset_id = _asset_id(descriptor, probe.content_hash, probe.source_version)
        history = self.state.source_materialization_rows(source_asset_id=source_asset_id)
        if history and self._artifact_is_valid(history[0]):
            row = history[0]
            asset = SourceAsset(
                id=row.source_asset_id,
                kind=row.connector_kind,
                source_locator=row.source_locator,
                source_version=row.source_version,
                content_hash=row.content_hash,
                metadata=_metadata_with_descriptor_suffix(row.metadata, descriptor),
                provenance=row.provenance,
            )
            return SourceIngestionResult(
                materialized=MaterializedSource(
                    asset=asset,
                    artifact=_artifact_ref(row.artifact_id, row.content_hash),
                ),
                materialization_id=row.materialization_id,
                reused=True,
            )

        diagnostics = self._version_mismatch_findings(descriptor, probe.content_hash)
        generation = self.state.latest_generation(source_asset_id) + 1
        materialized = materializer.materialize(
            replace(
                descriptor,
                source_version=probe.source_version,
                content_hash=probe.content_hash,
            ),
            MaterializeContext(
                store=self.store,
                connection=connection,
            ),
        )
        materialization_id = _materialization_id(
            materialized.asset.id,
            materialized.artifact.artifact_id,
            generation,
        )
        asset = replace(
            materialized.asset,
            metadata=_metadata_with_descriptor_suffix(
                materialized.asset.metadata, descriptor
            ),
            provenance={
                **dict(materialized.asset.provenance),
                "materialization_id": materialization_id,
            },
        )
        artifact = Artifact(
            artifact_id=materialized.artifact.artifact_id,
            content_hash=materialized.artifact.content_hash,
            size_bytes=self.store.stat(materialized.artifact).size_bytes,
            media_type="application/octet-stream",
            source_asset_id=asset.id,
            metadata={
                "source_id": descriptor.source_id,
                "source_version": probe.source_version,
                "source_asset_id": asset.id,
            },
            provenance={
                "connector_kind": "local",
                "connection_id": str(descriptor.metadata.get("connection_id", "")),
                "source_id": descriptor.source_id,
                "source_version": probe.source_version,
                "source_locator": descriptor.locator,
                "materialization_id": materialization_id,
                "contract": "m3-local-v1",
            },
        )
        try:
            self.state.commit_materialization(
                artifact=artifact,
                materialization_id=materialization_id,
                connector_kind="local",
                connection_id=str(descriptor.metadata.get("connection_id", "")),
                source_id=descriptor.source_id,
                source_locator=descriptor.locator,
                source_version=probe.source_version,
                content_hash=probe.content_hash,
                source_asset_id=asset.id,
                generation=generation,
                metadata=dict(asset.metadata),
                provenance=dict(asset.provenance),
                materialized_at=utc_now(),
            )
        except SourceHistoryConflictError as exc:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_HISTORY_CONFLICT,
                "source history identity conflicts with immutable state",
                diagnostic_code="DF107",
            ) from exc
        except StateError as exc:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_STATE_INVALID,
                "source history could not be committed",
                diagnostic_code="DF109",
            ) from exc
        return SourceIngestionResult(
            materialized=MaterializedSource(asset=asset, artifact=materialized.artifact),
            materialization_id=materialization_id,
            reused=False,
            diagnostics=diagnostics,
        )

    def _artifact_is_valid(self, row) -> bool:
        try:
            artifact = self.state.get_artifact(row.artifact_id)
            if artifact.content_hash != row.content_hash:
                return False
            if not self.store.exists(row_ref := _artifact_ref(row.artifact_id, row.content_hash)):
                return False
            if self.store.stat(row_ref).size_bytes != artifact.size_bytes:
                return False
            return self.store.hash(row_ref) == row.content_hash
        except (OSError, StateError, ValueError, TypeError):
            return False

    def _version_mismatch_findings(self, descriptor: SourceDescriptor, content_hash: str):
        if descriptor.source_version is None:
            return ()
        rows = self.state.source_materialization_rows(source_id=descriptor.source_id)
        if any(
            row.source_version == descriptor.source_version
            and row.content_hash != content_hash
            for row in rows
        ):
            return (
                make_finding(
                    "DF112",
                    evidence={"source_id": descriptor.source_id},
                ),
            )
        return ()


def _asset_id(descriptor: SourceDescriptor, content_hash: str, source_version: str) -> str:
    from dataforge_workbench.connectors.identity import compute_source_asset_id

    return compute_source_asset_id(
        source_id=descriptor.source_id,
        source_version=source_version,
        content_hash=content_hash,
    )


def _plugin_source_identity(source_locator: str, plugin_id: str) -> tuple[str, str, str]:
    from dataforge_workbench.plugins.url import canonicalize_url

    canonical = canonicalize_url(source_locator)
    if canonical != source_locator or not isinstance(plugin_id, str) or not plugin_id:
        raise ValueError("plugin source identity is invalid")
    connection_id = compute_connection_id(
        kind="plugin", endpoint_identity=canonical, namespace=plugin_id
    )
    source_id = compute_source_id(
        connector_kind="plugin",
        connection_identity={"kind": "plugin", "endpoint": canonical, "plugin_id": plugin_id},
        connection_id=connection_id,
        provider_item_key=canonical,
    )
    return canonical, connection_id, source_id


def _metadata_with_descriptor_suffix(
    metadata: Mapping[str, Any], descriptor: SourceDescriptor
) -> dict[str, Any]:
    result = dict(metadata)
    suffix = descriptor.metadata.get("logical_suffix")
    if not result.get("logical_suffix") and isinstance(suffix, str):
        normalized = suffix.lower()
        if normalized:
            result["logical_suffix"] = normalized
    filename = descriptor.metadata.get("original_filename")
    if not result.get("original_filename") and isinstance(filename, str) and filename:
        result["original_filename"] = filename
    return result


def _materialization_id(source_asset_id: str, artifact_id: str, generation: int) -> str:
    from dataforge_workbench.connectors.identity import compute_materialization_id

    return compute_materialization_id(
        source_asset_id=source_asset_id,
        artifact_id=artifact_id,
        generation=generation,
    )


def _artifact_ref(artifact_id: str, content_hash: str):
    from dataforge_workbench.domain.artifact import ArtifactRef

    return ArtifactRef(artifact_id=artifact_id, content_hash=content_hash)


def _hash_regular_file(path: Path, max_bytes: int) -> tuple[str, int]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        raise ValueError("staged plugin file is unavailable") from None
    digest = hashlib.sha256()
    size = 0
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("staged plugin file is not regular")
        if info.st_size > max_bytes:
            raise ValueError("staged plugin file exceeds its size bound")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError("staged plugin file exceeds its size bound")
                digest.update(chunk)
        if size != info.st_size:
            raise ValueError("staged plugin file changed while reading")
    finally:
        os.close(descriptor)
    return f"sha256:{digest.hexdigest()}", size


def _safe_header(value: object, maximum: int) -> str:
    if value is None:
        return ""
    if (
        not isinstance(value, str)
        or len(value) > maximum
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise ValueError("response metadata is invalid")
    return value


def _cleanup_artifact_writer(writer) -> None:
    try:
        writer.close()
    except Exception:  # noqa: BLE001, S110 - preserve the original publication failure.
        pass
    path = getattr(writer, "path", None)
    if isinstance(path, Path):
        path.unlink(missing_ok=True)
