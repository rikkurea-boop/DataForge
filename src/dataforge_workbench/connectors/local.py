from __future__ import annotations

import errno
import hashlib
import heapq
import os
import stat
import unicodedata
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from urllib.parse import unquote_to_bytes

from dataforge_workbench.domain.artifact import ArtifactRef
from dataforge_workbench.domain.asset import SourceAsset

from .base import (
    ConnectionConfig,
    Indexer,
    MaterializeContext,
    MaterializedSource,
    Materializer,
    SourceDescriptor,
)
from .errors import ConnectorError, ConnectorErrorKind
from .identity import (
    compute_connection_id,
    compute_local_source_version,
    compute_source_asset_id,
    compute_source_id,
    safe_local_locator,
)


@dataclass(frozen=True)
class LocalContentProbe:
    source_version: str
    content_hash: str
    size_bytes: int
    modified_at: datetime


def normalize_local_connection(connection: ConnectionConfig) -> tuple[ConnectionConfig, Path, str, bool]:
    if connection.kind != "local":
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_UNSUPPORTED,
            "local connector received an unsupported connection kind",
            diagnostic_code="DF103",
        )
    unknown_options = set(connection.options) - {"recursive"}
    if unknown_options:
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_UNSUPPORTED,
            "local connection contains unsupported options",
            diagnostic_code="DF103",
        )
    recursive = connection.options.get("recursive", True)
    if not isinstance(recursive, bool):
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_UNSUPPORTED,
            "local recursive option must be boolean",
            diagnostic_code="DF103",
        )
    lexical = Path(connection.endpoint).expanduser().absolute()
    try:
        lexical_stat = lexical.lstat()
    except OSError:
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_NOT_FOUND,
            "local source endpoint was not found",
            diagnostic_code="DF102",
        ) from None
    if stat.S_ISLNK(lexical_stat.st_mode):
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_UNSUPPORTED,
            "local source endpoint must not be a symbolic link",
            diagnostic_code="DF103",
        )
    endpoint = lexical.resolve(strict=True)
    try:
        endpoint_stat = endpoint.lstat()
    except OSError:
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_NOT_FOUND,
            "local source endpoint was not found",
            diagnostic_code="DF102",
        ) from None
    if not (stat.S_ISREG(endpoint_stat.st_mode) or stat.S_ISDIR(endpoint_stat.st_mode)):
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_UNSUPPORTED,
            "local source endpoint is not a regular file or directory",
            diagnostic_code="DF103",
        )
    connection_id = compute_connection_id(
        kind="local",
        endpoint_identity=str(endpoint),
        namespace=connection.namespace,
    )
    normalized = ConnectionConfig(
        kind="local",
        endpoint=str(endpoint),
        namespace=connection.namespace,
        options={"recursive": recursive},
        access=connection.access,
    )
    return normalized, endpoint, connection_id, recursive


class LocalIndexer(Indexer):
    """Discovery-only indexer for regular local files."""

    def __init__(self) -> None:
        self._diagnostics = []

    @property
    def diagnostics(self) -> tuple[object, ...]:
        return tuple(self._diagnostics)

    def index(self, connection: ConnectionConfig) -> Iterator[SourceDescriptor]:
        self._diagnostics.clear()
        normalized, endpoint, connection_id, recursive = normalize_local_connection(connection)
        endpoint_stat = endpoint.lstat()
        if stat.S_ISREG(endpoint_stat.st_mode):
            yield self._descriptor(normalized, endpoint, connection_id, ".", endpoint_stat)
            return
        yield from self._index_directory(
            normalized,
            endpoint,
            connection_id,
            recursive=recursive,
            prefix="",
        )

    def _index_directory(
        self,
        connection: ConnectionConfig,
        directory: Path,
        connection_id: str,
        *,
        recursive: bool,
        prefix: str,
    ) -> Iterator[SourceDescriptor]:
        pending: list[tuple[str, int, os.DirEntry[str]]] = []
        sequence = count()

        def enqueue(path: Path, path_prefix: str) -> None:
            try:
                entries = list(os.scandir(path))
            except OSError:
                raise ConnectorError(
                    ConnectorErrorKind.SOURCE_NOT_FOUND,
                    "local source directory could not be enumerated",
                    diagnostic_code="DF102",
                ) from None
            seen: set[str] = set()
            for entry in entries:
                logical = _normalize_relative_path(f"{path_prefix}{entry.name}")
                if logical in seen:
                    raise ConnectorError(
                        ConnectorErrorKind.SOURCE_IDENTITY_COLLISION,
                        "local source entries collide after path normalization",
                        diagnostic_code="DF110",
                    )
                seen.add(logical)
                heapq.heappush(pending, (logical, next(sequence), entry))

        enqueue(directory, prefix)
        while pending:
            logical, _sequence, entry = heapq.heappop(pending)
            try:
                entry_stat = entry.stat(follow_symlinks=False)
            except OSError:
                self._record_skipped(logical, "unreadable")
                continue
            mode = entry_stat.st_mode
            if stat.S_ISLNK(mode):
                self._record_skipped(logical, "symbolic_link")
            elif stat.S_ISREG(mode):
                yield self._descriptor(connection, Path(entry.path), connection_id, logical, entry_stat)
            elif stat.S_ISDIR(mode):
                if recursive:
                    enqueue(Path(entry.path), f"{logical}/")
            else:
                self._record_skipped(logical, "special")

    def _record_skipped(self, logical: str, entry_type: str) -> None:
        from dataforge_workbench.diagnostics.catalog import make_finding

        self._diagnostics.append(
            make_finding(
                "DF104",
                evidence={"logical_path": logical, "entry_type": entry_type},
            )
        )

    @staticmethod
    def _descriptor(
        connection: ConnectionConfig,
        path: Path,
        connection_id: str,
        logical: str,
        entry_stat: os.stat_result,
    ) -> SourceDescriptor:
        source_id = compute_source_id(
            connector_kind="local",
            connection_identity={"connection_id": connection_id},
            connection_id=connection_id,
            provider_item_key=logical,
        )
        source_version = compute_local_source_version(
            size_bytes=entry_stat.st_size,
            mtime_ns=entry_stat.st_mtime_ns,
        )
        return SourceDescriptor(
            source_id=source_id,
            kind="local",
            locator=safe_local_locator(connection_id, logical),
            source_version=source_version,
            metadata={
                "connection_id": connection_id,
                "provider_item_key": logical,
                "filesystem_relative_path": (
                    path.relative_to(connection.endpoint).as_posix() if logical != "." else "."
                ),
                "size_bytes": entry_stat.st_size,
                "modified_at": datetime.fromtimestamp(entry_stat.st_mtime, UTC).isoformat(),
                **({"original_filename": path.name} if logical == "." else {}),
                "logical_suffix": (
                    Path(logical).suffix if logical != "." else path.suffix
                ),
            },
        )


class LocalMaterializer(Materializer):
    """One-descriptor opaque-byte materializer for the local connector."""

    def probe(
        self, descriptor: SourceDescriptor, connection: ConnectionConfig
    ) -> LocalContentProbe:
        normalized, path, connection_id, _recursive = normalize_local_connection(connection)
        root, parts = self._resolve_descriptor(normalized, path, connection_id, descriptor)
        return _probe_file(root, parts, descriptor.source_version, descriptor.content_hash)

    def materialize(
        self,
        descriptor: SourceDescriptor,
        ctx: MaterializeContext,
    ) -> MaterializedSource:
        normalized, root, connection_id, _recursive = normalize_local_connection(ctx.connection)
        resolved_root, parts = self._resolve_descriptor(normalized, root, connection_id, descriptor)
        temp = None
        try:
            probe, temp = _copy_and_validate(resolved_root, parts, descriptor, ctx)
            artifact_id = f"source-artifact:{uuid.uuid4().hex}"
            artifact = ctx.store.publish_atomic(temp, artifact_id=artifact_id)
            if not ctx.store.exists(artifact):
                raise ConnectorError(
                    ConnectorErrorKind.SOURCE_ARTIFACT_INVALID,
                    "published source Artifact could not be observed",
                    diagnostic_code="DF106",
                )
            if ctx.store.stat(artifact).size_bytes != probe.size_bytes:
                raise ConnectorError(
                    ConnectorErrorKind.SOURCE_ARTIFACT_INVALID,
                    "published source Artifact size is invalid",
                    diagnostic_code="DF106",
                )
            if ctx.store.hash(artifact) != probe.content_hash:
                raise ConnectorError(
                    ConnectorErrorKind.SOURCE_ARTIFACT_INVALID,
                    "published source Artifact hash is invalid",
                    diagnostic_code="DF106",
                )
        except ConnectorError:
            _cleanup_temp(temp)
            raise
        except (OSError, RuntimeError, TypeError, ValueError):
            _cleanup_temp(temp)
            raise ConnectorError(
                ConnectorErrorKind.MATERIALIZATION_FAILED,
                "local source materialization failed",
                diagnostic_code="DF111",
            ) from None

        asset_id = compute_source_asset_id(
            source_id=descriptor.source_id,
            source_version=probe.source_version,
            content_hash=probe.content_hash,
        )
        provenance = {
            "connector_kind": "local",
            "connection_id": connection_id,
            "source_id": descriptor.source_id,
            "artifact_id": artifact.artifact_id,
            "contract": "m3-local-v1",
        }
        metadata = {
            "size_bytes": probe.size_bytes,
            "modified_at": probe.modified_at.isoformat(),
            "logical_suffix": Path(_logical_path(descriptor.locator, connection_id)).suffix,
        }
        asset = SourceAsset(
            id=asset_id,
            kind="local",
            source_locator=descriptor.locator,
            source_version=probe.source_version,
            content_hash=probe.content_hash,
            metadata=metadata,
            provenance=provenance,
        )
        return MaterializedSource(
            asset=asset,
            artifact=ArtifactRef(
                artifact_id=artifact.artifact_id,
                content_hash=artifact.content_hash,
            ),
        )

    @staticmethod
    def _resolve_descriptor(
        connection: ConnectionConfig,
        root: Path,
        connection_id: str,
        descriptor: SourceDescriptor,
    ) -> tuple[Path, tuple[str, ...]]:
        if descriptor.kind != "local":
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_UNSUPPORTED,
                "local materializer received an unsupported descriptor kind",
                diagnostic_code="DF103",
            )
        logical = _logical_path(descriptor.locator, connection_id)
        filesystem_path = descriptor.metadata.get("filesystem_relative_path", logical)
        if not isinstance(filesystem_path, str) or _normalize_relative_path(filesystem_path) != logical:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_STATE_INVALID,
                "local source filesystem path does not match its identity",
                diagnostic_code="DF109",
            )
        if logical == ".":
            candidate = root
        else:
            relative = Path(filesystem_path)
            if relative.is_absolute() or ".." in relative.parts:
                raise ConnectorError(
                    ConnectorErrorKind.SOURCE_UNSUPPORTED,
                    "local source locator escapes its configured root",
                    diagnostic_code="DF103",
                )
            candidate = root.joinpath(*relative.parts)
        if connection.endpoint != str(root):
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_UNSUPPORTED,
                "local connection normalization is inconsistent",
                diagnostic_code="DF103",
            )
        try:
            candidate_relative = candidate.relative_to(root)
        except ValueError:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_UNSUPPORTED,
                "local source locator escapes its configured root",
                diagnostic_code="DF103",
            ) from None
        current = root
        for part in candidate_relative.parts:
            current = current / part
            try:
                current_stat = current.lstat()
            except OSError:
                raise ConnectorError(
                    ConnectorErrorKind.SOURCE_NOT_FOUND,
                    "local source file was not found",
                    diagnostic_code="DF102",
                ) from None
            if stat.S_ISLNK(current_stat.st_mode):
                raise ConnectorError(
                    ConnectorErrorKind.SOURCE_UNSUPPORTED,
                    "local source path contains a symbolic link",
                    diagnostic_code="DF103",
                )
        try:
            final_stat = candidate.lstat()
        except OSError:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_NOT_FOUND,
                "local source file was not found",
                diagnostic_code="DF102",
            ) from None
        if not stat.S_ISREG(final_stat.st_mode):
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_UNSUPPORTED,
                "local materialization target is not a regular file",
                diagnostic_code="DF103",
            )
        expected_source_id = compute_source_id(
            connector_kind="local",
            connection_identity={"connection_id": connection_id},
            connection_id=connection_id,
            provider_item_key=logical,
        )
        if descriptor.source_id != expected_source_id:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_STATE_INVALID,
                "local source descriptor identity is invalid",
                diagnostic_code="DF109",
            )
        return root, candidate_relative.parts


def _normalize_relative_path(value: str) -> str:
    return unicodedata.normalize("NFC", value.replace(os.sep, "/"))


def _logical_path(locator: str, connection_id: str) -> str:
    prefix = f"local://{connection_id}/"
    if not locator.startswith(prefix):
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_STATE_INVALID,
            "local source locator is invalid",
            diagnostic_code="DF109",
        )
    encoded_path = locator[len(prefix) :]
    if encoded_path == ".":
        return "."
    encoded_segments = encoded_path.split("/")
    if not encoded_segments or any(segment == "" for segment in encoded_segments):
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_STATE_INVALID,
            "local source locator is invalid",
            diagnostic_code="DF109",
        )
    segments: list[str] = []
    for encoded_segment in encoded_segments:
        try:
            segment = unquote_to_bytes(encoded_segment).decode("utf-8")
        except UnicodeDecodeError:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_STATE_INVALID,
                "local source locator encoding is invalid",
                diagnostic_code="DF109",
            ) from None
        segment = unicodedata.normalize("NFC", segment)
        if (
            not segment
            or segment in {".", ".."}
            or "/" in segment
            or "\x00" in segment
        ):
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_STATE_INVALID,
                "local source locator introduces traversal or a separator",
                diagnostic_code="DF109",
            )
        segments.append(segment)
    return "/".join(segments)


def _probe_file(
    root: Path,
    parts: tuple[str, ...],
    expected_version: str | None,
    expected_hash: str | None,
) -> LocalContentProbe:
    before, after, content_hash, size = _read_source(root, parts)
    if _stat_fingerprint(before) != _stat_fingerprint(after):
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_CHANGED,
            "local source changed during content probe",
            diagnostic_code="DF105",
        )
    source_version = compute_local_source_version(
        size_bytes=before.st_size,
        mtime_ns=before.st_mtime_ns,
    )
    if expected_version is not None and source_version != expected_version:
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_CHANGED,
            "local source version changed since indexing",
            diagnostic_code="DF105",
        )
    if expected_hash is not None and expected_hash != content_hash:
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_CHANGED,
            "local source content changed since indexing",
            diagnostic_code="DF105",
        )
    return LocalContentProbe(
        source_version=source_version,
        content_hash=content_hash,
        size_bytes=size,
        modified_at=datetime.fromtimestamp(before.st_mtime, UTC),
    )


def _copy_and_validate(
    root: Path,
    parts: tuple[str, ...],
    descriptor: SourceDescriptor,
    ctx: MaterializeContext,
):
    temp = ctx.store.put_temp()
    try:
        before, after, content_hash, size = _read_source(root, parts, writer=temp.write)
        temp.close()
    except ConnectorError:
        _cleanup_temp(temp)
        raise
    except (OSError, ValueError):
        _cleanup_temp(temp)
        raise ConnectorError(
            ConnectorErrorKind.MATERIALIZATION_FAILED,
            "local source bytes could not be materialized",
            diagnostic_code="DF111",
        ) from None
    source_version = compute_local_source_version(
        size_bytes=before.st_size,
        mtime_ns=before.st_mtime_ns,
    )
    if descriptor.source_version is not None and descriptor.source_version != source_version:
        _cleanup_temp(temp)
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_CHANGED,
            "local source version changed before materialization",
            diagnostic_code="DF105",
        )
    if _stat_fingerprint(before) != _stat_fingerprint(after):
        _cleanup_temp(temp)
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_CHANGED,
            "local source changed during materialization",
            diagnostic_code="DF105",
        )
    if descriptor.content_hash is not None and descriptor.content_hash != content_hash:
        _cleanup_temp(temp)
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_CHANGED,
            "materialized bytes do not match indexed content",
            diagnostic_code="DF105",
        )
    return (
        LocalContentProbe(
            source_version=source_version,
            content_hash=content_hash,
            size_bytes=size,
            modified_at=datetime.fromtimestamp(before.st_mtime, UTC),
        ),
        temp,
    )


def _read_source(
    root: Path,
    parts: tuple[str, ...],
    *,
    writer=None,
) -> tuple[os.stat_result, os.stat_result, str, int]:
    fd = _open_source_fd(root, parts)
    stream = None
    try:
        stream = os.fdopen(fd, "rb", closefd=True)
        fd = None
        before = os.fstat(stream.fileno())
        digest = hashlib.sha256()
        size = 0
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
            if writer is not None and writer(chunk) != len(chunk):
                raise OSError("temporary Artifact write was incomplete")
        after = os.fstat(stream.fileno())
        return before, after, f"sha256:{digest.hexdigest()}", size
    except ConnectorError:
        raise
    except (OSError, ValueError):
        raise ConnectorError(
            ConnectorErrorKind.MATERIALIZATION_FAILED,
            "local source bytes could not be read",
            diagnostic_code="DF111",
        ) from None
    finally:
        if stream is not None:
            stream.close()
        elif fd is not None:
            os.close(fd)


def _reject_symlink_or_junction(path: Path, st: os.stat_result) -> None:
    if stat.S_ISLNK(st.st_mode) or (
        hasattr(os.path, "isjunction") and os.path.isjunction(path)
    ):
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_UNSUPPORTED,
            "local source path contains a symbolic link",
            diagnostic_code="DF103",
        )


def _open_source_fd_nonposix(root: Path, parts: tuple[str, ...]) -> int:
    try:
        current = root
        current_stat = current.lstat()
        _reject_symlink_or_junction(current, current_stat)
        if parts and not stat.S_ISDIR(current_stat.st_mode):
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_NOT_FOUND,
                "local source file was not found",
                diagnostic_code="DF102",
            )
        for index, part in enumerate(parts):
            current = current / part
            current_stat = current.lstat()
            _reject_symlink_or_junction(current, current_stat)
            if index < len(parts) - 1 and not stat.S_ISDIR(current_stat.st_mode):
                raise ConnectorError(
                    ConnectorErrorKind.SOURCE_NOT_FOUND,
                    "local source file was not found",
                    diagnostic_code="DF102",
                )
    except ConnectorError:
        raise
    except OSError as exc:
        if exc.errno in {errno.ENOENT, errno.ENOTDIR}:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_NOT_FOUND,
                "local source file was not found",
                diagnostic_code="DF102",
            ) from None
        raise ConnectorError(
            ConnectorErrorKind.MATERIALIZATION_FAILED,
            "local source file could not be opened safely",
            diagnostic_code="DF111",
        ) from None

    if not stat.S_ISREG(current_stat.st_mode):
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_UNSUPPORTED,
            "local source target is not a regular file",
            diagnostic_code="DF103",
        )
    try:
        source_fd = os.open(current, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    except OSError as exc:
        if exc.errno in {errno.ENOENT, errno.ENOTDIR}:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_NOT_FOUND,
                "local source file was not found",
                diagnostic_code="DF102",
            ) from None
        raise ConnectorError(
            ConnectorErrorKind.MATERIALIZATION_FAILED,
            "local source file could not be opened safely",
            diagnostic_code="DF111",
        ) from None
    try:
        opened = os.fstat(source_fd)
        rechecked = current.lstat()
    except OSError:
        os.close(source_fd)
        raise ConnectorError(
            ConnectorErrorKind.MATERIALIZATION_FAILED,
            "local source file could not be inspected safely",
            diagnostic_code="DF111",
        ) from None
    if not stat.S_ISREG(opened.st_mode):
        os.close(source_fd)
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_UNSUPPORTED,
            "local source target is not a regular file",
            diagnostic_code="DF103",
        )
    if (
        stat.S_ISLNK(rechecked.st_mode)
        or (hasattr(os.path, "isjunction") and os.path.isjunction(current))
        or (rechecked.st_ino and opened.st_ino and rechecked.st_ino != opened.st_ino)
        or (rechecked.st_dev and opened.st_dev and rechecked.st_dev != opened.st_dev)
    ):
        os.close(source_fd)
        raise ConnectorError(
            ConnectorErrorKind.SOURCE_UNSUPPORTED,
            "local source path contains a symbolic link",
            diagnostic_code="DF103",
        )
    return source_fd


def _open_source_fd(root: Path, parts: tuple[str, ...]) -> int:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    o_directory = getattr(os, "O_DIRECTORY", None)
    if nofollow is None or o_directory is None or os.name != "posix":
        return _open_source_fd_nonposix(root, parts)
    close_on_exec = getattr(os, "O_CLOEXEC", 0)
    nonblocking = getattr(os, "O_NONBLOCK", 0)
    parent_fd: int | None = None
    source_fd: int | None = None
    try:
        if not parts:
            source_fd = os.open(
                root,
                os.O_RDONLY | nofollow | close_on_exec | nonblocking,
            )
        else:
            directory_flags = os.O_RDONLY | os.O_DIRECTORY | nofollow | close_on_exec
            parent_fd = os.open(root, directory_flags)
            for part in parts[:-1]:
                child_fd = os.open(part, directory_flags, dir_fd=parent_fd)
                os.close(parent_fd)
                parent_fd = child_fd
            source_fd = os.open(
                parts[-1],
                os.O_RDONLY | nofollow | close_on_exec | nonblocking,
                dir_fd=parent_fd,
            )
    except OSError as exc:
        if source_fd is not None:
            os.close(source_fd)
        if parent_fd is not None:
            os.close(parent_fd)
        if exc.errno == errno.ELOOP:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_UNSUPPORTED,
                "local source path contains a symbolic link",
                diagnostic_code="DF103",
            ) from None
        if exc.errno in {errno.ENOENT, errno.ENOTDIR}:
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_NOT_FOUND,
                "local source file was not found",
                diagnostic_code="DF102",
            ) from None
        raise ConnectorError(
            ConnectorErrorKind.MATERIALIZATION_FAILED,
            "local source file could not be opened safely",
            diagnostic_code="DF111",
        ) from None
    else:
        if parent_fd is not None:
            os.close(parent_fd)
        try:
            opened = os.fstat(source_fd)
        except OSError:
            os.close(source_fd)
            raise ConnectorError(
                ConnectorErrorKind.MATERIALIZATION_FAILED,
                "local source file could not be inspected safely",
                diagnostic_code="DF111",
            ) from None
        if not stat.S_ISREG(opened.st_mode):
            os.close(source_fd)
            raise ConnectorError(
                ConnectorErrorKind.SOURCE_UNSUPPORTED,
                "local source target is not a regular file",
                diagnostic_code="DF103",
            )
        return source_fd


def _stat_fingerprint(value: os.stat_result) -> tuple[int, int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns


def _cleanup_temp(temp) -> None:
    if temp is None:
        return
    try:
        temp.close()
    except (OSError, ValueError):
        pass
    try:
        temp.path.unlink(missing_ok=True)
    except OSError:
        pass
