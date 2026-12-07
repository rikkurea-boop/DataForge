import hashlib
import os
import tempfile
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any, BinaryIO

from dataforge_workbench.domain.artifact import ArtifactRef, ArtifactStat
from dataforge_workbench.security.paths import open_artifact_file


def _sha256(stream: BinaryIO) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
        size += len(chunk)
    return f"sha256:{digest.hexdigest()}", size


class ArtifactCollisionError(RuntimeError):
    """A published logical artifact ID already contains different bytes."""


class _LocalTempArtifactWriter:
    def __init__(self, path: Path, temp_id: str, fd: int):
        self._path = path
        self._temp_id = temp_id
        self._file = os.fdopen(fd, "w+b")
        self._closed = False

    @property
    def temp_id(self) -> str:
        return self._temp_id

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def path(self) -> Path:
        return self._path

    def write(self, data: bytes) -> int:
        if self._closed:
            raise ValueError("temporary Artifact writer is closed")
        return self._file.write(data)

    def close(self) -> None:
        if not self._closed:
            try:
                self._file.flush()
                os.fsync(self._file.fileno())
                self._file.close()
                self._closed = True
            except BaseException:
                with suppress(OSError, ValueError):
                    self.discard()
                raise

    def discard(self) -> None:
        """Close and remove an unpublished temporary artifact; safe to repeat."""
        try:
            if not self._closed:
                self._file.close()
        finally:
            self._closed = True
            self._path.unlink(missing_ok=True)

    def open_for_read(self) -> BinaryIO:
        if not self._closed:
            raise ValueError("temporary Artifact writer must be closed first")
        return open_artifact_file(self._path)


class LocalArtifactStore:
    """Durable local ArtifactStore with immutable atomic publication."""

    def __init__(self, root: Path, *, create: bool = True):
        self.root = Path(root)
        root = self.root
        self.tmp_dir = root / "tmp"
        self.objects_dir = root / "objects"
        self.locks_dir = root / "locks"
        if create:
            self.tmp_dir.mkdir(parents=True, exist_ok=True)
            self.objects_dir.mkdir(parents=True, exist_ok=True)
            self.locks_dir.mkdir(parents=True, exist_ok=True)

    def put_temp(self) -> _LocalTempArtifactWriter:
        temp_id = uuid.uuid4().hex
        fd, raw_path = tempfile.mkstemp(prefix=f"{temp_id}-", suffix=".tmp", dir=self.tmp_dir)
        return _LocalTempArtifactWriter(Path(raw_path), temp_id, fd)

    def publish_atomic(
        self,
        temp: _LocalTempArtifactWriter,
        *,
        artifact_id: str,
    ) -> ArtifactRef:
        if not isinstance(temp, _LocalTempArtifactWriter):
            raise TypeError("LocalArtifactStore requires its own temp writer")
        if not temp.closed:
            raise ValueError("temporary Artifact writer must be closed first")

        try:
            with temp.open_for_read() as source:
                content_hash, content_size = _sha256(source)

            destination = self._path_for_id(artifact_id)
            from dataforge_workbench.state.locks import artifact_lock

            with artifact_lock(self.locks_dir, artifact_id):
                if destination.exists() or destination.is_symlink():
                    with open_artifact_file(destination) as existing:
                        existing_hash, existing_size = _sha256(existing)
                    if existing_hash != content_hash or existing_size != content_size:
                        raise ArtifactCollisionError(
                            f"published Artifact ID already contains different bytes: {artifact_id}"
                        )
                    return ArtifactRef(artifact_id=artifact_id, content_hash=content_hash)

                os.replace(temp.path, destination)
                _fsync_directory(self.objects_dir)
                return ArtifactRef(artifact_id=artifact_id, content_hash=content_hash)
        finally:
            temp.discard()

    def open(self, ref: ArtifactRef) -> BinaryIO:
        return open_artifact_file(self._path_for_id(ref.artifact_id))

    def exists(self, ref: ArtifactRef) -> bool:
        try:
            with open_artifact_file(self._path_for_id(ref.artifact_id)):
                return True
        except (OSError, ValueError):
            return False

    def hash(self, ref: ArtifactRef) -> str:
        with self.open(ref) as stream:
            content_hash, _ = _sha256(stream)
        return content_hash

    def stat(self, ref: ArtifactRef) -> ArtifactStat:
        with open_artifact_file(self._path_for_id(ref.artifact_id)) as source:
            return ArtifactStat(size_bytes=os.fstat(source.fileno()).st_size)

    def delete_object_if_present(self, artifact_id: str) -> bool:
        """Delete an orphaned published object safely under its artifact lock."""
        destination = self._path_for_id(artifact_id)
        from dataforge_workbench.state.locks import artifact_lock

        with artifact_lock(self.locks_dir, artifact_id):
            if destination.is_symlink():
                raise ValueError(f"Refusing to delete symlinked artifact object: {artifact_id}")
            if not destination.exists():
                return False
            if not destination.is_file():
                raise ValueError(f"Refusing to delete non-file artifact object: {artifact_id}")
            destination.unlink()
            _fsync_directory(self.objects_dir)
            return True

    def list_temp_files(self) -> list[Path]:
        """List temporary staging files currently inside tmp_dir."""
        if not self.tmp_dir.exists():
            return []
        return sorted(
            entry
            for entry in self.tmp_dir.iterdir()
            if entry.is_file() and not entry.is_symlink() and entry.name.endswith(".tmp")
        )

    def prune_temp_files(self) -> list[str]:
        """Remove stale .tmp files from tmp_dir and return removed filenames."""
        removed: list[str] = []
        for entry in self.list_temp_files():
            try:
                entry.unlink()
                removed.append(entry.name)
            except OSError:
                continue
        return removed

    def _path_for_id(self, artifact_id: str) -> Path:
        identity_key = hashlib.sha256(artifact_id.encode("utf-8")).hexdigest()
        return self.objects_dir / identity_key


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    try:
        fd = os.open(path, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def artifact_dependency_fingerprint(store: LocalArtifactStore, manifest_ref: ArtifactRef, manifest: dict[str, Any]) -> tuple:
    refs = {manifest_ref.artifact_id: manifest_ref.content_hash}

    def collect(value):
        if isinstance(value, dict):
            if isinstance(value.get("artifact_id"), str) and isinstance(value.get("content_hash"), str):
                refs[value["artifact_id"]] = value["content_hash"]
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    collect(manifest)
    result = []
    for artifact_id, content_hash in sorted(refs.items()):
        stat = store._path_for_id(artifact_id).stat()
        result.append((artifact_id, content_hash, stat.st_dev, stat.st_ino,
                       stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(result)
