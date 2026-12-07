"""Resumable O(1)-RAM multi-GB multimodal bundle transport with SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import shlex
import subprocess
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from dataforge_workbench.domain.artifact import ArtifactRef
from dataforge_workbench.security.paths import (
    contained_destination,
    external_relative_path,
    is_link_metadata,
    reject_link_ancestors,
)

from .bundles import MultimodalBundleStore
from .local import StudioRunCancelled
from .models import SshHostConfig, StudioError, _workspace_dir

DEFAULT_CHUNK_BYTES = 1024 * 1024
_READ_BUF_BYTES = 1024 * 1024


@dataclass(frozen=True)
class TransferProgress:
    """Bounded telemetry payload emitted during resumable bundle staging."""

    bundle_id: str
    rel_path: str
    bytes_transferred: int
    resumed_bytes: int
    total_bytes: int
    files_completed: int
    total_files: int


@dataclass(frozen=True)
class TransferResult:
    """Verified outcome of transferring a multimodal bundle to a target sink."""

    bundle_id: str
    bundle_digest: str
    published_location: str
    bytes_transferred: int
    resumed_bytes: int
    files_total: int
    files_skipped: int
    verified: bool = True


@runtime_checkable
class ChunkSink(Protocol):
    """Abstract target storage sink supporting chunked resume, remote hashing, and atomic activation."""

    def begin_staging(self, bundle_id: str) -> str:
        ...

    def stat_staged(self, staging_rel: str, rel_path: str) -> int | None:
        ...

    def hash_staged(self, staging_rel: str, rel_path: str) -> tuple[int, str] | None:
        ...

    def write_chunk(self, staging_rel: str, rel_path: str, offset: int, data: bytes) -> None:
        ...

    def truncate_staged(self, staging_rel: str, rel_path: str) -> None:
        ...

    def atomic_publish(self, staging_rel: str, bundle_id: str) -> str:
        ...


class LocalDirectoryChunkSink:
    """Resumable local directory sink staging files into `.staging/` before atomic publish."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        on_chunk_written: Callable[[str, int, int], None] | None = None,
    ) -> None:
        self.root_dir = _workspace_dir(root_dir)
        self._staging_root = self.root_dir / ".staging"
        self._bundles_root = self.root_dir / "bundles"
        self._on_chunk_written = on_chunk_written

    def _safe_staging_file(self, staging_rel: str, rel_path: str) -> Path:
        bundle_seg = external_relative_path(staging_rel)
        asset_rel = external_relative_path(rel_path)
        stage_dir = self.root_dir.joinpath(*bundle_seg.parts)
        target = contained_destination(stage_dir, asset_rel.as_posix())
        for ancestor in (target.parent, stage_dir, self._staging_root, self.root_dir):
            if ancestor.exists():
                try:
                    reject_link_ancestors(ancestor)
                except ValueError as exc:
                    raise StudioError("DF618", str(exc)) from exc
                break
        return target

    def begin_staging(self, bundle_id: str) -> str:
        clean_id = external_relative_path(bundle_id).as_posix()
        if "/" in clean_id:
            raise StudioError("DF618", f"Unsafe bundle_id: {bundle_id!r}")
        self._staging_root.mkdir(parents=True, exist_ok=True)
        self._bundles_root.mkdir(parents=True, exist_ok=True)
        stage_dir = self._staging_root / clean_id
        stage_dir.mkdir(parents=True, exist_ok=True)
        return f".staging/{clean_id}"

    def stat_staged(self, staging_rel: str, rel_path: str) -> int | None:
        target = self._safe_staging_file(staging_rel, rel_path)
        try:
            st = target.lstat()
        except FileNotFoundError:
            return None
        if is_link_metadata(st):
            raise StudioError("DF618", f"Symlink found in staging target: {rel_path}")
        return int(st.st_size)

    def hash_staged(self, staging_rel: str, rel_path: str) -> tuple[int, str] | None:
        target = self._safe_staging_file(staging_rel, rel_path)
        if not target.exists():
            return None
        if is_link_metadata(target.lstat()):
            raise StudioError("DF618", f"Symlink found in staging target: {rel_path}")
        hasher = hashlib.sha256()
        total = 0
        with target.open("rb") as handle:
            while buf := handle.read(_READ_BUF_BYTES):
                hasher.update(buf)
                total += len(buf)
        return total, f"sha256:{hasher.hexdigest()}"

    def write_chunk(self, staging_rel: str, rel_path: str, offset: int, data: bytes) -> None:
        if offset < 0:
            raise StudioError("DF618", "Chunk offset must be non-negative")
        target = self._safe_staging_file(staging_rel, rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        mode = "r+b" if target.exists() else "wb"
        with target.open(mode) as handle:
            handle.seek(0, os.SEEK_END)
            current_size = handle.tell()
            if current_size != offset:
                raise StudioError(
                    "DF618",
                    f"Chunk resume offset mismatch for {rel_path}: expected {current_size}, got {offset}",
                )
            handle.write(data)
            handle.flush()
        if self._on_chunk_written is not None:
            self._on_chunk_written(rel_path, offset, len(data))

    def truncate_staged(self, staging_rel: str, rel_path: str) -> None:
        target = self._safe_staging_file(staging_rel, rel_path)
        if target.exists():
            if is_link_metadata(target.lstat()):
                raise StudioError("DF618", f"Symlink found in staging target: {rel_path}")
            target.unlink()

    def atomic_publish(self, staging_rel: str, bundle_id: str) -> str:
        clean_id = external_relative_path(bundle_id).as_posix()
        if "/" in clean_id:
            raise StudioError("DF618", f"Unsafe bundle_id: {bundle_id!r}")
        stage_dir = self.root_dir.joinpath(*external_relative_path(staging_rel).parts)
        final_dir = self._bundles_root / clean_id
        if not stage_dir.is_dir():
            raise StudioError("DF618", f"Staging directory missing for atomic publish: {bundle_id}")
        if final_dir.exists():
            # Keep idempotent publish safe: fail closed if an active destination already exists.
            raise StudioError("DF618", f"Published bundle directory already exists: {final_dir}")
        os.replace(stage_dir, final_dir)
        return str(final_dir)


class SshResumableChunkSink:
    """Resumable OpenSSH chunked sink verifying remote SHA-256 before atomic publish."""

    def __init__(
        self,
        host: SshHostConfig,
        *,
        key_path: Path,
        remote_base_dir: str,
        ssh_bin: str = "ssh",
        env: Mapping[str, str] | None = None,
        run_cmd: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run,
    ) -> None:
        from .ssh import _normalize_remote_base, build_ssh_base_args

        self.host = host
        self.key_path = key_path
        self.remote_base_dir = _normalize_remote_base(remote_base_dir)
        self.ssh_bin = ssh_bin
        self.env = dict(env or {})
        self._run_cmd = run_cmd
        self._build_ssh_base_args = build_ssh_base_args

    def _remote_python_expr(self) -> str:
        from .ssh import _remote_python_expr

        return _remote_python_expr(self.host.remote_python)

    def _exec_remote_py(
        self,
        inline_code: str,
        args: tuple[str, ...],
        *,
        stdin_bytes: bytes = b"",
        timeout_s: float = 120.0,
    ) -> str:
        cmd = self._build_ssh_base_args(self.host, key_path=self.key_path, ssh_bin=self.ssh_bin)
        bootstrap = (
            "import json,os,sys;"
            "h=json.loads(sys.stdin.buffer.readline());"
            "b=os.path.expanduser(h['base']);"
            "os.makedirs(b,exist_ok=True);"
            "os.chdir(b);"
            "sys.argv=[h['code'],*h['args']];"
            "exec(h['code'],{})"
        )
        cmd.append(f'{self._remote_python_expr()} -c "{bootstrap}"')
        header = json.dumps(
            {"base": self.remote_base_dir, "code": inline_code, "args": list(args)},
            ensure_ascii=True,
        ).encode("utf-8") + b"\n"
        proc = self._run_cmd(
            cmd,
            input=header + stdin_bytes,
            capture_output=True,
            env=self.env,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or b"").decode("utf-8", errors="replace").strip()
            raise StudioError("DF099", err[:400] or f"SSH chunk sink command failed (rc={proc.returncode})")
        return (proc.stdout or b"").decode("utf-8", errors="replace").strip()

    def begin_staging(self, bundle_id: str) -> str:
        clean_id = external_relative_path(bundle_id).as_posix()
        if "/" in clean_id:
            raise StudioError("DF618", f"Unsafe bundle_id: {bundle_id!r}")
        staging_rel = f".staging/{clean_id}"
        self._exec_remote_py(
            "import os, sys; os.makedirs(sys.argv[1], exist_ok=True); os.makedirs('bundles', exist_ok=True)",
            (staging_rel,),
        )
        return staging_rel

    def stat_staged(self, staging_rel: str, rel_path: str) -> int | None:
        target_rel = posixpath.join(external_relative_path(staging_rel).as_posix(), external_relative_path(rel_path).as_posix())
        out = self._exec_remote_py(
            (
                "import json, os, sys; p=sys.argv[1]; "
                "print(json.dumps(None if not os.path.exists(p) else (-1 if os.path.islink(p) else os.path.getsize(p))))"
            ),
            (target_rel,),
        )
        val = json.loads(out)
        if val == -1:
            raise StudioError("DF618", f"Symlink found in remote staging path: {rel_path}")
        return int(val) if val is not None else None

    def hash_staged(self, staging_rel: str, rel_path: str) -> tuple[int, str] | None:
        target_rel = posixpath.join(external_relative_path(staging_rel).as_posix(), external_relative_path(rel_path).as_posix())
        out = self._exec_remote_py(
            (
                "import hashlib, json, os, sys; p=sys.argv[1]\n"
                "if not os.path.exists(p): print('null'); raise SystemExit(0)\n"
                "if os.path.islink(p): raise SystemExit(2)\n"
                "h=hashlib.sha256(); n=0\n"
                "with open(p,'rb') as f:\n"
                "  while b:=f.read(1048576): h.update(b); n+=len(b)\n"
                "print(json.dumps([n, 'sha256:' + h.hexdigest()]))"
            ),
            (target_rel,),
        )
        parsed = json.loads(out)
        if parsed is None:
            return None
        return int(parsed[0]), str(parsed[1])

    def write_chunk(self, staging_rel: str, rel_path: str, offset: int, data: bytes) -> None:
        target_rel = posixpath.join(external_relative_path(staging_rel).as_posix(), external_relative_path(rel_path).as_posix())
        self._exec_remote_py(
            (
                "import os, sys\n"
                "p, off = sys.argv[1], int(sys.argv[2])\n"
                "d = os.path.dirname(p)\n"
                "if d: os.makedirs(d, exist_ok=True)\n"
                "mode = 'r+b' if os.path.exists(p) else 'wb'\n"
                "with open(p, mode) as f:\n"
                "  f.seek(0, os.SEEK_END)\n"
                "  if f.tell() != off: raise SystemExit(3)\n"
                "  f.write(sys.stdin.buffer.read())\n"
                "  f.flush()\n"
            ),
            (target_rel, str(offset)),
            stdin_bytes=data,
            timeout_s=300.0,
        )

    def truncate_staged(self, staging_rel: str, rel_path: str) -> None:
        target_rel = posixpath.join(external_relative_path(staging_rel).as_posix(), external_relative_path(rel_path).as_posix())
        self._exec_remote_py(
            "import os, sys\np=sys.argv[1]\nif os.path.exists(p) and not os.path.islink(p): os.unlink(p)",
            (target_rel,),
        )

    def atomic_publish(self, staging_rel: str, bundle_id: str) -> str:
        clean_id = external_relative_path(bundle_id).as_posix()
        stage = external_relative_path(staging_rel).as_posix()
        final_rel = posixpath.join("bundles", clean_id)
        return self._exec_remote_py(
            (
                "import os, sys\n"
                "src, dst = sys.argv[1], sys.argv[2]\n"
                "if os.path.exists(dst): raise SystemExit(4)\n"
                "os.replace(src, dst)\n"
                "print(os.path.abspath(dst))"
            ),
            (stage, final_rel),
        )


def _artifact_sha256_and_size(bundle_store: MultimodalBundleStore, ref: ArtifactRef) -> tuple[str, int]:
    hasher = hashlib.sha256()
    total = 0
    with bundle_store.artifact_store.open(ref) as stream:
        while chunk := stream.read(_READ_BUF_BYTES):
            hasher.update(chunk)
            total += len(chunk)
    return f"sha256:{hasher.hexdigest()}", total


def transfer_bundle_resumable(
    bundle_store: MultimodalBundleStore,
    bundle_id: str,
    sink: ChunkSink,
    *,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[TransferProgress], None] | None = None,
) -> TransferResult:
    """Stream a verified bundle in bounded chunks with resume and atomic remote activation."""
    if chunk_bytes <= 0:
        raise StudioError("DF618", "chunk_bytes must be a positive integer")
    if cancel_event is not None and cancel_event.is_set():
        raise StudioRunCancelled("Cancelled by user")

    manifest = bundle_store.load_bundle(bundle_id)
    manifest_ref = ArtifactRef(manifest.manifest_artifact_id, "")
    manifest_sha, manifest_size = _artifact_sha256_and_size(bundle_store, manifest_ref)

    transfer_items: list[tuple[str, ArtifactRef, str, int]] = []
    for shard in manifest.shards:
        transfer_items.append(
            (shard.rel_path, ArtifactRef(shard.artifact_id, shard.sha256), shard.sha256, shard.byte_size)
        )
    for asset in manifest.assets:
        transfer_items.append(
            (asset.rel_path, ArtifactRef(asset.artifact_id, asset.asset_digest), asset.asset_digest, asset.byte_size)
        )
    transfer_items.append(("manifest.json", manifest_ref, manifest_sha, manifest_size))

    staging_rel = sink.begin_staging(manifest.bundle_id)
    total_bytes = sum(item[3] for item in transfer_items)
    total_files = len(transfer_items)
    bytes_transferred = 0
    resumed_bytes = 0
    files_skipped = 0
    files_completed = 0

    for rel_path, ref, expected_sha, expected_size in transfer_items:
        if cancel_event is not None and cancel_event.is_set():
            raise StudioRunCancelled("Cancelled by user")

        staged_size = sink.stat_staged(staging_rel, rel_path)
        if staged_size is not None and staged_size > expected_size:
            sink.truncate_staged(staging_rel, rel_path)
            staged_size = None

        if staged_size == expected_size:
            hashed = sink.hash_staged(staging_rel, rel_path)
            if hashed == (expected_size, expected_sha):
                resumed_bytes += expected_size
                files_skipped += 1
                files_completed += 1
                if on_progress is not None:
                    on_progress(
                        TransferProgress(
                            bundle_id=manifest.bundle_id,
                            rel_path=rel_path,
                            bytes_transferred=bytes_transferred,
                            resumed_bytes=resumed_bytes,
                            total_bytes=total_bytes,
                            files_completed=files_completed,
                            total_files=total_files,
                        )
                    )
                continue
            sink.truncate_staged(staging_rel, rel_path)
            staged_size = None

        offset = int(staged_size or 0)
        if offset > 0:
            resumed_bytes += offset

        with bundle_store.artifact_store.open(ref) as stream:
            if offset > 0:
                stream.seek(offset)
            while offset < expected_size:
                if cancel_event is not None and cancel_event.is_set():
                    raise StudioRunCancelled("Cancelled by user")
                buf = stream.read(chunk_bytes)
                if not buf:
                    raise StudioError("DF618", f"Unexpected EOF while reading {rel_path} for transfer")
                sink.write_chunk(staging_rel, rel_path, offset, buf)
                offset += len(buf)
                bytes_transferred += len(buf)
                if on_progress is not None:
                    on_progress(
                        TransferProgress(
                            bundle_id=manifest.bundle_id,
                            rel_path=rel_path,
                            bytes_transferred=bytes_transferred,
                            resumed_bytes=resumed_bytes,
                            total_bytes=total_bytes,
                            files_completed=files_completed,
                            total_files=total_files,
                        )
                    )

        verified = sink.hash_staged(staging_rel, rel_path)
        if verified != (expected_size, expected_sha):
            sink.truncate_staged(staging_rel, rel_path)
            raise StudioError(
                "DF618",
                f"Transferred file failed digest verification for {rel_path} (expected {expected_sha}, got {verified})",
            )
        files_completed += 1

    if cancel_event is not None and cancel_event.is_set():
        raise StudioRunCancelled("Cancelled by user")
    published = sink.atomic_publish(staging_rel, manifest.bundle_id)
    return TransferResult(
        bundle_id=manifest.bundle_id,
        bundle_digest=manifest.bundle_digest,
        published_location=published,
        bytes_transferred=bytes_transferred,
        resumed_bytes=resumed_bytes,
        files_total=total_files,
        files_skipped=files_skipped,
        verified=True,
    )


__all__ = [
    "DEFAULT_CHUNK_BYTES",
    "ChunkSink",
    "LocalDirectoryChunkSink",
    "SshResumableChunkSink",
    "TransferProgress",
    "TransferResult",
    "transfer_bundle_resumable",
]
