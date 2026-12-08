"""Versioned multimodal bundle manifests, SQLite asset lineage, and read-only views."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import stat
import struct
import sys
import time
import wave
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations, product
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO, Literal, Self

from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.domain.artifact import ArtifactRef
from dataforge_workbench.security.paths import (
    contained_destination,
    destination_key,
    external_relative_path,
    is_link_metadata,
    open_artifact_file,
    reject_link_ancestors,
)
from dataforge_workbench.state.repository import SQLiteStateRepository, canonical_json

from . import bundle_dedup
from .models import StudioError, _workspace_dir, require_text, utc_now_iso

BUNDLE_SCHEMA_VERSION = "dataforge.multimodal.bundle.v1"
DEFAULT_WHISPER_MAX_DURATION_MS = 30_000
STUDIO_MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
BundleModality = Literal["text", "vlm", "audio_stt"]
BundleSplit = Literal["train", "val", "test"]
AudioSttSplit = Literal["train", "eval", "val", "test"]
ContentPartType = Literal["text", "image", "audio"]
_AudioSegment = tuple[str | None, int | None, int | None]
_Lineage = tuple[frozenset[str], frozenset[str]]

VALID_BUNDLE_MODALITIES: frozenset[str] = frozenset({"text", "vlm", "audio_stt"})
VALID_BUNDLE_SPLITS: tuple[str, ...] = ("train", "val", "test")
_RESERVED_BUNDLE_TOP_DIRS: frozenset[str] = frozenset({"manifest.json", "shards"})
_STREAM_CHUNK_BYTES = 1024 * 1024
_MAX_AUDIO_STT_MANIFEST_BYTES = 16 * 1024 * 1024
_MAX_AUDIO_STT_LINE_BYTES = 4 * 1024 * 1024
_AUDIO_HEADER_PREFIX_BYTES = 64 * 1024
_MAX_FLAC_METADATA_BYTES = 64 * 1024 * 1024
_MAX_MP4_MOOV_BYTES = 16 * 1024 * 1024
_MP4_AUDIO_SAMPLE_ENTRIES = frozenset({
    b"mp4a", b"alac", b"Opus", b"fLaC",
    b"lpcm", b"ipcm", b"fpcm", b"sowt", b"twos", b"in24", b"in32", b"fl32", b"fl64",
    b"ulaw", b"alaw", b"samr", b"sawb", b"ac-3", b"ec-3", b"mlpa",
    b"dtsc", b"dtsh", b"dtsl", b"dtse", b"mp3 ", b".mp3", b"aac ",
})


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise StudioError("DF618", f"{name} must be a positive integer")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise StudioError("DF618", f"{name} must be a non-negative integer")
    return value


def _validate_digest(digest: str, field_name: str = "asset_digest") -> str:
    clean = require_text(digest, field_name, max_chars=128)
    if not clean.startswith("sha256:") or len(clean) != 71:
        raise StudioError("DF618", f"{field_name} must be a sha256:<64-hex> digest")
    hex_part = clean.split(":", 1)[1]
    try:
        int(hex_part, 16)
    except ValueError:
        raise StudioError("DF618", f"{field_name} contains non-hexadecimal characters") from None
    return f"sha256:{hex_part.lower()}"


def _digest_tuple(values: Sequence[str], field_name: str) -> tuple[str, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise StudioError("DF618", f"{field_name} must be a sequence of digests")
    return tuple(dict.fromkeys(_validate_digest(value, field_name) for value in values))


def _stream_hash_and_size(stream: BinaryIO) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    while chunk := stream.read(_STREAM_CHUNK_BYTES):
        digest.update(chunk)
        total += len(chunk)
    return f"sha256:{digest.hexdigest()}", total


def _sniff_png_dimensions(header: bytes) -> tuple[int, int] | None:
    if len(header) >= 24 and header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR":
        width, height = struct.unpack(">II", header[16:24])
        if width > 0 and height > 0:
            return width, height
    return None


def _sniff_gif_dimensions(header: bytes) -> tuple[int, int] | None:
    if len(header) >= 10 and header[:6] in {b"GIF87a", b"GIF89a"}:
        width, height = struct.unpack("<HH", header[6:10])
        if width > 0 and height > 0:
            return width, height
    return None


def _sniff_jpeg_dimensions(stream: BinaryIO) -> tuple[int, int] | None:
    stream.seek(0)
    if stream.read(2) != b"\xff\xd8":
        return None
    while True:
        marker_prefix = stream.read(1)
        if not marker_prefix:
            return None
        if marker_prefix != b"\xff":
            continue
        marker = stream.read(1)
        while marker == b"\xff":
            marker = stream.read(1)
        if not marker:
            return None
        code = marker[0]
        if code in {0xD8, 0xD9, 0x01} or 0xD0 <= code <= 0xD7:
            continue
        raw_len = stream.read(2)
        if len(raw_len) < 2:
            return None
        seg_len = struct.unpack(">H", raw_len)[0]
        if seg_len < 2:
            return None
        if code in {
            0xC0, 0xC1, 0xC2, 0xC3,
            0xC5, 0xC6, 0xC7,
            0xC9, 0xCA, 0xCB,
            0xCD, 0xCE, 0xCF,
        }:
            sof_hdr = stream.read(5)
            if len(sof_hdr) < 5:
                return None
            height, width = struct.unpack(">HH", sof_hdr[1:5])
            if width > 0 and height > 0:
                return width, height
            return None
        stream.seek(seg_len - 2, os.SEEK_CUR)


def _sniff_image_dimensions(path_handle: BinaryIO) -> tuple[int, int] | None:
    try:
        header = path_handle.read(32)
        for fn in (_sniff_png_dimensions, _sniff_gif_dimensions):
            dims = fn(header)
            if dims is not None:
                return dims
        if header.startswith(b"\xff\xd8"):
            return _sniff_jpeg_dimensions(path_handle)
        return None
    except (OSError, EOFError, struct.error, ValueError, OverflowError):
        return None
    finally:
        path_handle.seek(0)


def _sniff_wav_duration_ms(path_handle: BinaryIO) -> int | None:
    try:
        header = path_handle.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            return None
        path_handle.seek(0)
        with wave.open(path_handle, "rb") as wav:
            rate = wav.getframerate()
            frames = wav.getnframes()
            if rate > 0 and frames >= 0:
                return round((frames * 1000.0) / rate)
        return None
    except (OSError, EOFError, wave.Error, struct.error, ValueError, OverflowError, ZeroDivisionError):
        return None
    finally:
        path_handle.seek(0)


@dataclass(frozen=True)
class DecodeBudget:
    """Hard decode and size caps enforced during asset registration and bundle compilation."""

    max_image_pixels: int = 16_777_216
    max_asset_bytes: int = 50 * 1024 * 1024
    max_bundle_bytes: int = 10 * 1024 * 1024 * 1024
    max_audio_duration_ms: int = 600_000
    max_shard_bytes: int = 64 * 1024 * 1024

    def __post_init__(self) -> None:
        _positive_int(self.max_image_pixels, "max_image_pixels")
        _positive_int(self.max_asset_bytes, "max_asset_bytes")
        _positive_int(self.max_bundle_bytes, "max_bundle_bytes")
        _positive_int(self.max_audio_duration_ms, "max_audio_duration_ms")
        _positive_int(self.max_shard_bytes, "max_shard_bytes")

    def validate_asset_metadata(
        self,
        *,
        media_type: str,
        byte_size: int,
        metadata: Mapping[str, Any],
        sniffed_image_dims: tuple[int, int] | None = None,
        sniffed_audio_ms: int | None = None,
    ) -> None:
        if byte_size > self.max_asset_bytes:
            raise StudioError(
                "DF618",
                f"Asset size {byte_size} exceeds decode budget max_asset_bytes={self.max_asset_bytes}",
            )
        if media_type.startswith("image/"):
            dims_pairs: list[tuple[int, int]] = []
            width = metadata.get("width")
            height = metadata.get("height")
            if width is not None or height is not None:
                dims_pairs.append((_positive_int(width, "metadata.width"), _positive_int(height, "metadata.height")))
            if sniffed_image_dims is not None:
                dims_pairs.append(sniffed_image_dims)
            for w, h in dims_pairs:
                pixels = w * h
                if pixels > self.max_image_pixels:
                    raise StudioError(
                        "DF618",
                        f"Image pixel count {w}x{h}={pixels} exceeds max_image_pixels={self.max_image_pixels}",
                    )
        if media_type.startswith("audio/"):
            durations: list[int] = []
            if "duration_ms" in metadata and metadata["duration_ms"] is not None:
                durations.append(_non_negative_int(metadata["duration_ms"], "metadata.duration_ms"))
            if sniffed_audio_ms is not None:
                durations.append(sniffed_audio_ms)
            for duration_ms in durations:
                if duration_ms > self.max_audio_duration_ms:
                    raise StudioError(
                        "DF618",
                        f"Audio duration {duration_ms}ms exceeds max_audio_duration_ms={self.max_audio_duration_ms}",
                    )


def _fingerprint_asset(
    stream: BinaryIO, media_type: str, budget: DecodeBudget,
) -> tuple[str | None, str | None, str | None]:
    if media_type.startswith("image/"):
        image = bundle_dedup.image_dhash(stream, max_pixels=budget.max_image_pixels, max_bytes=budget.max_asset_bytes)
        return image, None, None
    if media_type.startswith("audio/"):
        audio = bundle_dedup.wav_fingerprint(
            stream, max_duration_ms=budget.max_audio_duration_ms, max_bytes=budget.max_asset_bytes,
        )
        return None, audio, None
    if media_type.startswith("text/"):
        limit = min(bundle_dedup.MAX_TEXT_SIZE, budget.max_asset_bytes)
        data = stream.read(limit + 1)
        if len(data) <= limit:
            try:
                shingles = bundle_dedup.text_shingles(data.decode("utf-8-sig"))
            except UnicodeDecodeError:
                return None, None, None
            return None, None, canonical_json(sorted(shingles)) if shingles else None
    return None, None, None


def _audio_segment(source_digest: str | None, start: int | None, end: int | None) -> _AudioSegment:
    if source_digest is not None:
        source_digest = _validate_digest(source_digest, "source_media_digest")
    if start is not None or end is not None:
        if source_digest is None:
            raise StudioError("DF618", "Audio segment bounds require source_media_digest")
        start = _non_negative_int(start, "segment_start_ms")
        end = _non_negative_int(end, "segment_end_ms")
        if end <= start or end > 2**63 - 1:
            raise StudioError("DF618", "segment_end_ms must be greater than segment_start_ms and fit in SQLite")
    return source_digest, start, end


def _legacy_audio_segment(metadata: Mapping[str, Any]) -> _AudioSegment:
    try:
        return _audio_segment(
            metadata.get("source_media_digest"), metadata.get("segment_start_ms"), metadata.get("segment_end_ms"),
        )
    except StudioError:
        # Legacy versions accepted incomplete free-form metadata.
        return None, None, None


@dataclass(frozen=True)
class _AssetSignals:
    roots: frozenset[str]
    image: str | None
    audio: str | None
    shingles: frozenset[int]
    segment: _AudioSegment


def _sample_shingles(sample: Mapping[str, Any]) -> frozenset[int]:
    parts: list[str] = []
    length = 0
    for message in (*sample["messages"], {"content": sample.get("target")}):
        content = message["content"]
        if isinstance(content, str):
            texts = (content,)
        elif isinstance(content, list):
            texts = (part["text"] for part in content if part["type"] == "text")
        else:
            continue
        for item in texts:
            length += len(item) + 1
            if length > bundle_dedup.MAX_TEXT_SIZE:
                return frozenset()
            parts.append(item)
    return bundle_dedup.text_shingles(" ".join(parts))


@dataclass(frozen=True)
class MultimodalAssetRecord:
    """Tracked media asset stored in LocalArtifactStore and indexed in SQLite."""

    asset_digest: str
    artifact_id: str
    media_type: str
    byte_size: int
    metadata: dict[str, Any] = field(default_factory=dict)
    rights: dict[str, Any] = field(default_factory=dict)
    parent_digest: str | None = None
    transform_fingerprint: str = ""
    created_at: str = ""
    parent_digests: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "asset_digest", _validate_digest(self.asset_digest))
        object.__setattr__(self, "artifact_id", require_text(self.artifact_id, "artifact_id", max_chars=256))
        object.__setattr__(self, "media_type", require_text(self.media_type, "media_type", max_chars=128).lower())
        _non_negative_int(self.byte_size, "byte_size")
        object.__setattr__(self, "metadata", dict(self.metadata))
        object.__setattr__(self, "rights", dict(self.rights))
        parents = _digest_tuple(self.parent_digests, "parent_digests")
        if self.parent_digest is not None:
            parent = _validate_digest(self.parent_digest, "parent_digest")
            parents = (parent, *(item for item in parents if item != parent))
        if self.asset_digest in parents:
            raise StudioError("DF618", "parent_digest cannot reference the asset itself")
        object.__setattr__(self, "parent_digest", parents[0] if parents else None)
        object.__setattr__(self, "parent_digests", parents)
        object.__setattr__(self, "transform_fingerprint", str(self.transform_fingerprint or "").strip())
        object.__setattr__(self, "created_at", str(self.created_at or utc_now_iso()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_digest": self.asset_digest,
            "artifact_id": self.artifact_id,
            "media_type": self.media_type,
            "byte_size": self.byte_size,
            "metadata": dict(self.metadata),
            "rights": dict(self.rights),
            "parent_digest": self.parent_digest,
            "parent_digests": list(self.parent_digests),
            "transform_fingerprint": self.transform_fingerprint,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MultimodalAssetRecord:
        return cls(
            asset_digest=str(raw["asset_digest"]),
            artifact_id=str(raw["artifact_id"]),
            media_type=str(raw["media_type"]),
            byte_size=int(raw["byte_size"]),
            metadata=dict(raw.get("metadata") or {}),
            rights=dict(raw.get("rights") or {}),
            parent_digest=raw.get("parent_digest"),
            transform_fingerprint=str(raw.get("transform_fingerprint") or ""),
            created_at=str(raw.get("created_at") or ""),
            parent_digests=_digest_tuple(raw.get("parent_digests", ()), "parent_digests"),
        )


@dataclass(frozen=True)
class MultimodalContentPart:
    """Typed content part inside a multimodal conversation turn."""

    type: ContentPartType
    text: str | None = None
    asset_digest: str | None = None
    rel_path: str | None = None
    clip_start_ms: int | None = None
    clip_end_ms: int | None = None

    def __post_init__(self) -> None:
        if self.type not in {"text", "image", "audio"}:
            raise StudioError("DF618", f"Unsupported content part type: {self.type!r}")
        if self.type == "text":
            object.__setattr__(self, "text", require_text(self.text, "part.text", max_chars=262_144))
            return
        if self.asset_digest is not None:
            object.__setattr__(self, "asset_digest", _validate_digest(self.asset_digest, "part.asset_digest"))
        rel = require_text(self.rel_path, "part.rel_path", max_chars=512)
        normalized_rel = external_relative_path(rel).as_posix()
        object.__setattr__(self, "rel_path", normalized_rel)
        if self.clip_start_ms is not None:
            _non_negative_int(self.clip_start_ms, "clip_start_ms")
        if self.clip_end_ms is not None:
            _non_negative_int(self.clip_end_ms, "clip_end_ms")
        if self.clip_start_ms is not None and self.clip_end_ms is not None and self.clip_end_ms < self.clip_start_ms:
            raise StudioError("DF618", "clip_end_ms must be >= clip_start_ms")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": self.type}
        if self.type == "text":
            payload["text"] = self.text
            return payload
        if self.asset_digest is not None:
            payload["asset_digest"] = self.asset_digest
        if self.rel_path is not None:
            payload["rel_path"] = self.rel_path
        if self.clip_start_ms is not None:
            payload["clip_start_ms"] = self.clip_start_ms
        if self.clip_end_ms is not None:
            payload["clip_end_ms"] = self.clip_end_ms
        return payload


@dataclass(frozen=True)
class MultimodalSample:
    """Canonical training/eval sample referencing registered assets and split groups."""

    sample_id: str
    split: BundleSplit
    split_group: str
    messages: tuple[Mapping[str, Any], ...]
    target: str | None = None
    asset_refs: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample_id", require_text(self.sample_id, "sample_id", max_chars=256))
        if self.split not in VALID_BUNDLE_SPLITS:
            raise StudioError("DF618", f"split must be one of {VALID_BUNDLE_SPLITS}")
        object.__setattr__(self, "split_group", require_text(self.split_group, "split_group", max_chars=256))
        if not self.messages:
            raise StudioError("DF618", "MultimodalSample.messages must not be empty")
        normalized_msgs: list[dict[str, Any]] = []
        collected_refs: dict[str, str] = {}
        for asset_digest, rel_path in self.asset_refs:
            digest = _validate_digest(asset_digest, "asset_refs.asset_digest")
            try:
                norm_rel = external_relative_path(rel_path).as_posix()
            except ValueError as exc:
                raise StudioError("DF618", f"Unsafe bundle asset rel_path {rel_path!r}: {exc}") from exc
            if norm_rel.split("/", 1)[0].lower() in _RESERVED_BUNDLE_TOP_DIRS:
                raise StudioError("DF618", f"Asset rel_path uses reserved bundle path: {norm_rel!r}")
            key = destination_key(norm_rel)
            if key in collected_refs and collected_refs[key] != digest:
                raise StudioError("DF618", f"Conflicting asset_digest values for rel_path {norm_rel!r}")
            collected_refs[key] = digest

        rel_by_key: dict[str, tuple[str, str]] = {}
        for asset_digest, rel_path in self.asset_refs:
            digest = _validate_digest(asset_digest, "asset_refs.asset_digest")
            norm_rel = external_relative_path(rel_path).as_posix()
            rel_by_key[destination_key(norm_rel)] = (digest, norm_rel)

        for msg in self.messages:
            if not isinstance(msg, Mapping):
                raise StudioError("DF618", "Each message must be an object")
            role = require_text(msg.get("role"), "message.role", max_chars=64)
            content = msg.get("content")
            if isinstance(content, str):
                normalized_msgs.append({"role": role, "content": content})
                continue
            if not isinstance(content, Sequence) or isinstance(content, (bytes, bytearray)):
                raise StudioError("DF618", "message.content must be a string or list of content parts")
            parts_out: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, Mapping):
                    raise StudioError("DF618", "message content part must be an object")
                ptype = str(part.get("type") or "").strip()
                if ptype == "text":
                    norm_part = MultimodalContentPart(type="text", text=part.get("text"))
                elif ptype in {"image", "audio"}:
                    raw_rel = part.get("rel_path") or part.get("path") or part.get("image") or part.get("audio")
                    try:
                        norm_rel = external_relative_path(str(raw_rel or "")).as_posix()
                    except ValueError as exc:
                        raise StudioError("DF618", f"Unsafe content part path {raw_rel!r}: {exc}") from exc
                    if norm_rel.split("/", 1)[0].lower() in _RESERVED_BUNDLE_TOP_DIRS:
                        raise StudioError("DF618", f"Content part rel_path uses reserved path: {norm_rel!r}")
                    raw_digest = part.get("asset_digest")
                    if raw_digest is None:
                        existing = rel_by_key.get(destination_key(norm_rel))
                        if existing is None:
                            raise StudioError(
                                "DF618",
                                f"Content part referencing {norm_rel!r} must include asset_digest or match sample.asset_refs",
                            )
                        raw_digest = existing[0]
                    norm_part = MultimodalContentPart(
                        type=ptype,  # type: ignore[arg-type]
                        asset_digest=str(raw_digest),
                        rel_path=norm_rel,
                        clip_start_ms=part.get("clip_start_ms"),
                        clip_end_ms=part.get("clip_end_ms"),
                    )
                    key = destination_key(norm_rel)
                    assert norm_part.asset_digest is not None
                    if key in rel_by_key and rel_by_key[key][0] != norm_part.asset_digest:
                        raise StudioError("DF618", f"Mismatched asset_digest for {norm_rel!r}")
                    rel_by_key[key] = (norm_part.asset_digest, norm_rel)
                else:
                    raise StudioError("DF618", f"Unsupported message part type: {ptype!r}")
                parts_out.append(norm_part.to_dict())
            normalized_msgs.append({"role": role, "content": parts_out})

        object.__setattr__(self, "messages", tuple(normalized_msgs))
        object.__setattr__(self, "asset_refs", tuple(sorted(rel_by_key.values(), key=lambda pair: pair[1])))
        if self.target is not None:
            object.__setattr__(self, "target", str(self.target))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "sample_id": self.sample_id,
            "split": self.split,
            "split_group": self.split_group,
            "messages": [dict(m) for m in self.messages],
            "asset_refs": [
                {"asset_digest": digest, "rel_path": rel_path}
                for digest, rel_path in self.asset_refs
            ],
        }
        if self.target is not None:
            payload["target"] = self.target
        return payload


@dataclass(frozen=True)
class BundleShardRecord:
    """Metadata describing one JSONL shard inside a compiled multimodal bundle."""

    rel_path: str
    artifact_id: str
    sha256: str
    byte_size: int
    sample_count: int
    split_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "artifact_id": self.artifact_id,
            "sha256": self.sha256,
            "byte_size": self.byte_size,
            "sample_count": self.sample_count,
            "split_counts": dict(self.split_counts),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> BundleShardRecord:
        return cls(
            rel_path=str(raw["rel_path"]),
            artifact_id=str(raw["artifact_id"]),
            sha256=_validate_digest(str(raw["sha256"]), "shard.sha256"),
            byte_size=_non_negative_int(raw["byte_size"], "shard.byte_size"),
            sample_count=_non_negative_int(raw["sample_count"], "shard.sample_count"),
            split_counts={str(k): int(v) for k, v in dict(raw.get("split_counts") or {}).items()},
        )


@dataclass(frozen=True)
class BundleAssetEntry:
    """Manifest entry binding a relative bundle path to an immutable asset digest."""

    rel_path: str
    asset_digest: str
    artifact_id: str
    media_type: str
    byte_size: int
    split: BundleSplit
    split_group: str
    parent_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "asset_digest": self.asset_digest,
            "artifact_id": self.artifact_id,
            "media_type": self.media_type,
            "byte_size": self.byte_size,
            "split": self.split,
            "split_group": self.split_group,
            "parent_digest": self.parent_digest,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> BundleAssetEntry:
        split = str(raw["split"])
        if split not in VALID_BUNDLE_SPLITS:
            raise StudioError("DF618", f"Invalid bundle asset split: {split!r}")
        parent = raw.get("parent_digest")
        return cls(
            rel_path=external_relative_path(str(raw["rel_path"])).as_posix(),
            asset_digest=_validate_digest(str(raw["asset_digest"])),
            artifact_id=require_text(raw["artifact_id"], "asset.artifact_id", max_chars=256),
            media_type=require_text(raw["media_type"], "asset.media_type", max_chars=128),
            byte_size=_non_negative_int(raw["byte_size"], "asset.byte_size"),
            split=split,  # type: ignore[arg-type]
            split_group=require_text(raw["split_group"], "asset.split_group", max_chars=256),
            parent_digest=_validate_digest(str(parent), "asset.parent_digest") if parent else None,
        )


def _compute_bundle_digest(
    *,
    schema_version: str,
    modality: str,
    shards: Sequence[BundleShardRecord],
    assets: Sequence[BundleAssetEntry],
    split_counts: Mapping[str, int],
    total_asset_bytes: int,
    digest_version: int = 1,
) -> str:
    if isinstance(digest_version, bool) or not isinstance(digest_version, int) or digest_version not in (1, 2):
        raise StudioError("DF618", f"Unsupported bundle digest_version: {digest_version!r}")
    payload = {
        **({"digest_version": 2} if digest_version == 2 else {}),
        "schema_version": schema_version,
        "modality": modality,
        "shards": [s.to_dict() for s in shards],
        "assets": [
            {
                "rel_path": a.rel_path,
                "asset_digest": a.asset_digest,
                "artifact_id": a.artifact_id,
                "byte_size": a.byte_size,
                "split": a.split,
                "split_group": a.split_group,
                **({"parent_digest": a.parent_digest} if digest_version == 2 and a.parent_digest else {}),
            }
            for a in sorted(assets, key=lambda item: item.rel_path)
        ],
        "split_counts": {k: int(split_counts.get(k, 0)) for k in VALID_BUNDLE_SPLITS},
        "total_asset_bytes": int(total_asset_bytes),
    }
    encoded = canonical_json(payload).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


@dataclass(frozen=True)
class MultimodalBundleManifest:
    """Immutable manifest describing a verified, split-leak-free multimodal dataset bundle."""

    bundle_id: str
    schema_version: str
    modality: BundleModality
    bundle_digest: str
    manifest_artifact_id: str
    shards: tuple[BundleShardRecord, ...]
    assets: tuple[BundleAssetEntry, ...]
    split_counts: dict[str, int]
    total_asset_bytes: int
    created_at: str
    digest_version: int = 1
    lineage_roots: tuple[str, ...] = ()
    unverified_lineage_roots: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "schema_version": self.schema_version,
            **({"digest_version": self.digest_version} if self.digest_version != 1 else {}),
            "modality": self.modality,
            "bundle_digest": self.bundle_digest,
            "manifest_artifact_id": self.manifest_artifact_id,
            "shards": [s.to_dict() for s in self.shards],
            "assets": [a.to_dict() for a in self.assets],
            "split_counts": dict(self.split_counts),
            "total_asset_bytes": self.total_asset_bytes,
            "created_at": self.created_at,
            "lineage_roots": list(self.lineage_roots),
            "unverified_lineage_roots": list(self.unverified_lineage_roots),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MultimodalBundleManifest:
        schema_version = require_text(raw.get("schema_version"), "schema_version", max_chars=128)
        if schema_version != BUNDLE_SCHEMA_VERSION:
            raise StudioError("DF618", f"Unsupported bundle schema_version: {schema_version!r}")
        digest_version = raw.get("digest_version", 1)
        if isinstance(digest_version, bool) or not isinstance(digest_version, int) or digest_version not in (1, 2):
            raise StudioError("DF618", f"Unsupported bundle digest_version: {digest_version!r}")
        modality = str(raw.get("modality") or "")
        if modality not in VALID_BUNDLE_MODALITIES:
            raise StudioError("DF618", f"Unsupported bundle modality: {modality!r}")
        shards = tuple(BundleShardRecord.from_dict(s) for s in (raw.get("shards") or ()))
        if not shards:
            raise StudioError("DF618", "Bundle manifest must contain at least one shard")
        assets = tuple(BundleAssetEntry.from_dict(a) for a in (raw.get("assets") or ()))
        split_counts = {str(k): int(v) for k, v in dict(raw.get("split_counts") or {}).items()}
        total_asset_bytes = _non_negative_int(raw.get("total_asset_bytes"), "total_asset_bytes")
        bundle_digest = _validate_digest(str(raw.get("bundle_digest")), "bundle_digest")
        expected_digest = _compute_bundle_digest(
            schema_version=schema_version,
            modality=modality,
            shards=shards,
            assets=assets,
            split_counts=split_counts,
            total_asset_bytes=total_asset_bytes,
            digest_version=digest_version,
        )
        if bundle_digest != expected_digest:
            raise StudioError("DF618", "Bundle manifest digest verification failed")
        lineage_roots = _digest_tuple(raw.get("lineage_roots", ()), "lineage_roots")
        unverified_roots = _digest_tuple(raw.get("unverified_lineage_roots", ()), "unverified_lineage_roots")
        if set(lineage_roots).intersection(unverified_roots):
            raise StudioError("DF618", "Bundle lineage roots have conflicting verification status")
        return cls(
            bundle_id=require_text(raw.get("bundle_id"), "bundle_id", max_chars=128),
            schema_version=schema_version,
            modality=modality,  # type: ignore[arg-type]
            bundle_digest=bundle_digest,
            manifest_artifact_id=require_text(raw.get("manifest_artifact_id"), "manifest_artifact_id", max_chars=256),
            shards=shards,
            assets=assets,
            split_counts=split_counts,
            total_asset_bytes=total_asset_bytes,
            created_at=require_text(raw.get("created_at"), "created_at", max_chars=64),
            digest_version=digest_version,
            lineage_roots=lineage_roots,
            unverified_lineage_roots=unverified_roots,
        )


@dataclass(frozen=True)
class AudioSttTrainingSample:
    """Validated audio and transcript from a materialized bundle."""

    sample_id: str
    audio_path: Path
    transcript: str
    split: AudioSttSplit
    group_id: str
    asset_id: str
    sha256: str
    duration_ms: int | None
    source_dataset_id: str | None
    clip_start_ms: int | None = None
    clip_end_ms: int | None = None


def summarize_audio_stt_training_splits(samples: Sequence[AudioSttTrainingSample]) -> dict[str, int]:
    """Count samples by their original split names."""
    return dict(Counter(sample.split for sample in samples))


def _training_wav_frames(
    stream: BinaryIO, file_size: int, *, require_normalized: bool
) -> tuple[int, int] | None:
    stream.seek(0)
    header = stream.read(12)
    if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
        return None
    riff_end = int.from_bytes(header[4:8], "little") + 8
    if not 12 <= riff_end <= file_size:
        return None

    fmt = None
    data_size = None
    while stream.tell() + 8 <= riff_end:
        chunk_id, chunk_size = struct.unpack("<4sI", stream.read(8))
        chunk_end = stream.tell() + chunk_size
        if chunk_end > riff_end:
            return None
        if chunk_id == b"fmt ":
            if fmt is not None or chunk_size < 16:
                return None
            fmt = struct.unpack("<HHIIHH", stream.read(16))
        elif chunk_id == b"data":
            data_size = chunk_size
            break
        stream.seek(chunk_end + (chunk_size & 1))
    if fmt is None or not data_size:
        return None
    if require_normalized:
        format_tag, channels, sample_rate, byte_rate, block_align, bits_per_sample = fmt
        if (
            (format_tag, channels, sample_rate, bits_per_sample) != (1, 1, 16_000, 16)
            or block_align != 2
            or byte_rate != sample_rate * block_align
        ):
            return None

    stream.seek(0)
    try:
        with wave.open(stream, "rb") as wav:
            channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
            frames = wav.getnframes()
            frame_size = channels * width
            if not frames or rate <= 0 or data_size != frames * frame_size:
                return None
            wav.setpos(frames - 1)
            if len(wav.readframes(1)) != frame_size:
                return None
            return frames, rate
    except (EOFError, ValueError, struct.error, wave.Error):
        return None


def _has_flac_audio(stream: BinaryIO, header: bytes, file_size: int) -> bool:
    if len(header) < 42 or header[4] & 0x7F or header[5:8] != b"\0\0\x22":
        return False
    min_block, max_block = struct.unpack_from(">HH", header, 8)
    stream_info = int.from_bytes(header[18:26], "big")
    sample_rate = stream_info >> 44
    # The three channel-count bits encode channels minus one, always 1 through 8.
    bits_per_sample = ((stream_info >> 36) & 0x1F) + 1
    if min_block < 16 or max_block < min_block or not sample_rate or bits_per_sample < 4:
        return False

    # Skip metadata and check the first frame regardless of the declared sample count.
    last_block = bool(header[4] & 0x80)
    offset = 42
    metadata_limit = min(file_size, _MAX_FLAC_METADATA_BYTES)
    for _ in range(1024):
        if last_block:
            break
        if offset + 4 > metadata_limit:
            return False
        block = header[offset:offset + 4]
        if len(block) < 4:
            stream.seek(offset)
            block = stream.read(4)
        if len(block) < 4 or (block[0] & 0x7F) in (0, 127):
            return False
        last_block = bool(block[0] & 0x80)
        offset += 4 + int.from_bytes(block[1:4], "big")
    if not last_block or offset > metadata_limit:
        return False
    min_frame_size = int.from_bytes(header[12:15], "big")
    frame = header[offset:offset + 19]
    if len(frame) < min(19, file_size - offset):
        stream.seek(offset)
        frame = stream.read(19)
    if len(frame) < 10 or offset + min_frame_size > file_size or frame[:2] not in (b"\xff\xf8", b"\xff\xf9"):
        return False
    block_code, rate_code = frame[2] >> 4, frame[2] & 0x0F
    if block_code == 0 or rate_code == 15 or frame[3] >> 4 > 10 or frame[3] & 1 or ((frame[3] >> 1) & 7) == 3:
        return False

    # The UTF-8-style frame or sample number and optional fields precede the header CRC.
    leading_ones = 8 - (frame[4] ^ 0xFF).bit_length()
    max_number_bytes = 7 if frame[1] & 1 else 6
    number_end = 4 + max(1, leading_ones)
    if leading_ones == 1 or leading_ones > max_number_bytes or any(b & 0xC0 != 0x80 for b in frame[5:number_end]):
        return False
    extra_block_bytes = {6: 1, 7: 2}.get(block_code, 0)
    extra_rate_bytes = {12: 1, 13: 2, 14: 2}.get(rate_code, 0)
    crc_offset = number_end + extra_block_bytes + extra_rate_bytes
    if len(frame) < crc_offset + 4:  # Header CRC, subframe, and two-byte frame CRC.
        return False
    if block_code == 7 and frame[number_end:number_end + 2] == b"\xff\xff":
        return False
    crc = 0
    for byte in frame[:crc_offset]:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ (0x07 if crc & 0x80 else 0)) & 0xFF
    return crc == frame[crc_offset]


def _has_mp4_audio(stream: BinaryIO, prefix: bytes, file_size: int) -> bool:
    remaining_headers = 4096

    def boxes(start: int, end: int, *path: bytes, allow_to_eof: bool = True) -> Iterator[tuple[bytes, int, int]]:
        # All levels share the header budget. Only caller-specified paths are traversed.
        nonlocal remaining_headers
        while start < end:
            if not remaining_headers or end - start < 8:
                raise ValueError("Invalid MP4 box header or header limit exceeded")
            remaining_headers -= 1
            stream.seek(start)
            header = stream.read(8)
            if len(header) != 8:
                raise ValueError("Truncated MP4 box header")
            box_size, box_type = struct.unpack(">I4s", header)
            header_size = 8
            if box_size == 1:
                if end - start < 16:
                    raise ValueError("Truncated MP4 extended box header")
                extended_size = stream.read(8)
                if len(extended_size) != 8:
                    raise ValueError("Truncated MP4 extended box header")
                box_size = int.from_bytes(extended_size, "big")
                header_size = 16
            elif box_size == 0 and allow_to_eof:
                box_size = file_size - start
            if box_type == b"uuid":
                header_size += 16
            if not header_size <= box_size <= end - start:
                raise ValueError("MP4 box exceeds its container bounds or has an invalid size")

            payload_start = start + header_size
            box_end = start + box_size
            if not path or (len(path) == 1 and box_type == path[0]):
                yield box_type, payload_start, box_end
            elif box_type == path[0]:
                yield from boxes(payload_start, box_end, *path[1:])
            start = box_end

    def has_audio_track(start: int, end: int) -> bool:
        has_audio = False
        for _, media_start, media_end in boxes(start, end, b"trak", b"mdia"):
            is_audio = has_sample_description = False
            has_invalid_sample_entry = False
            for box_type, payload_start, box_end in boxes(media_start, media_end):
                if box_type == b"hdlr" and box_end - payload_start >= 12:
                    stream.seek(payload_start + 8)
                    is_audio = stream.read(4) == b"soun"
                elif box_type == b"minf":
                    for _, stsd_start, stsd_end in boxes(payload_start, box_end, b"stbl", b"stsd"):
                        if stsd_end - stsd_start < 8:
                            raise ValueError("Truncated MP4 sample description")
                        stream.seek(stsd_start + 4)
                        count_bytes = stream.read(4)
                        entry_count = int.from_bytes(count_bytes, "big")
                        if len(count_bytes) != 4 or entry_count < 1:
                            raise ValueError("Invalid MP4 sample description entry count")
                        seen_entries = 0
                        for entry_type, entry_payload_start, entry_end in boxes(
                            stsd_start + 8, stsd_end, allow_to_eof=False
                        ):
                            seen_entries += 1
                            if entry_type not in _MP4_AUDIO_SAMPLE_ENTRIES or entry_end - entry_payload_start < 28:
                                has_invalid_sample_entry = True
                        if seen_entries != entry_count:
                            raise ValueError("MP4 sample description entry count mismatch")
                        has_sample_description = True
            if is_audio and has_invalid_sample_entry:
                raise ValueError("Invalid MP4 audio sample entry")
            has_audio = has_audio or (is_audio and has_sample_description)
        return has_audio

    has_moov = has_mdat = False
    try:
        for index, (box_type, payload_start, box_end) in enumerate(boxes(0, file_size)):
            payload_size = box_end - payload_start
            if index == 0:
                if box_type != b"ftyp" or payload_size < 8 or payload_size % 4:
                    return False
                stream.seek(payload_start)
                brand = stream.read(4)
                if len(brand) != 4 or not all(32 <= b <= 126 for b in brand):
                    return False
            elif box_type == b"moov":
                if (
                    has_moov
                    or not 0 < payload_size <= _MAX_MP4_MOOV_BYTES
                    or not has_audio_track(payload_start, box_end)
                ):
                    return False
                has_moov = True
            elif box_type == b"mdat" and payload_size:
                has_mdat = True
            if has_moov and has_mdat and box_end >= len(prefix):
                return True
    except ValueError:
        return False
    return has_moov and has_mdat


# Bitrates in kbps, indexed by MPEG version family, layer, then bitrate index minus one.
_MPEG1_BITRATES = (
    (32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448),
    (32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384),
    (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
)
_MPEG2_LAYER_II_III_BITRATES = (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)
_MPEG2_BITRATES = (
    (32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256),
    _MPEG2_LAYER_II_III_BITRATES,
    _MPEG2_LAYER_II_III_BITRATES,
)


def _mpeg_min_frame_bytes(frame: bytes) -> int:
    version = (frame[1] >> 3) & 3
    mpeg1 = version == 3
    layer = 4 - ((frame[1] >> 1) & 3)
    has_crc = not (frame[1] & 1)
    channel_mode = frame[3] >> 6
    mono = channel_mode == 3
    if layer == 3:
        min_payload = (17 if mpeg1 else 9) if mono else (32 if mpeg1 else 17)
    elif layer == 1:
        if mono:
            bound = 0
        elif channel_mode == 1:
            mode_ext = (frame[3] >> 4) & 3
            bound = (mode_ext + 1) * 4
        else:
            bound = 32
        min_payload = (32 + bound) // 2
    else:
        min_payload = 16
    return 4 + (2 if has_crc else 0) + min_payload


def _has_mpeg_audio(stream: BinaryIO, header: bytes, file_size: int) -> bool:
    offset = 0
    if header.startswith(b"ID3"):
        if len(header) < 10:
            return False
        tag_version, revision, flags = header[3:6]
        if tag_version not in (2, 3, 4) or revision == 255 or flags & (0x3F >> (tag_version - 2)):
            return False
        tag_size = 0
        for byte in header[6:10]:
            if byte & 0x80:
                return False
            tag_size = (tag_size << 7) | byte
        footer_size = 10 if tag_version == 4 and flags & 0x10 else 0
        offset = 10 + tag_size + footer_size
        if not tag_size or offset + 4 > file_size:
            return False
    frame = header[offset:offset + 4]
    if len(frame) < 4 and offset:
        # Skip large tags without reading their artwork or other metadata.
        stream.seek(offset)
        frame = stream.read(4)
    if len(frame) < 4 or frame[0] != 0xFF or frame[1] & 0xE0 != 0xE0:
        return False
    version = (frame[1] >> 3) & 3
    layer = 4 - ((frame[1] >> 1) & 3)
    bitrate_index = frame[2] >> 4
    rate_index = (frame[2] >> 2) & 3
    if version == 1 or layer == 4 or bitrate_index == 15 or rate_index == 3 or frame[3] & 3 == 2:
        return False
    mpeg1 = version == 3
    if bitrate_index == 0:
        # Free-format headers omit the bitrate, so look for the next matching frame.
        min_first = _mpeg_min_frame_bytes(frame)
        slot = 4 if layer == 1 else 1
        first_padding = slot * ((frame[2] >> 1) & 1)
        scan_size = min(8192, file_size - offset)
        audio = header[offset:offset + scan_size]
        if len(audio) < scan_size:
            stream.seek(offset)
            audio = stream.read(scan_size)
        for pos in range(min_first, len(audio) - 3):
            if audio[pos] != 0xFF:
                continue
            second = audio[pos:pos + 4]
            if (
                (second[1] & 0xFE) == (frame[1] & 0xFE)
                and (second[2] & 0xFC) == (frame[2] & 0xFC)
                and second[3] & 3 != 2
            ):
                min_second = _mpeg_min_frame_bytes(second)
                unpadded = pos - first_padding
                expected_second_len = unpadded + slot * ((second[2] >> 1) & 1)
                if (
                    unpadded > 0
                    and unpadded % slot == 0
                    and expected_second_len >= min_second
                    and offset + pos + expected_second_len <= file_size
                ):
                    return True
        return False

    # MPEG-2 and MPEG-2.5 use half and a quarter of the MPEG-1 rates.
    sample_rate = (44_100, 48_000, 32_000)[rate_index] >> (2, 0, 1, 0)[version]
    bitrates = _MPEG1_BITRATES if mpeg1 else _MPEG2_BITRATES
    bitrate_bps = bitrates[layer - 1][bitrate_index - 1] * 1000
    padding = (frame[2] >> 1) & 1
    if layer == 1:
        frame_size = (12 * bitrate_bps // sample_rate + padding) * 4
    else:
        coefficient = 72 if layer == 3 and not mpeg1 else 144
        frame_size = coefficient * bitrate_bps // sample_rate + padding
    return frame_size >= _mpeg_min_frame_bytes(frame) and offset + frame_size <= file_size


def _has_audio_container_header(stream: BinaryIO, header: bytes, file_size: int) -> bool:
    if header.startswith(b"fLaC"):
        return _has_flac_audio(stream, header, file_size)
    if header.startswith(b"OggS"):
        if len(header) < 27 or header[4] != 0 or header[5] & ~0x06:
            return False
        header_size = 27 + header[26]
        segments = header[27:header_size]
        if not segments or header_size + sum(segments) > min(len(header), file_size):
            return False
        packet_len = 0
        terminated = False
        for segment in segments:
            packet_len += segment
            if segment < 255:
                terminated = True
                break
        if not terminated:
            return False
        packet = header[header_size:header_size + packet_len]
        if packet.startswith(b"OpusHead"):
            if len(packet) < 19 or packet[9] == 0:
                return False
            if packet[18] == 0:
                return packet[9] in (1, 2)
            return len(packet) >= 21 + packet[9] and packet[19] > 0 and packet[20] <= packet[19]
        return any(
            len(packet) >= minimum_size and packet.startswith(signature)
            for signature, minimum_size in (
                (b"\x01vorbis", 30), (b"\x7fFLAC", 51), (b"Speex   ", 80)
            )
        )
    if header[4:8] == b"ftyp":
        return _has_mp4_audio(stream, header, file_size)
    return _has_mpeg_audio(stream, header, file_size)


def _iter_audio_stt_rows(root: Path, shards: Sequence[BundleShardRecord]) -> Iterator[dict[str, Any]]:
    for shard in shards:
        line_number = 0
        try:
            with open_artifact_file(contained_destination(root, shard.rel_path)) as stream:
                if os.fstat(stream.fileno()).st_size != shard.byte_size:
                    raise ValueError("shard byte_size mismatch")
                hasher = hashlib.sha256()
                count = 0
                lines = iter(lambda: stream.readline(_MAX_AUDIO_STT_LINE_BYTES + 1), b"")
                for line_number, line in enumerate(lines, start=1):
                    if len(line) > _MAX_AUDIO_STT_LINE_BYTES:
                        raise ValueError(f"JSONL line exceeds {_MAX_AUDIO_STT_LINE_BYTES} bytes")
                    hasher.update(line)
                    if line.strip():
                        row = json.loads(line)
                        if not isinstance(row, dict):
                            raise ValueError("sample must be an object")
                        count += 1
                        yield row
                if (
                    f"sha256:{hasher.hexdigest()}" != shard.sha256
                    or stream.tell() != shard.byte_size
                    or count != shard.sample_count
                ):
                    raise ValueError("shard integrity mismatch")
        except (OSError, RuntimeError, ValueError) as exc:
            raise StudioError("DF618", f"Invalid audio STT shard {shard.rel_path!r} at line {line_number}: {exc}") from exc


def _audio_stt_content(row: Mapping[str, Any], sample_id: str) -> tuple[Mapping[str, Any], str]:
    audio_parts = []
    assistant_text = []
    messages = row.get("messages")
    if not isinstance(messages, list):
        raise StudioError("DF618", f"Sample {sample_id!r} must have a messages list")
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            raise StudioError("DF618", f"Sample {sample_id!r} has an invalid message")
        assistant = message["role"] == "assistant"
        content = message.get("content")
        if isinstance(content, str):
            if assistant and content.strip():
                assistant_text.append(content.strip())
            continue
        if not isinstance(content, list):
            raise StudioError("DF618", f"Sample {sample_id!r} has invalid message content")
        for part in content:
            if not isinstance(part, dict):
                raise StudioError("DF618", f"Sample {sample_id!r} has an invalid content part")
            if part.get("type") == "audio":
                audio_parts.append(part)
            elif part.get("type") != "text":
                raise StudioError("DF618", f"Sample {sample_id!r} has unsupported media part {part.get('type')!r}")
            elif assistant and isinstance(part.get("text"), str) and part["text"].strip():
                assistant_text.append(part["text"].strip())
    if len(audio_parts) != 1:
        raise StudioError("DF618", f"Sample {sample_id!r} must contain exactly one audio part")
    target = row.get("target")
    if target is None:
        target = "\n".join(assistant_text)
    transcript = require_text(target, f"sample {sample_id!r} transcript", max_chars=262_144)
    return audio_parts[0], transcript


def validate_audio_stt_training_manifest(
    manifest_or_path: Mapping[str, Any] | str | Path,
    *,
    max_duration_ms: int | None = DEFAULT_WHISPER_MAX_DURATION_MS,
    require_wav: bool = True,
) -> list[AudioSttTrainingSample]:
    """Validate a mounted bundle's manifest file, directory, or manifest mapping with a bundle_root.

    By default this requires 16 kHz mono 16-bit PCM WAV and limits audio to
    30 seconds. Pass max_duration_ms=None to disable the limit. An unknown
    duration is allowed only when require_wav=False and the limit is disabled.
    An explicit target takes precedence over assistant text.
    Eval rows retain their name and share the canonical val split.
    """
    if max_duration_ms is not None:
        _positive_int(max_duration_ms, "max_duration_ms")
    try:
        if isinstance(manifest_or_path, Mapping):
            raw = manifest_or_path
            root = Path(raw["bundle_root"]).absolute()
        else:
            path = Path(manifest_or_path).absolute()
            if path.is_dir():
                path /= "manifest.json"
            root = path.parent
            with open_artifact_file(path) as stream:
                encoded = stream.read(_MAX_AUDIO_STT_MANIFEST_BYTES + 1)
                if len(encoded) > _MAX_AUDIO_STT_MANIFEST_BYTES:
                    raise ValueError(f"manifest exceeds {_MAX_AUDIO_STT_MANIFEST_BYTES} bytes")
                raw = json.loads(encoded)
        if not isinstance(raw, Mapping) or raw.get("modality") != "audio_stt":
            raise StudioError("DF618", "Audio STT training requires manifest modality='audio_stt'")
        manifest = MultimodalBundleManifest.from_dict(raw)
    except (AttributeError, KeyError, OSError, RecursionError, TypeError, ValueError) as exc:
        raise StudioError("DF618", f"Invalid audio STT manifest: {exc}") from exc

    assets = {destination_key(entry.rel_path): entry for entry in manifest.assets}
    if len(assets) != len(manifest.assets):
        raise StudioError("DF618", "Audio STT manifest contains duplicate asset paths")
    wav_timings: dict[str, tuple[int, int] | None] = {}
    samples: list[AudioSttTrainingSample] = []
    sample_ids: set[str] = set()
    split_by_group: dict[str, str] = {}
    split_by_digest: dict[str, str] = {}
    split_by_asset_id: dict[str, str] = {}
    for row in _iter_audio_stt_rows(root, manifest.shards):
        sample_id = require_text(row.get("sample_id"), "sample_id", max_chars=256)
        if sample_id in sample_ids:
            raise StudioError("DF618", f"Duplicate audio STT sample_id {sample_id!r}")
        sample_ids.add(sample_id)
        split = row.get("split")
        if split not in ("train", "eval", "val", "test"):
            raise StudioError("DF618", f"Sample {sample_id!r} has invalid split {split!r}")
        canonical_split = "val" if split == "eval" else split
        group_id = require_text(row.get("split_group"), f"sample {sample_id!r} split_group", max_chars=256)
        audio, transcript = _audio_stt_content(row, sample_id)
        rel_path = require_text(audio.get("rel_path"), f"sample {sample_id!r} audio rel_path", max_chars=512)
        try:
            asset = assets.get(destination_key(rel_path))
            if asset is None or audio.get("asset_digest", asset.asset_digest) != asset.asset_digest:
                raise ValueError("audio asset is missing from the manifest or its digest differs")
            if (
                asset.split != canonical_split
                or split_by_group.setdefault(group_id, canonical_split) != canonical_split
                or split_by_digest.setdefault(asset.asset_digest, canonical_split) != canonical_split
                or (
                    asset.parent_digest
                    and split_by_digest.setdefault(asset.parent_digest, canonical_split) != canonical_split
                )
                or split_by_asset_id.setdefault(asset.artifact_id, canonical_split) != canonical_split
            ):
                raise ValueError("split leakage involving the audio asset or split_group")
            audio_path = contained_destination(root, asset.rel_path)
            if asset.rel_path not in wav_timings:
                with open_artifact_file(audio_path) as stream:
                    file_size = os.fstat(stream.fileno()).st_size
                    if file_size != asset.byte_size:
                        raise ValueError("audio asset byte_size mismatch")
                    header = stream.read(12)
                    timing = None
                    if require_wav or header.startswith(b"RIFF"):
                        timing = _training_wav_frames(stream, file_size, require_normalized=require_wav)
                        if timing is None:
                            expected = "normalized WAV" if require_wav else "WAV"
                            raise ValueError(f"expected a valid {expected} with positive duration")
                        frames, sample_rate = timing
                        if max_duration_ms is not None and frames * 1000 > max_duration_ms * sample_rate:
                            raise ValueError(f"audio duration exceeds max_duration_ms={max_duration_ms}")
                    else:
                        header += stream.read(_AUDIO_HEADER_PREFIX_BYTES - len(header))
                        if not asset.media_type.lower().startswith("audio/") or not _has_audio_container_header(
                            stream, header, file_size
                        ):
                            raise ValueError("expected a supported audio container header")
                        if max_duration_ms is not None:
                            raise ValueError(f"audio duration is unknown for max_duration_ms={max_duration_ms}")
                    stream.seek(0)
                    if _stream_hash_and_size(stream) != (asset.asset_digest, asset.byte_size):
                        raise ValueError("audio asset integrity mismatch")
                    wav_timings[asset.rel_path] = timing
        except (OSError, RuntimeError, ValueError, struct.error) as exc:
            raise StudioError("DF618", f"Invalid audio asset {rel_path!r} for sample {sample_id!r}: {exc}") from exc
        source_dataset_id = row.get("source_dataset_id", raw.get("source_dataset_id"))
        if source_dataset_id is not None:
            source_dataset_id = require_text(source_dataset_id, f"sample {sample_id!r} source_dataset_id")
        timing = wav_timings[asset.rel_path]
        duration_ms = round(timing[0] * 1000 / timing[1]) if timing is not None else None
        clip_start_ms, clip_end_ms = audio.get("clip_start_ms"), audio.get("clip_end_ms")
        if clip_start_ms is not None or clip_end_ms is not None:
            clip_start_ms = _non_negative_int(clip_start_ms, f"sample {sample_id!r} clip_start_ms")
            clip_end_ms = _positive_int(clip_end_ms, f"sample {sample_id!r} clip_end_ms")
            if timing is None or clip_start_ms >= clip_end_ms or clip_end_ms * timing[1] > timing[0] * 1000:
                raise StudioError(
                    "DF618", f"Sample {sample_id!r} requires 0 <= clip_start_ms < clip_end_ms within the exact audio duration"
                )
        samples.append(AudioSttTrainingSample(
            sample_id=sample_id,
            audio_path=audio_path,
            transcript=transcript,
            split=split,
            group_id=group_id,
            asset_id=asset.artifact_id,
            sha256=asset.asset_digest,
            duration_ms=duration_ms,
            source_dataset_id=source_dataset_id,
            clip_start_ms=clip_start_ms,
            clip_end_ms=clip_end_ms,
        ))
    if not samples:
        raise StudioError("DF618", "Audio STT bundle contains no samples")
    return samples


def _restore_writable_tree(root: Path) -> None:
    if not root.exists():
        return
    for current, dirs, files in os.walk(root, topdown=False, followlinks=False):
        current_path = Path(current)
        for name in files:
            target = current_path / name
            if not is_link_metadata(target.lstat()):
                os.chmod(target, 0o600)
        for name in dirs:
            target = current_path / name
            if not is_link_metadata(target.lstat()):
                os.chmod(target, 0o700)
    if not is_link_metadata(root.lstat()):
        os.chmod(root, 0o700)


def _clear_readonly_and_retry(func: Any, path: str, _exc: Any) -> None:
    try:
        current_mode = os.lstat(path).st_mode
        if not stat.S_ISLNK(current_mode):
            os.chmod(path, current_mode | stat.S_IWRITE)
    except OSError:
        pass
    func(path)


def cleanup_readonly_view(view_dir: Path | str) -> None:
    """Safely restore owner write bits and remove a materialized read-only bundle view."""
    target = Path(view_dir)
    try:
        meta = target.lstat()
    except FileNotFoundError:
        return
    if is_link_metadata(meta):
        raise StudioError("DF618", "Refusing to clean up symlinked view directory")
    if os.name != "nt":
        _restore_writable_tree(target)
    rmtree_kwargs: dict[str, Any] = (
        {"onexc": _clear_readonly_and_retry}
        if sys.version_info >= (3, 12)
        else {"onerror": _clear_readonly_and_retry}
    )
    for attempt in range(5):
        try:
            shutil.rmtree(target, **rmtree_kwargs)
            return
        except FileNotFoundError:
            return
        except (PermissionError, OSError):
            if attempt == 4:
                raise
            time.sleep(0.02 * (attempt + 1))


@dataclass(frozen=True)
class BundleReconcileReport:
    """Crash-recovery audit and optional orphan cleanup summary for bundle 2PC."""

    ok: bool
    recovered_bundles: tuple[str, ...]
    aborted_commits: tuple[str, ...]
    corrupt_bundles: tuple[str, ...]
    orphan_artifacts: tuple[str, ...]
    pruned_artifacts: tuple[str, ...]
    stale_temp_files: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "recovered_bundles": list(self.recovered_bundles),
            "aborted_commits": list(self.aborted_commits),
            "corrupt_bundles": list(self.corrupt_bundles),
            "orphan_artifacts": list(self.orphan_artifacts),
            "pruned_artifacts": list(self.pruned_artifacts),
            "stale_temp_files": list(self.stale_temp_files),
        }


class MultimodalBundleStore:
    """Durable SQLite asset lineage + immutable ArtifactStore bundle manager."""

    def __init__(
        self,
        state_repo: SQLiteStateRepository,
        artifact_store: LocalArtifactStore,
        *,
        owns_repo: bool = False,
    ) -> None:
        self.state_repo = state_repo
        self.artifact_store = artifact_store
        self._owns_repo = owns_repo

    @classmethod
    def for_workspace(cls, workspace: str | Path) -> MultimodalBundleStore:
        ws = _workspace_dir(workspace)
        state_repo = SQLiteStateRepository(
            ws / "studio" / "multimodal.sqlite",
            migrations_dir=STUDIO_MIGRATIONS_DIR,
        )
        artifact_store = LocalArtifactStore(ws / "artifacts")
        return cls(state_repo, artifact_store, owns_repo=True)

    def close(self) -> None:
        if self._owns_repo:
            self.state_repo.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def get_asset(self, asset_digest: str) -> MultimodalAssetRecord | None:
        clean_digest = _validate_digest(asset_digest)
        row = self.state_repo._connection.execute(
            "SELECT * FROM multimodal_assets WHERE asset_digest = ?",
            (clean_digest,),
        ).fetchone()
        if row is None:
            return None
        return self._asset_from_row(row)

    def _asset_from_row(self, row: sqlite3.Row) -> MultimodalAssetRecord:
        return MultimodalAssetRecord(
            asset_digest=row["asset_digest"],
            artifact_id=row["artifact_id"],
            media_type=row["media_type"],
            byte_size=int(row["byte_size"]),
            metadata=json.loads(row["metadata_json"]),
            rights=json.loads(row["rights_json"]),
            parent_digest=row["parent_digest"],
            transform_fingerprint=row["transform_fingerprint"],
            created_at=row["created_at"],
            parent_digests=self._edge_parents(row["asset_digest"]),
        )

    def _edge_parents(self, digest: str) -> tuple[str, ...]:
        return tuple(
            row["parent_digest"]
            for row in self.state_repo._connection.execute(
                "SELECT parent_digest FROM asset_lineage_edges WHERE child_digest = ? ORDER BY parent_digest",
                (digest,),
            )
        )

    def _lineage_node(self, digest: str) -> tuple[bool, tuple[str, ...]]:
        row = self.state_repo._connection.execute(
            "SELECT parent_digest FROM multimodal_assets WHERE asset_digest = ?", (digest,),
        ).fetchone()
        parents = self._edge_parents(digest)
        if row is not None and (legacy := row["parent_digest"]) is not None:
            parents = (legacy, *(parent for parent in parents if parent != legacy))
        return row is not None, parents

    def _resolve_lineage(self, digest: str, cache: dict[str, _Lineage]) -> _Lineage:
        active: set[str] = set()
        stack: list[tuple[str, tuple[str, ...] | None]] = [(digest, None)]
        while stack:
            node, parents = stack.pop()
            if node in cache:
                continue
            if parents is not None:
                cache[node] = (
                    frozenset().union(*(cache[parent][0] for parent in parents)),
                    frozenset().union(*(cache[parent][1] for parent in parents)),
                )
                active.remove(node)
                continue
            if node in active:
                raise StudioError("DF618", f"Cycle detected in asset lineage at {node}")
            registered, parents = self._lineage_node(node)
            if not parents:
                root: frozenset[str] = frozenset({node})
                cache[node] = (root, frozenset()) if registered else (frozenset(), root)
                continue
            active.add(node)
            stack.append((node, parents))
            stack.extend((parent, None) for parent in reversed(parents))
        return cache[digest]

    def resolve_transitive_lineage(self, asset_digest: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return sorted registered and unregistered terminal ancestors, separately."""
        roots, unverified = self._resolve_lineage(_validate_digest(asset_digest), {})
        return tuple(sorted(roots)), tuple(sorted(unverified))

    def resolve_root_lineage(self, asset_digest: str) -> str:
        """Follow the primary parent for callers that expect a single root."""
        current = _validate_digest(asset_digest)
        self._resolve_lineage(current, {})
        _, parents = self._lineage_node(current)
        while parents:
            current = parents[0]
            _, parents = self._lineage_node(current)
        return current

    def _bundle_lineage(self, digest_splits: Mapping[str, set[str]]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        cache: dict[str, _Lineage] = {}
        root_splits: dict[str, set[str]] = defaultdict(set)
        all_roots: set[str] = set()
        all_unverified: set[str] = set()
        for digest, splits in digest_splits.items():
            roots, unverified = self._resolve_lineage(digest, cache)
            all_roots.update(roots)
            all_unverified.update(unverified)
            for root in sorted(roots | unverified):
                root_splits[root].update(splits)
                if len(root_splits[root]) > 1:
                    raise StudioError(
                        "DF618",
                        f"Split leakage detected across derivative lineage root {root}: {sorted(root_splits[root])}",
                    )
        return tuple(sorted(all_roots)), tuple(sorted(all_unverified))

    def register_asset(
        self,
        source_path: str | Path,
        *,
        media_type: str,
        metadata: Mapping[str, Any] | None = None,
        rights: Mapping[str, Any] | None = None,
        parent_digest: str | None = None,
        parent_digests: Sequence[str] = (),
        transform_fingerprint: str = "",
        budget: DecodeBudget | None = None,
        source_media_digest: str | None = None,
        segment_start_ms: int | None = None,
        segment_end_ms: int | None = None,
    ) -> MultimodalAssetRecord:
        active_budget = budget or DecodeBudget()
        clean_media_type = require_text(media_type, "media_type", max_chars=128).lower()
        meta_dict = dict(metadata or {})
        rights_dict = dict(rights or {})
        parents = _digest_tuple(parent_digests, "parent_digests")
        segment = _audio_segment(
            source_media_digest if source_media_digest is not None else meta_dict.get("source_media_digest"),
            segment_start_ms if segment_start_ms is not None else meta_dict.get("segment_start_ms"),
            segment_end_ms if segment_end_ms is not None else meta_dict.get("segment_end_ms"),
        ) if clean_media_type.startswith("audio/") else (None, None, None)

        src = Path(source_path)
        try:
            source_handle = open_artifact_file(src)
        except FileNotFoundError:
            raise StudioError("DF618", f"Asset source file not found: {src}") from None
        except (OSError, ValueError) as exc:
            raise StudioError("DF618", f"Unsafe or unreadable asset path: {exc}") from exc

        temp = self.artifact_store.put_temp()
        try:
            with source_handle:
                hasher = hashlib.sha256()
                total_bytes = 0
                while chunk := source_handle.read(_STREAM_CHUNK_BYTES):
                    total_bytes += len(chunk)
                    if total_bytes > active_budget.max_asset_bytes:
                        raise StudioError(
                            "DF618",
                            f"Asset size exceeds decode budget max_asset_bytes={active_budget.max_asset_bytes}",
                        )
                    hasher.update(chunk)
                    temp.write(chunk)
            temp.close()
            digest_hex = hasher.hexdigest()
            record = MultimodalAssetRecord(
                asset_digest=f"sha256:{digest_hex}",
                artifact_id=f"mm-asset:{digest_hex}",
                media_type=clean_media_type,
                byte_size=total_bytes,
                metadata=meta_dict,
                rights=rights_dict,
                parent_digest=parent_digest,
                transform_fingerprint=transform_fingerprint,
                parent_digests=parents,
            )
            fingerprints = (None, None, None)
            with temp.open_for_read() as stream:
                sniffed_dims = _sniff_image_dimensions(stream) if clean_media_type.startswith("image/") else None
                sniffed_wav_ms = _sniff_wav_duration_ms(stream) if clean_media_type.startswith("audio/") else None
                active_budget.validate_asset_metadata(
                    media_type=clean_media_type,
                    byte_size=total_bytes,
                    metadata=meta_dict,
                    sniffed_image_dims=sniffed_dims,
                    sniffed_audio_ms=sniffed_wav_ms,
                )
                if self._fingerprint_row(record.asset_digest) is None:
                    fingerprints = _fingerprint_asset(stream, record.media_type, active_budget)

            with self.state_repo.transaction() as conn:
                existing = conn.execute(
                    "SELECT * FROM multimodal_assets WHERE asset_digest = ?", (record.asset_digest,),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO multimodal_assets (
                            asset_digest, artifact_id, media_type, byte_size, metadata_json, rights_json,
                            parent_digest, transform_fingerprint, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.asset_digest, record.artifact_id, record.media_type, record.byte_size,
                            canonical_json(record.metadata), canonical_json(record.rights),
                            record.parent_digest, record.transform_fingerprint, record.created_at,
                        ),
                    )
                elif existing["byte_size"] != record.byte_size or existing["artifact_id"] != record.artifact_id:
                    raise StudioError("DF618", f"Asset digest collision with mismatched metadata: {record.asset_digest}")
                elif existing["parent_digest"] is None and record.parent_digest is not None:
                    conn.execute(
                        "UPDATE multimodal_assets SET parent_digest = ? WHERE asset_digest = ?",
                        (record.parent_digest, record.asset_digest),
                    )

                conn.executemany(
                    """
                    INSERT OR IGNORE INTO asset_lineage_edges (child_digest, parent_digest, created_at)
                    VALUES (?, ?, ?)
                    """,
                    ((record.asset_digest, parent, record.created_at) for parent in record.parent_digests),
                )
                _, unverified = self._resolve_lineage(record.asset_digest, {})
                conn.executemany(
                    "INSERT OR IGNORE INTO asset_fingerprints (asset_digest, lineage_unverified_root) VALUES (?, 1)",
                    ((root,) for root in unverified),
                )
                if existing is None or existing["media_type"] == record.media_type:
                    self._save_fingerprints(conn, record.asset_digest, fingerprints, segment, existing)
                self.artifact_store.publish_atomic(temp, artifact_id=record.artifact_id)
                stored = self.get_asset(record.asset_digest)
                assert stored is not None
                return stored
        finally:
            temp.discard()

    def _fingerprint_row(self, digest: str) -> sqlite3.Row | None:
        return self.state_repo._connection.execute(
            "SELECT * FROM asset_fingerprints WHERE asset_digest = ? AND lineage_unverified_root = 0",
            (digest,),
        ).fetchone()

    def _save_fingerprints(
        self, conn: sqlite3.Connection, digest: str, fingerprints: tuple[str | None, str | None, str | None],
        segment: _AudioSegment, existing: sqlite3.Row | None,
    ) -> None:
        previous = self._fingerprint_row(digest)
        if previous is not None:
            previous_segment = (previous["source_media_digest"], previous["segment_start_ms"], previous["segment_end_ms"])
        elif existing is not None and existing["media_type"].startswith("audio/"):
            previous_segment = _legacy_audio_segment(json.loads(existing["metadata_json"]))
        else:
            previous_segment = (None, None, None)
        old_source, old_start, old_end = previous_segment
        source, start, end = segment
        if any(old is not None and new is not None and old != new for old, new in zip(previous_segment, segment)):
            raise StudioError("DF618", f"Conflicting audio segment provenance for asset {digest}")
        segment = (
            old_source if old_source is not None else source,
            old_start if old_start is not None else start,
            old_end if old_end is not None else end,
        )
        conn.execute(
            """
            INSERT INTO asset_fingerprints (
                asset_digest, perceptual_hash, audio_fingerprint, text_shingle_sig,
                source_media_digest, segment_start_ms, segment_end_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (asset_digest) DO UPDATE SET
                perceptual_hash = COALESCE(asset_fingerprints.perceptual_hash, excluded.perceptual_hash),
                audio_fingerprint = COALESCE(asset_fingerprints.audio_fingerprint, excluded.audio_fingerprint),
                text_shingle_sig = COALESCE(asset_fingerprints.text_shingle_sig, excluded.text_shingle_sig),
                source_media_digest = excluded.source_media_digest,
                segment_start_ms = excluded.segment_start_ms,
                segment_end_ms = excluded.segment_end_ms,
                lineage_unverified_root = 0
            """,
            (digest, *fingerprints, *segment),
        )

    def build_bundle(
        self,
        samples: Sequence[MultimodalSample],
        *,
        modality: BundleModality,
        budget: DecodeBudget | None = None,
        max_samples_per_shard: int = 10_000,
    ) -> MultimodalBundleManifest:
        if modality not in VALID_BUNDLE_MODALITIES:
            raise StudioError("DF618", f"Unsupported bundle modality: {modality!r}")
        if not samples:
            raise StudioError("DF618", "Cannot build multimodal bundle from empty samples")
        _positive_int(max_samples_per_shard, "max_samples_per_shard")
        active_budget = budget or DecodeBudget()

        seen_samples: set[str] = set()
        group_splits: dict[str, set[str]] = {}
        digest_splits: dict[str, set[str]] = {}
        split_counts: dict[str, int] = {split: 0 for split in VALID_BUNDLE_SPLITS}

        asset_cache: dict[str, MultimodalAssetRecord] = {}
        bundle_assets_by_key: dict[str, BundleAssetEntry] = {}
        unique_asset_bytes: dict[str, int] = {}

        for sample in samples:
            if not isinstance(sample, MultimodalSample):
                raise StudioError("DF618", "All items in samples must be MultimodalSample instances")
            if sample.sample_id in seen_samples:
                raise StudioError("DF618", f"Duplicate sample_id in bundle: {sample.sample_id!r}")
            seen_samples.add(sample.sample_id)
            split_counts[sample.split] = split_counts.get(sample.split, 0) + 1

            groups = group_splits.setdefault(sample.split_group, set())
            groups.add(sample.split)
            if len(groups) > 1:
                raise StudioError(
                    "DF618",
                    f"Split leakage detected for split_group {sample.split_group!r}: {sorted(groups)}",
                )

            for asset_digest, rel_path in sample.asset_refs:
                asset_rec = asset_cache.get(asset_digest)
                if asset_rec is None:
                    asset_rec = self.get_asset(asset_digest)
                    if asset_rec is None:
                        raise StudioError("DF618", f"Unregistered asset_digest referenced in bundle: {asset_digest}")
                    if not self.artifact_store.exists(ArtifactRef(asset_rec.artifact_id, asset_rec.asset_digest)):
                        raise StudioError("DF618", f"Asset bytes missing from ArtifactStore: {asset_digest}")
                    active_budget.validate_asset_metadata(
                        media_type=asset_rec.media_type,
                        byte_size=asset_rec.byte_size,
                        metadata=asset_rec.metadata,
                    )
                    asset_cache[asset_digest] = asset_rec
                    unique_asset_bytes[asset_digest] = asset_rec.byte_size

                d_splits = digest_splits.setdefault(asset_digest, set())
                d_splits.add(sample.split)
                if len(d_splits) > 1:
                    raise StudioError(
                        "DF618",
                        f"Split leakage detected for asset_digest {asset_digest}: {sorted(d_splits)}",
                    )

                key = destination_key(rel_path)
                existing_entry = bundle_assets_by_key.get(key)
                if existing_entry is not None:
                    if existing_entry.asset_digest != asset_digest:
                        raise StudioError(
                            "DF618",
                            f"Path collision for {rel_path!r} between {existing_entry.asset_digest} and {asset_digest}",
                        )
                else:
                    bundle_assets_by_key[key] = BundleAssetEntry(
                        rel_path=rel_path,
                        asset_digest=asset_digest,
                        artifact_id=asset_rec.artifact_id,
                        media_type=asset_rec.media_type,
                        byte_size=asset_rec.byte_size,
                        split=sample.split,
                        split_group=sample.split_group,
                        parent_digest=asset_rec.parent_digest,
                    )

        with self.state_repo.transaction("DEFERRED") as conn:
            lineage_data_version = conn.execute("PRAGMA data_version").fetchone()[0]
            lineage_roots, unverified_lineage_roots = self._bundle_lineage(digest_splits)

        total_asset_bytes = sum(unique_asset_bytes.values())
        if total_asset_bytes > active_budget.max_bundle_bytes:
            raise StudioError(
                "DF618",
                f"Total bundle asset bytes {total_asset_bytes} exceeds max_bundle_bytes={active_budget.max_bundle_bytes}",
            )

        shards: list[BundleShardRecord] = []
        current_rows: list[bytes] = []
        current_bytes = 0
        current_splits: dict[str, int] = {}

        def _flush_shard() -> None:
            nonlocal current_rows, current_bytes, current_splits
            if not current_rows:
                return
            shard_idx = len(shards)
            shard_rel = f"shards/shard-{shard_idx:05d}.jsonl"
            temp = self.artifact_store.put_temp()
            hasher = hashlib.sha256()
            byte_count = 0
            try:
                for line_bytes in current_rows:
                    hasher.update(line_bytes)
                    temp.write(line_bytes)
                    byte_count += len(line_bytes)
                temp.close()
                shard_hex = hasher.hexdigest()
                shard_ref = self.artifact_store.publish_atomic(temp, artifact_id=f"mm-shard:{shard_hex}")
            finally:
                temp.discard()
            shards.append(
                BundleShardRecord(
                    rel_path=shard_rel,
                    artifact_id=shard_ref.artifact_id,
                    sha256=shard_ref.content_hash,
                    byte_size=byte_count,
                    sample_count=len(current_rows),
                    split_counts=dict(current_splits),
                )
            )
            current_rows = []
            current_bytes = 0
            current_splits = {}

        for sample in samples:
            encoded_line = (json.dumps(sample.to_dict(), ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
            if len(encoded_line) > active_budget.max_shard_bytes:
                raise StudioError(
                    "DF618",
                    f"Single JSONL sample {sample.sample_id!r} exceeds max_shard_bytes={active_budget.max_shard_bytes}",
                )
            if current_rows and (
                len(current_rows) >= max_samples_per_shard
                or current_bytes + len(encoded_line) > active_budget.max_shard_bytes
            ):
                _flush_shard()
            current_rows.append(encoded_line)
            current_bytes += len(encoded_line)
            current_splits[sample.split] = current_splits.get(sample.split, 0) + 1
        _flush_shard()

        ordered_assets = tuple(sorted(bundle_assets_by_key.values(), key=lambda entry: entry.rel_path))
        ordered_shards = tuple(shards)
        digest_version = 2 if any(a.parent_digest for a in ordered_assets) else 1
        bundle_digest = _compute_bundle_digest(
            schema_version=BUNDLE_SCHEMA_VERSION,
            modality=modality,
            shards=ordered_shards,
            assets=ordered_assets,
            split_counts=split_counts,
            total_asset_bytes=total_asset_bytes,
            digest_version=digest_version,
        )
        digest_hex = bundle_digest.split(":", 1)[1]
        bundle_id = f"mmb-{digest_hex[:16]}"
        manifest_artifact_id = f"mm-manifest:{digest_hex}"
        created_at = utc_now_iso()

        manifest = MultimodalBundleManifest(
            bundle_id=bundle_id,
            schema_version=BUNDLE_SCHEMA_VERSION,
            modality=modality,
            bundle_digest=bundle_digest,
            manifest_artifact_id=manifest_artifact_id,
            shards=ordered_shards,
            assets=ordered_assets,
            split_counts=split_counts,
            total_asset_bytes=total_asset_bytes,
            created_at=created_at,
            digest_version=digest_version,
            lineage_roots=lineage_roots,
            unverified_lineage_roots=unverified_lineage_roots,
        )

        # Idempotent return when exact same bundle content was already published.
        existing_row = self.state_repo._connection.execute(
            "SELECT * FROM multimodal_bundles WHERE bundle_id = ?",
            (bundle_id,),
        ).fetchone()
        if existing_row is not None:
            if existing_row["bundle_digest"] != bundle_digest:
                raise StudioError("DF618", f"Bundle ID collision with different digest: {bundle_id}")
            return self.load_bundle(bundle_id)

        shard_artifact_ids_json = json.dumps(
            [shard.artifact_id for shard in manifest.shards],
            ensure_ascii=False,
        )
        # Two-Phase Commit Phase 1 (Prepare): persist durable commit-intent journal before
        # publishing manifest artifact and inserting committed bundle rows.
        with self.state_repo.transaction() as conn:
            conn.execute(
                """
                INSERT INTO multimodal_bundle_commits (
                    bundle_id, bundle_digest, manifest_artifact_id,
                    shard_artifact_ids_json, commit_state, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'preparing', ?, ?)
                ON CONFLICT(bundle_id) DO UPDATE SET
                    bundle_digest = excluded.bundle_digest,
                    manifest_artifact_id = excluded.manifest_artifact_id,
                    shard_artifact_ids_json = excluded.shard_artifact_ids_json,
                    commit_state = 'preparing',
                    updated_at = excluded.updated_at
                """,
                (
                    manifest.bundle_id,
                    manifest.bundle_digest,
                    manifest.manifest_artifact_id,
                    shard_artifact_ids_json,
                    manifest.created_at,
                    manifest.created_at,
                ),
            )

        manifest_bytes = (json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        try:
            temp_manifest = self.artifact_store.put_temp()
            try:
                temp_manifest.write(manifest_bytes)
                temp_manifest.close()
                self.artifact_store.publish_atomic(temp_manifest, artifact_id=manifest_artifact_id)
            finally:
                temp_manifest.discard()

            # Two-Phase Commit Phase 2 (Commit): commit SQLite bundle index and mark journal committed
            # in a single SQLite transaction.
            committed_at = utc_now_iso()
            with self.state_repo.transaction() as conn:
                if conn.execute("PRAGMA data_version").fetchone()[0] != lineage_data_version:
                    self._bundle_lineage(digest_splits)
                conn.execute(
                    """
                    INSERT INTO multimodal_bundles (
                        bundle_id, schema_version, modality, bundle_digest,
                        manifest_artifact_id, shard_count, sample_count, total_asset_bytes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        manifest.bundle_id,
                        manifest.schema_version,
                        manifest.modality,
                        manifest.bundle_digest,
                        manifest.manifest_artifact_id,
                        len(manifest.shards),
                        len(samples),
                        manifest.total_asset_bytes,
                        manifest.created_at,
                    ),
                )
                for asset_entry in manifest.assets:
                    conn.execute(
                        """
                        INSERT INTO multimodal_bundle_assets (
                            bundle_id, asset_digest, rel_path, split, split_group
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            manifest.bundle_id,
                            asset_entry.asset_digest,
                            asset_entry.rel_path,
                            asset_entry.split,
                            asset_entry.split_group,
                        ),
                    )
                conn.execute(
                    """
                    UPDATE multimodal_bundle_commits
                    SET commit_state = 'committed', updated_at = ?
                    WHERE bundle_id = ?
                    """,
                    (committed_at, manifest.bundle_id),
                )
        except Exception:
            try:
                aborted_at = utc_now_iso()
                with self.state_repo.transaction() as conn:
                    conn.execute(
                        """
                        UPDATE multimodal_bundle_commits
                        SET commit_state = 'aborted', updated_at = ?
                        WHERE bundle_id = ? AND commit_state = 'preparing'
                        """,
                        (aborted_at, manifest.bundle_id),
                    )
            except (sqlite3.Error, OSError) as abort_exc:
                logging.getLogger(__name__).debug(
                    "Best-effort bundle commit abort failed for %s: %s",
                    manifest.bundle_id,
                    abort_exc,
                )
            raise
        return manifest

    def load_bundle(self, bundle_id: str) -> MultimodalBundleManifest:
        clean_id = require_text(bundle_id, "bundle_id", max_chars=128)
        row = self.state_repo._connection.execute(
            "SELECT * FROM multimodal_bundles WHERE bundle_id = ?",
            (clean_id,),
        ).fetchone()
        if row is None:
            raise StudioError("DF102", f"Unknown multimodal bundle: {clean_id}")
        ref = ArtifactRef(row["manifest_artifact_id"], "")
        try:
            with self.artifact_store.open(ref) as stream:
                raw = json.load(stream)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise StudioError("DF618", f"Corrupt or missing bundle manifest for {clean_id}: {exc}") from exc
        manifest = MultimodalBundleManifest.from_dict(raw)
        if manifest.bundle_id != clean_id or manifest.bundle_digest != row["bundle_digest"]:
            raise StudioError("DF618", f"Bundle manifest mismatch against SQLite index for {clean_id}")
        return manifest

    def verify_bundle(self, bundle_id: str) -> dict[str, Any]:
        manifest = self.load_bundle(bundle_id)
        for shard in manifest.shards:
            ref = ArtifactRef(shard.artifact_id, shard.sha256)
            try:
                with self.artifact_store.open(ref) as stream:
                    digest, size = _stream_hash_and_size(stream)
            except (OSError, ValueError) as exc:
                raise StudioError("DF618", f"Missing or unreadable bundle shard {shard.rel_path}: {exc}") from exc
            if digest != shard.sha256 or size != shard.byte_size:
                raise StudioError("DF618", f"Bundle shard integrity mismatch for {shard.rel_path}")

        db_assets = {
            row["rel_path"]: (row["asset_digest"], row["split"], row["split_group"])
            for row in self.state_repo._connection.execute(
                "SELECT rel_path, asset_digest, split, split_group FROM multimodal_bundle_assets WHERE bundle_id = ?",
                (manifest.bundle_id,),
            ).fetchall()
        }
        manifest_assets = {
            a.rel_path: (a.asset_digest, a.split, a.split_group)
            for a in manifest.assets
        }
        if db_assets != manifest_assets:
            raise StudioError("DF618", f"Bundle SQLite asset table disagrees with manifest for {manifest.bundle_id}")

        for asset in manifest.assets:
            ref = ArtifactRef(asset.artifact_id, asset.asset_digest)
            try:
                with self.artifact_store.open(ref) as stream:
                    digest, size = _stream_hash_and_size(stream)
            except (OSError, ValueError) as exc:
                raise StudioError("DF618", f"Missing or unreadable bundle asset {asset.rel_path}: {exc}") from exc
            if digest != asset.asset_digest or size != asset.byte_size:
                raise StudioError("DF618", f"Bundle asset integrity mismatch for {asset.rel_path}")

        return {
            "ok": True,
            "bundle_id": manifest.bundle_id,
            "bundle_digest": manifest.bundle_digest,
            "modality": manifest.modality,
            "shard_count": len(manifest.shards),
            "asset_count": len(manifest.assets),
            "total_asset_bytes": manifest.total_asset_bytes,
            "split_counts": dict(manifest.split_counts),
        }

    def iter_bundle_samples(self, bundle_id: str) -> Iterator[dict[str, Any]]:
        manifest = self.load_bundle(bundle_id)
        for shard in manifest.shards:
            with self.artifact_store.open(ArtifactRef(shard.artifact_id, shard.sha256)) as stream:
                for raw_line in stream:
                    line = raw_line.strip()
                    if line:
                        yield json.loads(line.decode("utf-8"))

    def _audit_asset_signals(self, digest: str, roots: frozenset[str]) -> _AssetSignals:
        row = self._fingerprint_row(digest)
        if row is not None:
            image, audio, text_sig = row["perceptual_hash"], row["audio_fingerprint"], row["text_shingle_sig"]
            segment = (row["source_media_digest"], row["segment_start_ms"], row["segment_end_ms"])
        else:
            # Pre-migration assets have no cached fingerprints. Read them with the same budgets.
            asset = self.get_asset(digest)
            if asset is None:
                raise StudioError("DF618", f"Unregistered asset referenced by bundle: {digest}")
            try:
                with self.artifact_store.open(ArtifactRef(asset.artifact_id, digest)) as stream:
                    image, audio, text_sig = _fingerprint_asset(stream, asset.media_type, DecodeBudget())
            except (OSError, ValueError) as exc:
                raise StudioError("DF618", f"Missing or unreadable bundle asset {digest}") from exc
            segment = (None, None, None)
            if asset.media_type.startswith("audio/"):
                segment = _legacy_audio_segment(asset.metadata)
        return _AssetSignals(roots, image, audio, frozenset(json.loads(text_sig)) if text_sig else frozenset(), segment)

    def audit_split_leakage(
        self,
        bundle_id: str,
        *,
        cross_bundle_ids: Sequence[str] | None = None,
        fail_on_leakage: bool = False,
    ) -> dict[str, Any]:
        """Audit all differing splits in the selected bundle set, using current lineage."""
        primary = require_text(bundle_id, "bundle_id", max_chars=128)
        if cross_bundle_ids is None:
            cross_bundle_ids = ()
        if not isinstance(cross_bundle_ids, Sequence) or isinstance(cross_bundle_ids, (str, bytes, bytearray)):
            raise StudioError("DF618", "cross_bundle_ids must be a sequence of bundle IDs")
        peers = {require_text(item, "cross_bundle_ids", max_chars=128) for item in cross_bundle_ids}
        assets_by_split: dict[str, list[tuple[str, str]]] = defaultdict(list)
        text_by_split: dict[str, list[tuple[dict[str, str], frozenset[int], str]]] = defaultdict(list)
        lineage_cache: dict[str, _Lineage] = {}
        signals: dict[str, _AssetSignals] = {}
        unverified_roots: set[str] = set()

        with self.state_repo.transaction("DEFERRED") as conn:
            if "*" in peers:
                peers.remove("*")
                peers.update(row["bundle_id"] for row in conn.execute("SELECT bundle_id FROM multimodal_bundles"))
            bundle_ids = [primary, *sorted(peers - {primary})]
            for selected in bundle_ids:
                manifest = self.load_bundle(selected)
                for asset in sorted({(entry.asset_digest, entry.split) for entry in manifest.assets}):
                    digest, split = asset
                    if digest not in signals:
                        roots, unverified = self._resolve_lineage(digest, lineage_cache)
                        unverified_roots.update(unverified)
                        signals[digest] = self._audit_asset_signals(digest, roots | unverified)
                    assets_by_split[split].append((selected, digest))
                    if shingles := signals[digest].shingles:
                        text_by_split[split].append((
                            {"bundle_id": selected, "split": split, "asset_digest": digest},
                            shingles, bundle_dedup.text_simhash(shingles),
                        ))
                for sample in self.iter_bundle_samples(selected):
                    if shingles := _sample_shingles(sample):
                        split = sample["split"]
                        text_by_split[split].append((
                            {"bundle_id": selected, "split": split, "sample_id": sample["sample_id"]},
                            shingles, bundle_dedup.text_simhash(shingles),
                        ))

        findings: list[dict[str, Any]] = []
        for left_split, right_split in combinations(VALID_BUNDLE_SPLITS, 2):
            for (left_id, left_digest), (right_id, right_digest) in product(
                assets_by_split[left_split], assets_by_split[right_split],
            ):
                left, right = signals[left_digest], signals[right_digest]
                pair = {
                    "left": {"bundle_id": left_id, "split": left_split, "asset_digest": left_digest},
                    "right": {"bundle_id": right_id, "split": right_split, "asset_digest": right_digest},
                }
                if left_digest == right_digest:
                    findings.append({"type": "exact_digest", **pair, "asset_digest": left_digest})
                    continue
                if shared := left.roots & right.roots:
                    findings.append({
                        "type": "shared_lineage_root", **pair,
                        "lineage_roots": sorted(shared - unverified_roots),
                        "unverified_lineage_roots": sorted(shared & unverified_roots),
                    })
                if left.image and right.image and bundle_dedup.fingerprints_match(left.image, right.image):
                    findings.append({"type": "perceptual_near_duplicate", **pair})
                if left.audio and right.audio:
                    distance = bundle_dedup.hamming_distance(left.audio, right.audio)
                    if distance <= bundle_dedup.NEAR_DUPLICATE_BITS:
                        findings.append({"type": "audio_near_duplicate", **pair, "hamming_distance": distance})
                if bundle_dedup.temporal_overlap(*left.segment, *right.segment):
                    findings.append({
                        "type": "temporal_overlap", **pair, "source_media_digest": left.segment[0],
                        "left_interval_ms": list(left.segment[1:]), "right_interval_ms": list(right.segment[1:]),
                    })
            for (left, left_shingles, left_simhash), (right, right_shingles, right_simhash) in product(
                text_by_split[left_split], text_by_split[right_split],
            ):
                similarity = bundle_dedup.jaccard_similarity(left_shingles, right_shingles)
                if similarity >= bundle_dedup.TEXT_JACCARD_THRESHOLD:
                    findings.append({
                        "type": "text_near_duplicate", "left": left, "right": right, "jaccard_similarity": similarity,
                        "hamming_distance": bundle_dedup.hamming_distance(left_simhash, right_simhash),
                    })

        report = {
            "bundle_id": primary, "bundle_ids": bundle_ids, "clean": not findings, "findings": findings,
            "unverified_lineage_roots": sorted(unverified_roots),
        }
        if findings and fail_on_leakage:
            raise StudioError("DF618", f"Split leakage detected in bundle audit for {primary}: {len(findings)} findings")
        return report

    def list_bundles(
        self,
        *,
        modality: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List multimodal bundles stored in this workspace without loading media bytes."""
        if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= 200):
            raise StudioError("DF618", "limit must be an integer between 1 and 200")
        clean_modality: str | None = None
        if modality is not None:
            if not isinstance(modality, str):
                raise StudioError("DF618", f"modality must be one of {VALID_BUNDLE_MODALITIES}")
            stripped = modality.strip()
            if stripped:
                if stripped not in VALID_BUNDLE_MODALITIES:
                    raise StudioError("DF618", f"modality must be one of {VALID_BUNDLE_MODALITIES}")
                clean_modality = stripped

        query = (
            "SELECT bundle_id, schema_version, modality, bundle_digest, "
            "manifest_artifact_id, shard_count, sample_count, total_asset_bytes, created_at "
            "FROM multimodal_bundles"
        )
        params: list[Any] = []
        if clean_modality is not None:
            query += " WHERE modality = ?"
            params.append(clean_modality)
        query += " ORDER BY created_at DESC, bundle_id DESC LIMIT ?"
        params.append(limit)
        rows = self.state_repo._connection.execute(query, params).fetchall()
        return [
            {
                "bundle_id": row["bundle_id"],
                "schema_version": row["schema_version"],
                "modality": row["modality"],
                "bundle_digest": row["bundle_digest"],
                "manifest_artifact_id": row["manifest_artifact_id"],
                "shard_count": int(row["shard_count"]),
                "sample_count": int(row["sample_count"]),
                "total_asset_bytes": int(row["total_asset_bytes"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def list_assets(
        self,
        *,
        media_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List registered multimodal asset metadata rows without reading asset payloads."""
        if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= 500):
            raise StudioError("DF618", "limit must be an integer between 1 and 500")
        clean_media_type: str | None = None
        if media_type is not None:
            if not isinstance(media_type, str):
                raise StudioError("DF618", "media_type must be a string")
            stripped = media_type.strip()
            if stripped:
                clean_media_type = require_text(stripped, "media_type", max_chars=128)

        query = (
            "SELECT asset_digest, artifact_id, media_type, byte_size, metadata_json, "
            "rights_json, parent_digest, transform_fingerprint, created_at "
            "FROM multimodal_assets"
        )
        params: list[Any] = []
        if clean_media_type is not None:
            query += " WHERE media_type = ?"
            params.append(clean_media_type)
        query += " ORDER BY created_at DESC, asset_digest DESC LIMIT ?"
        params.append(limit)
        rows = self.state_repo._connection.execute(query, params).fetchall()
        return [self._asset_from_row(row).to_dict() for row in rows]

    def materialize_readonly_view(self, bundle_id: str, destination_dir: str | Path) -> Path:
        """Expose an isolated, digest-verified read-only directory copy of a bundle."""
        self.verify_bundle(bundle_id)
        manifest = self.load_bundle(bundle_id)
        dest = _workspace_dir(destination_dir)
        for existing_ancestor in (dest, *dest.parents):
            try:
                existing_ancestor.lstat()
            except FileNotFoundError:
                continue
            try:
                reject_link_ancestors(existing_ancestor)
            except ValueError as exc:
                raise StudioError("DF618", str(exc)) from exc
            break
        if dest.exists():
            if any(dest.iterdir()):
                raise StudioError("DF618", f"Read-only bundle destination already exists and is not empty: {dest}")
        else:
            dest.mkdir(parents=True, exist_ok=True)

        created_dirs: set[Path] = {dest}

        def _ensure_parent_dir(target_file: Path) -> None:
            rel_parts = target_file.parent.relative_to(dest).parts
            cur = dest
            for part in rel_parts:
                cur = cur / part
                cur.mkdir(exist_ok=True)
                created_dirs.add(cur)

        manifest_dst = contained_destination(dest, "manifest.json")
        with self.artifact_store.open(ArtifactRef(manifest.manifest_artifact_id, "")) as src, manifest_dst.open("wb") as out:
            shutil.copyfileobj(src, out, length=_STREAM_CHUNK_BYTES)

        for shard in manifest.shards:
            shard_dst = contained_destination(dest, shard.rel_path)
            _ensure_parent_dir(shard_dst)
            with self.artifact_store.open(ArtifactRef(shard.artifact_id, shard.sha256)) as src, shard_dst.open("wb") as out:
                shutil.copyfileobj(src, out, length=_STREAM_CHUNK_BYTES)
            if os.name != "nt":
                os.chmod(shard_dst, 0o444)

        for asset in manifest.assets:
            asset_dst = contained_destination(dest, asset.rel_path)
            _ensure_parent_dir(asset_dst)
            with self.artifact_store.open(ArtifactRef(asset.artifact_id, asset.asset_digest)) as src, asset_dst.open("wb") as out:
                shutil.copyfileobj(src, out, length=_STREAM_CHUNK_BYTES)
            if os.name != "nt":
                os.chmod(asset_dst, 0o444)

        if os.name != "nt":
            os.chmod(manifest_dst, 0o444)
            # Lock subdirectories bottom-up so no writes or deletes can happen inside the view.
            for directory in sorted(created_dirs, key=lambda d: len(d.parts), reverse=True):
                os.chmod(directory, 0o555)
        return dest

    def reconcile_bundle_store(self, *, prune_orphans: bool = False) -> BundleReconcileReport:
        """Reconcile 2PC bundle commit journal against SQLite rows and ArtifactStore objects."""
        committed_rows = self.state_repo._connection.execute(
            "SELECT bundle_id, bundle_digest, manifest_artifact_id FROM multimodal_bundles ORDER BY bundle_id"
        ).fetchall()
        committed_ids = {row["bundle_id"] for row in committed_rows}

        referenced_artifacts: set[str] = set()
        corrupt_bundles: list[str] = []

        for row in committed_rows:
            bundle_id = row["bundle_id"]
            referenced_artifacts.add(row["manifest_artifact_id"])
            try:
                manifest = self.load_bundle(bundle_id)
                for shard in manifest.shards:
                    referenced_artifacts.add(shard.artifact_id)
                for asset in manifest.assets:
                    referenced_artifacts.add(asset.artifact_id)
                self.verify_bundle(bundle_id)
            except StudioError:
                corrupt_bundles.append(bundle_id)
                now = utc_now_iso()
                with self.state_repo.transaction() as conn:
                    conn.execute(
                        """
                        INSERT INTO multimodal_bundle_commits (
                            bundle_id, bundle_digest, manifest_artifact_id,
                            shard_artifact_ids_json, commit_state, created_at, updated_at
                        ) VALUES (?, ?, ?, '[]', 'corrupt', ?, ?)
                        ON CONFLICT(bundle_id) DO UPDATE SET
                            commit_state = 'corrupt',
                            updated_at = excluded.updated_at
                        """,
                        (bundle_id, row["bundle_digest"], row["manifest_artifact_id"], now, now),
                    )

        recovered_bundles: list[str] = []
        aborted_commits: list[str] = []
        orphan_candidates: list[str] = []

        pending_rows = self.state_repo._connection.execute(
            """
            SELECT bundle_id, bundle_digest, manifest_artifact_id, shard_artifact_ids_json, commit_state
            FROM multimodal_bundle_commits
            WHERE commit_state IN ('preparing', 'aborted')
            ORDER BY bundle_id
            """
        ).fetchall()

        corrupt_set = set(corrupt_bundles)
        for row in pending_rows:
            bundle_id = row["bundle_id"]
            if bundle_id in committed_ids and bundle_id not in corrupt_set:
                now = utc_now_iso()
                with self.state_repo.transaction() as conn:
                    conn.execute(
                        """
                        UPDATE multimodal_bundle_commits
                        SET commit_state = 'committed', updated_at = ?
                        WHERE bundle_id = ?
                        """,
                        (now, bundle_id),
                    )
                recovered_bundles.append(bundle_id)
                continue

            if row["commit_state"] != "aborted":
                now = utc_now_iso()
                with self.state_repo.transaction() as conn:
                    conn.execute(
                        """
                        UPDATE multimodal_bundle_commits
                        SET commit_state = 'aborted', updated_at = ?
                        WHERE bundle_id = ?
                        """,
                        (now, bundle_id),
                    )
            aborted_commits.append(bundle_id)

            candidate_ids = [row["manifest_artifact_id"]]
            try:
                shard_ids = json.loads(row["shard_artifact_ids_json"])
                if isinstance(shard_ids, list):
                    candidate_ids.extend(s for s in shard_ids if isinstance(s, str) and s)
            except json.JSONDecodeError:
                pass
            for artifact_id in candidate_ids:
                if (
                    artifact_id
                    and artifact_id not in referenced_artifacts
                    and artifact_id not in orphan_candidates
                    and self.artifact_store.exists(ArtifactRef(artifact_id, ""))
                ):
                    orphan_candidates.append(artifact_id)

        pruned_artifacts: list[str] = []
        if prune_orphans:
            for artifact_id in orphan_candidates:
                if self.artifact_store.delete_object_if_present(artifact_id):
                    pruned_artifacts.append(artifact_id)

        temp_paths = self.artifact_store.list_temp_files()
        stale_temp_files = [p.name for p in temp_paths]
        if prune_orphans and temp_paths:
            self.artifact_store.prune_temp_files()

        ok = not corrupt_bundles and (prune_orphans or (not aborted_commits and not orphan_candidates and not stale_temp_files))
        return BundleReconcileReport(
            ok=ok,
            recovered_bundles=tuple(recovered_bundles),
            aborted_commits=tuple(aborted_commits),
            corrupt_bundles=tuple(corrupt_bundles),
            orphan_artifacts=tuple(orphan_candidates),
            pruned_artifacts=tuple(pruned_artifacts),
            stale_temp_files=tuple(stale_temp_files),
        )


__all__ = [
    "BUNDLE_SCHEMA_VERSION",
    "DEFAULT_WHISPER_MAX_DURATION_MS",
    "STUDIO_MIGRATIONS_DIR",
    "AudioSttTrainingSample",
    "BundleAssetEntry",
    "BundleModality",
    "BundleReconcileReport",
    "BundleShardRecord",
    "BundleSplit",
    "ContentPartType",
    "DecodeBudget",
    "MultimodalAssetRecord",
    "MultimodalBundleManifest",
    "MultimodalBundleStore",
    "MultimodalContentPart",
    "MultimodalSample",
    "cleanup_readonly_view",
    "summarize_audio_stt_training_splits",
    "validate_audio_stt_training_manifest",
]
