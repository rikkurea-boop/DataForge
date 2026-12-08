"""Bounded, standard-library previews for assets in multimodal bundles."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import shutil
import struct
import wave
from typing import Any

from dataforge_workbench.domain.artifact import ArtifactRef

from .bundles import DecodeBudget, MultimodalBundleManifest, MultimodalBundleStore
from .models import StudioError

MAX_PREVIEW_BYTES = 262_144
_HELD_OUT_JSON_BYTES = 262_144
_INLINE_IMAGE_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp", "image/bmp"}


def build_vqa_asset_preview(
    store: MultimodalBundleStore, asset_digest: str, *, max_bytes: int = MAX_PREVIEW_BYTES,
) -> dict[str, Any]:
    if type(max_bytes) is not int or max_bytes < 1:
        raise StudioError("DF618", "max_bytes must be a positive integer")
    cap = min(max_bytes, MAX_PREVIEW_BYTES)
    asset = store.get_asset(asset_digest)
    if asset is None:
        raise StudioError("DF102", "Unknown preview asset")
    preview: dict[str, Any] = {
        "asset_digest": asset.asset_digest,
        "media_type": asset.media_type,
        "byte_size": asset.byte_size,
        "max_bytes": cap,
        "truncated": asset.byte_size > cap,
        "metadata": {
            key: asset.metadata[key]
            for key in ("width", "height", "duration_ms")
            if type(asset.metadata.get(key)) is int
        },
    }
    if preview["truncated"]:
        return preview

    try:
        # LocalArtifactStore.open pins a regular file without following links.
        with store.artifact_store.open(ArtifactRef(asset.artifact_id, asset.asset_digest)) as stream:
            data = stream.read(cap + 1)
    except (OSError, ValueError) as exc:
        raise StudioError("DF618", "Missing or unreadable preview asset") from exc
    if len(data) > cap:
        preview.update(byte_size=len(data), truncated=True)
        return preview
    if len(data) != asset.byte_size or f"sha256:{hashlib.sha256(data).hexdigest()}" != asset.asset_digest:
        raise StudioError("DF618", "Preview asset integrity mismatch")
    encoded = base64.b64encode(data).decode("ascii")
    if asset.media_type in _INLINE_IMAGE_TYPES:
        preview["data_uri"] = f"data:{asset.media_type};base64,{encoded}"
    else:
        preview["data_base64"] = encoded
    return preview


def _waveform_unavailable(reason: str, **metadata: Any) -> dict[str, Any]:
    try:
        faster_whisper = importlib.util.find_spec("faster_whisper") is not None
    except (ImportError, ValueError):
        faster_whisper = False
    return {
        "available": False,
        "reason": reason,
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "faster_whisper_available": faster_whisper,
        **metadata,
    }


def build_audio_waveform_preview(
    store: MultimodalBundleStore, asset_digest: str, *, bins: int = 128,
) -> dict[str, Any]:
    if type(bins) is not int or not 8 <= bins <= 512:
        raise StudioError("DF618", "bins must be an integer from 8 to 512")
    asset = store.get_asset(asset_digest)
    if asset is None:
        return _waveform_unavailable("asset_missing")
    metadata = {"asset_digest": asset.asset_digest, "media_type": asset.media_type}
    if type(asset.metadata.get("duration_ms")) is int:
        metadata["duration_ms"] = asset.metadata["duration_ms"]
    if not asset.media_type.startswith("audio/"):
        return _waveform_unavailable("not_audio", **metadata)
    try:
        with store.artifact_store.open(ArtifactRef(asset.artifact_id, asset.asset_digest)) as stream:
            byte_size = os.fstat(stream.fileno()).st_size
            if byte_size != asset.byte_size or byte_size > DecodeBudget().max_asset_bytes:
                return _waveform_unavailable("invalid_audio_size", **metadata)
            with wave.open(stream, "rb") as wav:
                sample_rate, channels = wav.getframerate(), wav.getnchannels()
                frame_count, width = wav.getnframes(), wav.getsampwidth()
                frame_bytes = channels * width
                if (
                    not sample_rate or not frame_count or width not in (1, 2, 3, 4)
                    or frame_bytes > 65_536 or frame_count * frame_bytes > byte_size
                ):
                    return _waveform_unavailable("unsupported_wav", **metadata)
                chunk_frames = 65_536 // frame_bytes
                full_scale = 1 << (width * 8 - 1)
                peaks: list[float] = []
                bins = min(bins, frame_count)
                for index in range(bins):
                    remaining = (index + 1) * frame_count // bins - index * frame_count // bins
                    peak = 0
                    while remaining:
                        count = min(remaining, chunk_frames)
                        data = wav.readframes(count)
                        if len(data) != count * frame_bytes:
                            return _waveform_unavailable("incomplete_wav", **metadata)
                        if width == 1:
                            chunk_peak = max(128 - min(data), max(data) - 128)
                        elif width == 3:
                            chunk_peak = max(
                                abs(int.from_bytes(data[offset:offset + 3], "little", signed=True))
                                for offset in range(0, len(data), 3)
                            )
                        else:
                            fmt = "<h" if width == 2 else "<i"
                            chunk_peak = max(abs(value) for (value,) in struct.iter_unpack(fmt, data))
                        peak = max(peak, chunk_peak)
                        remaining -= count
                    peaks.append(peak / full_scale)
    except (EOFError, OSError, ValueError, wave.Error):
        return _waveform_unavailable("unsupported_wav", **metadata)
    return {
        **metadata,
        "available": True,
        "peaks": peaks,
        "duration_ms": frame_count * 1000 / sample_rate,
        "sample_rate": sample_rate,
        "channels": channels,
    }


def _message_text(message: dict[str, Any]) -> str:
    content = message["content"]
    if isinstance(content, str):
        return content
    return "\n".join(part["text"] for part in content if part["type"] == "text")


def _json_bytes(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def fit_bundle_previews(payload: dict[str, Any], *, max_bytes: int) -> dict[str, Any]:
    """Fit optional preview bytes around the existing manifest and response envelope."""
    held_out = payload.get("held_out_samples")
    if held_out is not None:
        payload["held_out_samples"] = []
    remaining = max_bytes - _json_bytes(payload)
    if remaining < 0 and (asset := payload.get("asset_preview")) and not asset["truncated"]:
        asset.pop("data_uri", None)
        asset.pop("data_base64", None)
        asset.update(truncated=True, truncation_reason="ipc_limit")
        remaining = max_bytes - _json_bytes(payload)
    if held_out:
        for sample in held_out:
            size = _json_bytes(sample) + 1
            if size > remaining:
                break
            payload["held_out_samples"].append(sample)
            remaining -= size
    return payload


def extract_held_out_samples(
    store: MultimodalBundleStore, manifest: MultimodalBundleManifest, *, limit: int = 50,
) -> list[dict[str, Any]]:
    """Read a bounded preview of validation and test rows from shard artifacts."""
    samples: list[dict[str, Any]] = []
    remaining_bytes = _HELD_OUT_JSON_BYTES
    limit = min(limit, 50)
    if limit <= 0:
        return samples
    for shard in manifest.shards:
        if not (shard.split_counts.get("val") or shard.split_counts.get("test")):
            continue
        try:
            with store.artifact_store.open(ArtifactRef(shard.artifact_id, shard.sha256)) as stream:
                while line := stream.readline(_HELD_OUT_JSON_BYTES + 1):
                    if len(line) > _HELD_OUT_JSON_BYTES:
                        while line and not line.endswith(b"\n"):
                            line = stream.readline(_HELD_OUT_JSON_BYTES + 1)
                        continue
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row["split"] not in ("val", "test"):
                        continue
                    messages = row["messages"]
                    prompt = "\n".join(
                        _message_text(message) for message in messages if message["role"] != "assistant"
                    ).strip()
                    reference = row.get("target")
                    if reference is None:
                        reference = next(
                            (_message_text(message).strip() for message in reversed(messages) if message["role"] == "assistant"),
                            "",
                        )
                    sample = {
                        "sample_id": row["sample_id"], "split": row["split"], "messages": messages,
                        "prompt": prompt, "reference": reference, "asset_refs": row["asset_refs"],
                    }
                    size = _json_bytes(sample) + 1
                    if size <= remaining_bytes:
                        samples.append(sample)
                        remaining_bytes -= size
                    if len(samples) >= limit:
                        return samples
        except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
            raise StudioError("DF618", "Missing or corrupt held-out bundle shard") from exc
    return samples
