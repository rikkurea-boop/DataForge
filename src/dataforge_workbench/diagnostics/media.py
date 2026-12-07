from __future__ import annotations

import hashlib
import importlib.util
import json
import wave
from typing import BinaryIO

from dataforge_workbench.artifacts.record_ndjson import iter_record_ndjson
from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.media.asr import (
    FasterWhisperConfig,
    model_fingerprint,
    runtime_fingerprint,
)
from dataforge_workbench.media.errors import MediaFailure
from dataforge_workbench.media.ffmpeg import FFmpegConfig, FFmpegRuntime, validate_artifact

from .catalog import make_finding


def _verify_wav(stream: BinaryIO) -> bool:
    try:
        with wave.open(stream, "rb") as wav:
            return (
                wav.getnchannels() == 1
                and wav.getsampwidth() == 2
                and wav.getframerate() == 16000
                and wav.getcomptype() == "NONE"
                and wav.getnframes() >= 0
            )
    except (OSError, wave.Error):
        return False


def _record_id(prefix: str, payload: dict[str, object]) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return f"record:{prefix}:sha256:{hashlib.sha256(encoded).hexdigest()}"


def _integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _record_shape(record, *, asset_id: str, expected_index: int, previous_start: int) -> bool:
    metadata = record.metadata
    start = metadata.get("start_ms")
    end = metadata.get("end_ms")
    return (
        bool(record.id)
        and record.asset_id == asset_id
        and _integer(start)
        and _integer(end)
        and start >= 0
        and end >= start
        and start >= previous_start
        and metadata.get("segment_index") == expected_index
        and len(record.media_refs) == 1
    )


def _asr_record_valid(record, *, asset_id: str, expected_index: int, previous_start: int) -> bool:
    if not _record_shape(record, asset_id=asset_id, expected_index=expected_index, previous_start=previous_start):
        return False
    metadata = record.metadata
    lineage = record.lineage
    parents = lineage.get("parent_ids")
    normalized_hash = lineage.get("normalized_audio_content_hash")
    asr_identity = lineage.get("asr_identity")
    normalized_id = lineage.get("normalized_audio_artifact_id")
    if (
        parents != []
        or not isinstance(normalized_hash, str)
        or not isinstance(asr_identity, str)
        or not isinstance(normalized_id, str)
        or record.media_refs[0] != normalized_id
    ):
        return False
    payload = {
        "schema": "dataforge.asr-record.v1",
        "asset_id": record.asset_id,
        "normalized_audio_hash": normalized_hash,
        "asr_identity": asr_identity,
        "segment_index": expected_index,
        "start_ms": metadata["start_ms"],
        "end_ms": metadata["end_ms"],
        "content": record.content,
    }
    return record.id == _record_id("asr", payload)


def _verify_asr_artifact(store: ArtifactStore, artifact: Artifact, ref: ArtifactRef):
    provenance = artifact.provenance
    normalized_id = provenance.get("normalized_audio_artifact_id")
    normalized_hash = provenance.get("normalized_audio_content_hash")
    asr_identity = provenance.get("asr_identity")
    if not all(isinstance(value, str) for value in (normalized_id, normalized_hash, asr_identity)):
        return (make_finding("DF214", artifact=artifact.artifact_id),)
    expected_count = artifact.metadata.get("record_count")
    if not _integer(expected_count) or expected_count < 0:
        return (make_finding("DF214", artifact=artifact.artifact_id),)
    count = 0
    previous_start = -1
    seen: set[str] = set()
    try:
        with store.open(ref) as stream:
            for record in iter_record_ndjson(stream):
                if record.id in seen or not _asr_record_valid(
                    record, asset_id=artifact.source_asset_id or "", expected_index=count, previous_start=previous_start
                ):
                    return (make_finding("DF214", artifact=artifact.artifact_id),)
                lineage = record.lineage
                if (
                    lineage.get("normalized_audio_artifact_id") != normalized_id
                    or lineage.get("normalized_audio_content_hash") != normalized_hash
                    or lineage.get("asr_identity") != asr_identity
                ):
                    return (make_finding("DF214", artifact=artifact.artifact_id),)
                seen.add(record.id)
                previous_start = record.metadata["start_ms"]
                count += 1
    except (OSError, ValueError):
        return (make_finding("DF214", artifact=artifact.artifact_id),)
    return () if count == expected_count else (make_finding("DF214", artifact=artifact.artifact_id),)


def _verify_conversation_artifact(store: ArtifactStore, artifact: Artifact, ref: ArtifactRef):
    provenance = artifact.provenance
    parent_id = provenance.get("input_record_artifact_id")
    parent_hash = provenance.get("input_record_content_hash")
    segmenter_identity = provenance.get("segmenter_identity")
    expected_count = artifact.metadata.get("record_count")
    if (
        not all(isinstance(value, str) and value for value in (parent_id, parent_hash, segmenter_identity))
        or not _integer(expected_count)
        or expected_count < 0
    ):
        return (make_finding("DF221", artifact=artifact.artifact_id),)
    parent_ref = ArtifactRef(parent_id, parent_hash)
    try:
        if not store.exists(parent_ref) or store.hash(parent_ref) != parent_hash:
            return (make_finding("DF221", artifact=artifact.artifact_id),)
        parent_stream = store.open(parent_ref)
    except (OSError, ValueError):
        return (make_finding("DF221", artifact=artifact.artifact_id),)

    count = 0
    output_previous_start = -1
    parent_previous_start = -1
    output_seen: set[str] = set()
    parent_seen: set[str] = set()
    parent_count = 0
    parent_iter = iter_record_ndjson(parent_stream)
    try:
        with parent_stream, store.open(ref) as output_stream:
            for record in iter_record_ndjson(output_stream):
                if record.id in output_seen or not _record_shape(
                    record,
                    asset_id=artifact.source_asset_id or "",
                    expected_index=count,
                    previous_start=output_previous_start,
                ):
                    return (make_finding("DF222", artifact=artifact.artifact_id),)
                parent_ids = record.lineage.get("parent_ids")
                if (
                    record.lineage.get("stage") != "conversation_segment"
                    or record.lineage.get("segmenter_identity") != segmenter_identity
                    or not isinstance(parent_ids, list)
                    or not parent_ids
                    or any(not isinstance(item, str) for item in parent_ids)
                ):
                    return (make_finding("DF221", artifact=artifact.artifact_id),)
                parents = []
                for parent_id_value in parent_ids:
                    try:
                        parent = next(parent_iter)
                    except StopIteration:
                        return (make_finding("DF221", artifact=artifact.artifact_id),)
                    if parent.id != parent_id_value or parent.id in parent_seen:
                        return (make_finding("DF221", artifact=artifact.artifact_id),)
                    if not _asr_record_valid(
                        parent,
                        asset_id=artifact.source_asset_id or "",
                        expected_index=parent_count,
                        previous_start=parent_previous_start,
                    ):
                        return (make_finding("DF221", artifact=artifact.artifact_id),)
                    parents.append(parent)
                    parent_seen.add(parent.id)
                    parent_count += 1
                    parent_previous_start = parent.metadata["start_ms"]
                start = parents[0].metadata["start_ms"]
                end = max(parent.metadata["end_ms"] for parent in parents)
                content = "\n".join(parent.content for parent in parents)
                if (
                    record.metadata["start_ms"] != start
                    or record.metadata["end_ms"] != end
                    or record.content != content
                    or record.media_refs[0] != parents[0].media_refs[0]
                    or record.id
                    != _record_id(
                        "conversation",
                        {
                            "schema": "dataforge.conversation-record.v1",
                            "asset_id": record.asset_id,
                            "segmenter_identity": segmenter_identity,
                            "segment_index": count,
                            "parent_ids": parent_ids,
                            "start_ms": start,
                            "end_ms": end,
                            "content": content,
                        },
                    )
                ):
                    return (make_finding("DF221", artifact=artifact.artifact_id),)
                output_seen.add(record.id)
                output_previous_start = record.metadata["start_ms"]
                count += 1
            try:
                next(parent_iter)
            except StopIteration:
                pass
            else:
                return (make_finding("DF221", artifact=artifact.artifact_id),)
    except (OSError, ValueError):
        return (make_finding("DF222", artifact=artifact.artifact_id),)
    return () if count == expected_count else (make_finding("DF222", artifact=artifact.artifact_id),)


def verify_media_artifact(store: ArtifactStore, artifact: Artifact, ref: ArtifactRef):
    """Return safe findings for M4 schemas after normal byte integrity checks."""
    try:
        validate_artifact(store, artifact, ref)
    except MediaFailure:
        # Generic M2 verification already reports missing/corrupt physical bytes.
        return ()
    if artifact.schema_id == "dataforge.media.audio.wav":
        try:
            with store.open(ref) as stream:
                valid = _verify_wav(stream)
        except OSError:
            valid = False
        return () if valid else (make_finding("DF206", artifact=artifact.artifact_id),)
    if artifact.schema_id != "dataforge.record.ndjson":
        return ()
    conversation = "segmenter_identity" in artifact.provenance
    return _verify_conversation_artifact(store, artifact, ref) if conversation else _verify_asr_artifact(store, artifact, ref)


def media_doctor(*, ffmpeg="ffmpeg", ffprobe="ffprobe", model_path=None, device="cpu", compute_type="int8"):
    """Read-only optional M4 runtime checks; no model load or transcription."""
    findings = []
    data: dict[str, object] = {"network_required": False, "device": device, "compute_type": compute_type}
    try:
        runtime = FFmpegRuntime.discover(FFmpegConfig(ffmpeg, ffprobe))
        data.update({
            "ffmpeg_fingerprint": runtime.fingerprint,
            "ffmpeg_version_label": runtime.ffmpeg_version_label,
            "ffprobe_version_label": runtime.ffprobe_version_label,
        })
    except MediaFailure as exc:
        findings.append(exc.finding())
    if device not in {"cpu", "cuda"} or not compute_type:
        findings.append(make_finding("DF211", evidence={"device": device, "compute_type": compute_type}))
    if importlib.util.find_spec("faster_whisper") is None or importlib.util.find_spec("ctranslate2") is None:
        findings.append(make_finding("DF210", evidence={"backend_id": "faster-whisper"}))
    else:
        try:
            data["asr_runtime_fingerprint"] = runtime_fingerprint()
        except MediaFailure as exc:
            findings.append(exc.finding())
    if model_path is None:
        findings.append(make_finding("DF211", evidence={"backend_id": "faster-whisper"}))
    else:
        try:
            config = FasterWhisperConfig(model_path=model_path, device=device, compute_type=compute_type)
            data["asr_model_fingerprint"] = model_fingerprint(config.model_path)
        except MediaFailure as exc:
            findings.append(exc.finding())
        except ValueError:
            findings.append(make_finding("DF211", evidence={"backend_id": "faster-whisper"}))
    from dataforge_workbench.diagnostics.report import DiagnosticReport

    return DiagnosticReport.build("doctor --media", data=data, findings=tuple(findings))
