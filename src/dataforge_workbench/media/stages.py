from __future__ import annotations

import hashlib
import json
import math
import unicodedata
import uuid
from collections.abc import Iterable, Iterator
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from dataforge_workbench.artifacts.record_ndjson import RecordNDJSONWriter
from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.record import Record
from dataforge_workbench.pipeline.resources import (
    BatchPolicy,
    CachePolicy,
    IOContract,
    ResourceSpec,
    StageSpec,
)
from dataforge_workbench.pipeline.signatures import compute_stage_signature
from dataforge_workbench.pipeline.stage import ProcessingStage, StageContext

from .asr import ASRBackend, ASRDecodingConfig, FasterWhisperConfig, asr_identity
from .errors import MediaFailure
from .ffmpeg import (
    FFmpegConfig,
    FFmpegRuntime,
    close_quietly,
    copy_artifact_to_path,
    normalize_audio,
    probe_audio,
    publish_file,
    temp_directory,
    validate_artifact,
    validate_wav,
)
from .models import MediaSourceInput, PublishedMediaArtifact, RecordArtifact


def _one(inputs: Iterable[object]) -> object:
    iterator = iter(inputs)
    try:
        item = next(iterator)
    except StopIteration as exc:
        raise MediaFailure("DF200", {}) from exc
    try:
        next(iterator)
    except StopIteration:
        return item
    raise MediaFailure("DF200", {})


def _stage_signature(stage_class: str, stage_version: str, config: dict[str, object], input_hashes: list[str]) -> str:
    return compute_stage_signature(
        stage_class=stage_class,
        stage_version=stage_version,
        non_secret_config=config,
        schema_version="1",
        input_dependency_hashes=input_hashes,
    )


def _publish_artifact(store: ArtifactStore, path: Path, *, artifact_id: str, media_type: str, schema_id: str,
                      schema_version: str, source_asset_id: str, stage_signature: str,
                      metadata: dict[str, object], provenance: dict[str, object]) -> tuple[Artifact, ArtifactRef]:
    ref = publish_file(store, path, artifact_id=artifact_id)
    artifact = Artifact(
        artifact_id=artifact_id,
        content_hash=ref.content_hash,
        size_bytes=store.stat(ref).size_bytes,
        media_type=media_type,
        schema_id=schema_id,
        schema_version=schema_version,
        producer_stage_signature=stage_signature,
        source_asset_id=source_asset_id,
        metadata=metadata,
        provenance=provenance,
    )
    validate_artifact(store, artifact, ref)
    return artifact, ref


class AudioExtractStage(ProcessingStage):
    def __init__(self, store: ArtifactStore, config: FFmpegConfig | None = None, runtime: FFmpegRuntime | None = None):
        self.store = store
        self.config = config or FFmpegConfig()
        self._runtime = runtime

    @property
    def runtime(self) -> FFmpegRuntime:
        if self._runtime is None:
            self._runtime = FFmpegRuntime.discover(self.config)
        return self._runtime

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="audio_extract",
            stage_class="dataforge.media.AudioExtractStage",
            stage_version="1",
            input=IOContract("dataforge.media_source", "1", ("asset", "artifact", "ref")),
            output=IOContract("dataforge.normalized_audio_artifact", "1", ("source_asset_id", "artifact", "ref")),
            resources=ResourceSpec(cpu=1.0, memory_mb=512, gpu=0, gpu_memory_mb=None, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, source: MediaSourceInput) -> str:
        return _stage_signature(
            self.spec.stage_class,
            self.spec.stage_version,
            {
                "contract": "m4-audio-v1",
                "ffmpeg_fingerprint": self.runtime.fingerprint,
                "audio_stream_index": self.config.audio_stream_index,
                "output_container": "wav",
                "output_codec": "pcm_s16le",
                "output_sample_rate_hz": 16000,
                "output_channels": 1,
                "output_sample_format": "s16",
                "output_schema_id": "dataforge.media.audio.wav",
                "output_schema_version": "1",
            },
            [source.ref.content_hash],
        )

    def validate_input(self, item: MediaSourceInput, ctx: StageContext) -> None:
        del ctx
        if not isinstance(item, MediaSourceInput) or not item.asset.id or item.asset.content_hash != item.ref.content_hash:
            raise MediaFailure("DF200", {})
        if item.artifact.source_asset_id not in {None, item.asset.id}:
            raise MediaFailure("DF200", {"artifact_id": item.artifact.artifact_id})
        validate_artifact(self.store, item.artifact, item.ref)

    def process(self, inputs: Iterable[MediaSourceInput], ctx: StageContext) -> Iterator[PublishedMediaArtifact]:
        del ctx
        source = _one(inputs)
        if not isinstance(source, MediaSourceInput):
            raise MediaFailure("DF200", {})
        self.validate_input(source, StageContext())
        stage_signature = self.signature(source)
        with temp_directory() as directory:
            input_path = Path(directory) / "source.bin"
            output_path = Path(directory) / "normalized.wav"
            copy_artifact_to_path(self.store, source.ref, input_path)
            _probe, stream_index = probe_audio(input_path, self.config)
            normalize_audio(input_path, output_path, stream_index, self.config)
            validate_wav(output_path)
            artifact, ref = _publish_artifact(
                self.store,
                output_path,
                artifact_id=f"media-audio:{uuid.uuid4().hex}",
                media_type="audio/wav",
                schema_id="dataforge.media.audio.wav",
                schema_version="1",
                source_asset_id=source.asset.id,
                stage_signature=stage_signature,
                metadata={"sample_rate_hz": 16000, "channels": 1, "sample_width_bytes": 2, "selected_audio_stream_index": stream_index},
                provenance={"source_artifact_id": source.artifact.artifact_id, "source_content_hash": source.ref.content_hash,
                            "ffmpeg_fingerprint": self.runtime.fingerprint, "audio_extract_contract": "m4-audio-v1"},
            )
        yield PublishedMediaArtifact(source_asset_id=source.asset.id, artifact=artifact, ref=ref)


def _timestamp(value: object) -> int:
    try:
        decimal = Decimal(str(value))
    except Exception as exc:
        raise MediaFailure("DF213", {}) from exc
    if not decimal.is_finite() or decimal < 0:
        raise MediaFailure("DF213", {})
    return int((decimal * Decimal(1000)).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def _record_id(payload: dict[str, object], prefix: str) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return f"record:{prefix}:sha256:{hashlib.sha256(encoded).hexdigest()}"


class ASRStage(ProcessingStage):
    def __init__(self, store: ArtifactStore, backend: ASRBackend, config: FasterWhisperConfig | None = None,
                 decoding: ASRDecodingConfig | None = None, decoding_config: ASRDecodingConfig | None = None):
        self.store = store
        self.backend = backend
        backend_config = getattr(backend, "config", None)
        self.config = config or backend_config
        if self.config is None:
            raise ValueError("ASRStage requires FasterWhisperConfig")
        self.decoding = decoding or decoding_config or ASRDecodingConfig()

    @property
    def spec(self) -> StageSpec:
        resources = ResourceSpec(
            cpu=float(self.config.cpu_threads) if self.config.device == "cpu" else 2.0,
            memory_mb=self.config.memory_mb,
            gpu=0 if self.config.device == "cpu" else 1,
            gpu_memory_mb=self.config.gpu_memory_mb,
            network=False,
        )
        return StageSpec(
            name="asr",
            stage_class="dataforge.media.ASRStage",
            stage_version="1",
            input=IOContract("dataforge.normalized_audio_artifact", "1", ("source_asset_id", "artifact", "ref")),
            output=IOContract("dataforge.record_artifact", "1", ("source_asset_id", "artifact", "ref", "record_count")),
            resources=resources,
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    @property
    def identity(self) -> str:
        return asr_identity(self.backend, self.config, self.decoding)

    def signature(self, source: PublishedMediaArtifact) -> str:
        return _stage_signature(
            self.spec.stage_class,
            self.spec.stage_version,
            {
                "contract": "m4-asr-v1", "backend_id": self.backend.backend_id,
                "runtime_fingerprint": self.backend.runtime_fingerprint, "model_fingerprint": self.backend.model_fingerprint,
                "device": self.config.device, "compute_type": self.config.compute_type,
                "decoding": self.decoding.identity(), "record_schema_id": "dataforge.record.ndjson",
                "record_schema_version": "1", "timestamp_rounding": "decimal-string-ms-half-up-v1",
            },
            [source.ref.content_hash],
        )

    def validate_input(self, item: PublishedMediaArtifact, ctx: StageContext) -> None:
        del ctx
        if not isinstance(item, PublishedMediaArtifact) or not item.source_asset_id:
            raise MediaFailure("DF206", {})
        if item.artifact.source_asset_id != item.source_asset_id:
            raise MediaFailure("DF206", {"artifact_id": item.artifact.artifact_id})
        if item.artifact.media_type != "audio/wav" or item.artifact.schema_id != "dataforge.media.audio.wav" or item.artifact.schema_version != "1":
            raise MediaFailure("DF206", {"artifact_id": item.artifact.artifact_id})
        validate_artifact(self.store, item.artifact, item.ref)

    def process(self, inputs: Iterable[PublishedMediaArtifact], ctx: StageContext) -> Iterator[RecordArtifact]:
        del ctx
        source = _one(inputs)
        if not isinstance(source, PublishedMediaArtifact):
            raise MediaFailure("DF206", {})
        self.validate_input(source, StageContext())
        stage_signature = self.signature(source)
        with temp_directory() as directory:
            audio_path = Path(directory) / "audio.wav"
            copy_artifact_to_path(self.store, source.ref, audio_path)
            audio_duration_ms = validate_wav(audio_path)
            try:
                result = self.backend.transcribe(audio_path, config=self.decoding)
            except MediaFailure:
                raise
            except Exception as exc:
                raise MediaFailure("DF212", {}) from exc
            temp = self.store.put_temp()
            writer = RecordNDJSONWriter(temp)
            previous_start = -1
            try:
                for segment in result.segments:
                    text = unicodedata.normalize("NFC", segment.text).replace("\r\n", "\n").replace("\r", "\n").strip()
                    if not text:
                        continue
                    start_ms = _timestamp(segment.start_seconds)
                    end_ms = _timestamp(segment.end_seconds)
                    if end_ms < start_ms or start_ms < previous_start or end_ms > audio_duration_ms + 50:
                        raise MediaFailure("DF213", {})
                    previous_start = start_ms
                    language = self.decoding.language or result.language
                    language_source = "configured" if self.decoding.language else ("detected" if result.language else "unknown")
                    probability = result.language_probability if language_source == "detected" and result.language_probability is not None and 0 <= result.language_probability <= 1 else None
                    metadata: dict[str, object] = {
                        "start_ms": start_ms, "end_ms": end_ms, "segment_index": writer.count,
                        "language": language, "language_source": language_source,
                    }
                    if probability is not None and math.isfinite(probability):
                        metadata["language_probability"] = probability
                    payload = {
                        "schema": "dataforge.asr-record.v1", "asset_id": source.source_asset_id,
                        "normalized_audio_hash": source.ref.content_hash, "asr_identity": self.identity,
                        "segment_index": writer.count, "start_ms": start_ms, "end_ms": end_ms, "content": text,
                    }
                    record = Record(
                        id=_record_id(payload, "asr"), asset_id=source.source_asset_id, content=text,
                        media_refs=(source.artifact.artifact_id,), metadata=metadata, extensions={},
                        lineage={"parent_ids": [], "stage": "asr", "stage_version": "1",
                                 "normalized_audio_artifact_id": source.artifact.artifact_id,
                                 "normalized_audio_content_hash": source.ref.content_hash, "asr_identity": self.identity},
                    )
                    writer.write(record)
                temp.close()
                ref = self.store.publish_atomic(temp, artifact_id=f"record-artifact:asr:{uuid.uuid4().hex}")
            except MediaFailure:
                close_quietly(temp)
                raise
            except Exception as exc:
                close_quietly(temp)
                raise MediaFailure("DF212", {}) from exc
            artifact = Artifact(
                artifact_id=ref.artifact_id, content_hash=ref.content_hash,
                size_bytes=self.store.stat(ref).size_bytes, media_type="application/x-ndjson",
                schema_id="dataforge.record.ndjson", schema_version="1", producer_stage_signature=stage_signature,
                source_asset_id=source.source_asset_id, metadata={"record_count": writer.count},
                provenance={"normalized_audio_artifact_id": source.artifact.artifact_id, "normalized_audio_content_hash": source.ref.content_hash,
                            "asr_identity": self.identity},
            )
            yield RecordArtifact(source_asset_id=source.source_asset_id, artifact=artifact, ref=ref, record_count=writer.count)
