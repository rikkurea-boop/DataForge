from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from dataforge_workbench.artifacts.record_ndjson import RecordNDJSONWriter, iter_record_ndjson
from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import Artifact
from dataforge_workbench.domain.record import Record
from dataforge_workbench.media.errors import MediaFailure
from dataforge_workbench.media.ffmpeg import close_quietly, validate_artifact
from dataforge_workbench.media.models import RecordArtifact
from dataforge_workbench.pipeline.resources import (
    BatchPolicy,
    CachePolicy,
    IOContract,
    ResourceSpec,
    StageSpec,
)
from dataforge_workbench.pipeline.signatures import compute_stage_signature
from dataforge_workbench.pipeline.stage import ProcessingStage, StageContext

_PUNCTUATION = [".", "!", "?", "…", "。", "！", "？"]
_CLOSERS = ["\"", "'", "”", "’", "」", "』", ")", "）", "]", "】", "》", "〉"]


@dataclass(frozen=True)
class ConversationSegmentationConfig:
    pause_threshold_ms: int = 1200
    soft_duration_ms: int = 12000
    hard_duration_ms: int = 30000
    soft_text_chars: int = 180
    hard_text_chars: int = 500

    def __post_init__(self) -> None:
        if self.pause_threshold_ms < 0 or not (0 < self.soft_duration_ms <= self.hard_duration_ms):
            raise ValueError("invalid conversation duration configuration")
        if not (0 < self.soft_text_chars <= self.hard_text_chars):
            raise ValueError("invalid conversation text configuration")


def _identity(config: ConversationSegmentationConfig) -> str:
    value = {
        "stage_version": "1", "pause_threshold_ms": config.pause_threshold_ms,
        "soft_duration_ms": config.soft_duration_ms, "hard_duration_ms": config.hard_duration_ms,
        "soft_text_chars": config.soft_text_chars, "hard_text_chars": config.hard_text_chars,
        "terminal_punctuation": _PUNCTUATION, "trailing_closers": _CLOSERS,
        "content_separator": "\n", "record_schema_version": "1",
    }
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return f"conversation-segment:sha256:{hashlib.sha256(encoded).hexdigest()}"


def _record_id(value: dict[str, object]) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return f"record:conversation:sha256:{hashlib.sha256(encoded).hexdigest()}"


def _sentence_boundary(text: str) -> bool:
    remaining = text.rstrip()
    while remaining and remaining[-1] in _CLOSERS:
        remaining = remaining[:-1].rstrip()
    return bool(remaining and remaining[-1] in _PUNCTUATION)


def _one(inputs: Iterable[RecordArtifact]) -> RecordArtifact:
    iterator = iter(inputs)
    try:
        item = next(iterator)
    except StopIteration as exc:
        raise MediaFailure("DF220", {}) from exc
    try:
        next(iterator)
    except StopIteration:
        return item
    raise MediaFailure("DF220", {})


class ConversationSegmentStage(ProcessingStage):
    def __init__(self, store: ArtifactStore, config: ConversationSegmentationConfig | None = None):
        self.store = store
        self.config = config or ConversationSegmentationConfig()

    @property
    def identity(self) -> str:
        return _identity(self.config)

    @property
    def spec(self) -> StageSpec:
        contract = IOContract("dataforge.record_artifact", "1", ("source_asset_id", "artifact", "ref", "record_count"))
        return StageSpec(
            name="conversation_segment", stage_class="dataforge.segmenters.ConversationSegmentStage", stage_version="1",
            input=contract, output=contract, resources=ResourceSpec(cpu=1.0, memory_mb=512, gpu=0, gpu_memory_mb=None, network=False),
            batch=BatchPolicy(mode="stream"), cache=CachePolicy(enabled=True), execution_kind="internal", resumable=True,
        )

    def signature(self, source: RecordArtifact) -> str:
        return compute_stage_signature(
            stage_class=self.spec.stage_class, stage_version=self.spec.stage_version,
            non_secret_config={
                "contract": "m4-conversation-v1", "pause_threshold_ms": self.config.pause_threshold_ms,
                "soft_duration_ms": self.config.soft_duration_ms, "hard_duration_ms": self.config.hard_duration_ms,
                "soft_text_chars": self.config.soft_text_chars, "hard_text_chars": self.config.hard_text_chars,
                "terminal_punctuation": _PUNCTUATION, "trailing_closers": _CLOSERS,
                "content_separator": "\n", "record_schema_id": "dataforge.record.ndjson", "record_schema_version": "1",
            }, schema_version="1", input_dependency_hashes=[source.ref.content_hash],
        )

    def validate_input(self, item: RecordArtifact, ctx: StageContext) -> None:
        del ctx
        if not isinstance(item, RecordArtifact) or not item.source_asset_id or item.record_count < 0:
            raise MediaFailure("DF220", {})
        if item.artifact.source_asset_id != item.source_asset_id:
            raise MediaFailure("DF220", {"artifact_id": item.artifact.artifact_id})
        if item.artifact.media_type != "application/x-ndjson" or item.artifact.schema_id != "dataforge.record.ndjson" or item.artifact.schema_version != "1":
            raise MediaFailure("DF220", {"artifact_id": item.artifact.artifact_id})
        try:
            validate_artifact(self.store, item.artifact, item.ref)
        except MediaFailure as exc:
            raise MediaFailure("DF220", {"artifact_id": item.artifact.artifact_id}) from exc

    @staticmethod
    def _validate_record(record: Record, source_asset_id: str, expected_media: str | None,
                         expected_index: int, seen: set[str]) -> str:
        if record.id in seen or record.asset_id != source_asset_id or not record.id:
            raise MediaFailure("DF220", {})
        seen.add(record.id)
        metadata = record.metadata
        if not isinstance(metadata.get("start_ms"), int) or isinstance(metadata.get("start_ms"), bool):
            raise MediaFailure("DF220", {})
        if not isinstance(metadata.get("end_ms"), int) or isinstance(metadata.get("end_ms"), bool):
            raise MediaFailure("DF220", {})
        if metadata["start_ms"] < 0 or metadata["end_ms"] < metadata["start_ms"]:
            raise MediaFailure("DF220", {})
        if metadata.get("segment_index") != expected_index:
            raise MediaFailure("DF220", {})
        if len(record.media_refs) != 1 or (expected_media is not None and record.media_refs[0] != expected_media):
            raise MediaFailure("DF220", {})
        return record.media_refs[0]

    def process(self, inputs: Iterable[RecordArtifact], ctx: StageContext) -> Iterator[RecordArtifact]:
        del ctx
        source = _one(inputs)
        self.validate_input(source, StageContext())
        group: list[Record] = []
        seen: set[str] = set()
        expected_media: str | None = None
        previous_start = -1
        output_count = 0
        input_count = 0
        temp = self.store.put_temp()
        writer = RecordNDJSONWriter(temp)

        def flush() -> None:
            nonlocal output_count, group
            if not group:
                return
            content = "\n".join(record.content for record in group)
            start_ms = int(group[0].metadata["start_ms"])
            end_ms = max(int(record.metadata["end_ms"]) for record in group)
            languages = [record.metadata.get("language") for record in group]
            same_language = all(language == languages[0] for language in languages)
            parent_ids = [record.id for record in group]
            payload = {
                "schema": "dataforge.conversation-record.v1", "asset_id": source.source_asset_id,
                "segmenter_identity": self.identity, "segment_index": output_count,
                "parent_ids": parent_ids, "start_ms": start_ms, "end_ms": end_ms, "content": content,
            }
            conversation = Record(
                id=_record_id(payload), asset_id=source.source_asset_id, content=content, media_refs=(expected_media,),
                metadata={"start_ms": start_ms, "end_ms": end_ms, "segment_index": output_count,
                          "language": languages[0] if same_language else None,
                          "language_source": "inherited" if same_language else "mixed"},
                extensions={}, lineage={"parent_ids": parent_ids, "stage": "conversation_segment", "stage_version": "1",
                                        "normalized_audio_artifact_id": expected_media, "segmenter_identity": self.identity},
            )
            writer.write(conversation)
            output_count += 1
            group = []

        try:
            with self.store.open(source.ref) as stream:
                for record in iter_record_ndjson(stream):
                    input_count += 1
                    media = self._validate_record(record, source.source_asset_id, expected_media, len(seen), seen)
                    if expected_media is None:
                        expected_media = media
                    if int(record.metadata["start_ms"]) < previous_start:
                        raise MediaFailure("DF220", {})
                    previous_start = int(record.metadata["start_ms"])
                    if not group:
                        group.append(record)
                        continue
                    last = group[-1]
                    gap_ms = max(0, int(record.metadata["start_ms"]) - int(last.metadata["end_ms"]))
                    candidate_duration = int(record.metadata["end_ms"]) - int(group[0].metadata["start_ms"])
                    candidate_chars = len("\n".join(parent.content for parent in group)) + 1 + len(record.content)
                    hard = candidate_duration > self.config.hard_duration_ms or candidate_chars > self.config.hard_text_chars
                    soft = (
                        (int(last.metadata["end_ms"]) - int(group[0].metadata["start_ms"]) >= self.config.soft_duration_ms
                         or len("\n".join(parent.content for parent in group)) >= self.config.soft_text_chars)
                        and _sentence_boundary(last.content)
                    )
                    if gap_ms >= self.config.pause_threshold_ms or hard or soft:
                        flush()
                    group.append(record)
                flush()
            if input_count != source.record_count:
                raise MediaFailure("DF220", {})
            temp.close()
            ref = self.store.publish_atomic(temp, artifact_id=f"record-artifact:conversation:{uuid.uuid4().hex}")
        except MediaFailure:
            close_quietly(temp)
            raise
        except ValueError as exc:
            close_quietly(temp)
            raise MediaFailure("DF220", {}) from exc
        except Exception as exc:
            close_quietly(temp)
            raise MediaFailure("DF299", {}) from exc
        artifact = Artifact(
            artifact_id=ref.artifact_id, content_hash=ref.content_hash, size_bytes=self.store.stat(ref).size_bytes,
            media_type="application/x-ndjson", schema_id="dataforge.record.ndjson", schema_version="1",
            producer_stage_signature=self.signature(source), source_asset_id=source.source_asset_id,
            metadata={"record_count": output_count},
            provenance={
                "input_record_artifact_id": source.artifact.artifact_id,
                "input_record_content_hash": source.ref.content_hash,
                "segmenter_identity": self.identity,
            },
        )
        yield RecordArtifact(source_asset_id=source.source_asset_id, artifact=artifact, ref=ref, record_count=output_count)
