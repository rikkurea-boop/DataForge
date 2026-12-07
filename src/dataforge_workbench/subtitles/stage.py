from __future__ import annotations

import hashlib
import json
import tempfile
import uuid
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict
from itertools import chain
from typing import Any

from dataforge_workbench.artifacts.record_ndjson import RecordNDJSONWriter, iter_record_ndjson
from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import Artifact
from dataforge_workbench.domain.record import Record
from dataforge_workbench.pipeline.resources import (
    BatchPolicy,
    CachePolicy,
    IOContract,
    ResourceSpec,
    StageSpec,
)
from dataforge_workbench.pipeline.stage import ProcessingStage, StageContext
from dataforge_workbench.state._transient_sqlite import transient_sqlite

from .config import SubtitleImportConfig
from .errors import SubtitleFailure
from .models import SubtitleCue, SubtitleSourceInput
from .parser import (
    _media_hint,
    _probe,
    _suffix_hint,
    iter_decoded_lines,
    parse_selected,
    select_format,
)

_RECORD_SCHEMA = "dataforge.record.ndjson"
_CONTRACT = "dataforge.subtitle-import.v1"
_ENCODING_IDENTITY = "subtitle-encoding:bom-or-utf8-v1"
_DETECTION_IDENTITY = "subtitle-format-detection:v2"
_TEXT_IDENTITY = "subtitle-text:semantic-v1"
_ORDERING_IDENTITY = "subtitle-order:start-end-source-ordinal-v1"
_LIMITS_IDENTITY = "subtitle-limits:v1"
_RECORD_IDENTITY_SCHEMA = "dataforge.subtitle-record.v1"
_PARSER_IDENTITIES = {
    "srt": "subtitle-parser:srt:v1",
    "webvtt": "subtitle-parser:webvtt:v1",
    "ass": "subtitle-parser:ass:v1",
    "ssa": "subtitle-parser:ssa:v1",
}
_WEBVTT_PARSER_IDENTITIES = {
    "permissive-v1": "subtitle-parser:webvtt:v1",
    "w3c-2026-strict": "subtitle-parser:webvtt:w3c-2026-v1",
}


def _parser_identities(webvtt_profile: str) -> dict[str, str]:
    identities = dict(_PARSER_IDENTITIES)
    identities["webvtt"] = _WEBVTT_PARSER_IDENTITIES[webvtt_profile]
    return identities


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _digest(prefix: str, value: Any) -> str:
    return f"{prefix}:sha256:{hashlib.sha256(_canonical_bytes(value)).hexdigest()}"


def subtitle_policy_id(parser_identity: str) -> str:
    return _digest(
        "subtitle-policy",
        {
            "contract": _CONTRACT,
            "parser_identity": parser_identity,
            "encoding": _ENCODING_IDENTITY,
            "text": _TEXT_IDENTITY,
            "ordering": _ORDERING_IDENTITY,
            "limits": _LIMITS_IDENTITY,
            "record_identity_schema": _RECORD_IDENTITY_SCHEMA,
            "record_schema": f"{_RECORD_SCHEMA}@1",
        },
    )


def _one_input(inputs: Iterable[Any]) -> SubtitleSourceInput:
    iterator = iter(inputs)
    value = next(iterator, None)
    if not isinstance(value, SubtitleSourceInput) or next(iterator, None) is not None:
        raise SubtitleFailure("DF250", {})
    return value


def _validate_input(store: ArtifactStore, value: SubtitleSourceInput) -> None:
    if not value.asset.id:
        raise SubtitleFailure("DF250", {})
    if (
        value.artifact.source_asset_id != value.asset.id
        or value.artifact.artifact_id != value.ref.artifact_id
        or value.artifact.content_hash != value.ref.content_hash
        or value.asset.content_hash != value.ref.content_hash
    ):
        raise SubtitleFailure("DF250", {})
    try:
        if not store.exists(value.ref):
            raise SubtitleFailure("DF250", {})
        if store.hash(value.ref) != value.ref.content_hash:
            raise SubtitleFailure("DF250", {})
        if store.stat(value.ref).size_bytes != value.artifact.size_bytes:
            raise SubtitleFailure("DF250", {})
    except (OSError, ValueError) as exc:
        raise SubtitleFailure("DF250", {}) from exc


def _record_id(
    asset_id: str,
    content_hash: str,
    parser_identity: str,
    cue: SubtitleCue,
) -> str:
    payload = {
        "schema": _RECORD_IDENTITY_SCHEMA,
        "asset_id": asset_id,
        "source_content_hash": content_hash,
        "parser_identity": parser_identity,
        "source_cue_ordinal": cue.source_cue_ordinal,
        "start_ms": cue.start_ms,
        "end_ms": cue.end_ms,
        "content": cue.content,
    }
    return _digest("record:subtitle", payload)


def _record(
    value: SubtitleSourceInput,
    cue: SubtitleCue,
    parser_identity: str,
    policy_identity: str,
    segment_index: int,
) -> Record:
    subtitle_extension: dict[str, object] = {
        "format": parser_identity.removeprefix("subtitle-parser:").split(":", 1)[0],
        "source_cue_ordinal": cue.source_cue_ordinal,
    }
    if cue.cue_identifier is not None:
        subtitle_extension["cue_identifier"] = cue.cue_identifier
    if cue.speaker_source:
        subtitle_extension["speaker_source"] = cue.speaker_source
    if cue.voice_labels:
        subtitle_extension["voice_labels"] = list(cue.voice_labels)
    metadata: dict[str, object] = {
        "start_ms": cue.start_ms,
        "end_ms": cue.end_ms,
        "segment_index": segment_index,
        "language": None,
        "language_source": "unknown",
    }
    if cue.speaker_id is not None:
        metadata["speaker_id"] = cue.speaker_id
    return Record(
        id=_record_id(value.asset.id, value.ref.content_hash, parser_identity, cue),
        asset_id=value.asset.id,
        content=cue.content,
        media_refs=(f"subtitle-source:{value.ref.content_hash}",),
        metadata=metadata,
        extensions={"subtitle": subtitle_extension},
        lineage={
            "parent_ids": [],
            "stage": "subtitle_import",
            "stage_version": "1",
            "source_subtitle_content_hash": value.ref.content_hash,
            "subtitle_parser_identity": parser_identity,
            "subtitle_policy_identity": policy_identity,
        },
    )


def _contains_string(value: Any, needle: str) -> bool:
    if isinstance(value, str):
        return needle in value
    if isinstance(value, Mapping):
        return any(
            _contains_string(key, needle) or _contains_string(item, needle)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_string(item, needle) for item in value)
    return False


def _validate_published_records(
    value: SubtitleSourceInput,
    output_temp: Any,
    expected_count: int,
    parser_identity: str,
    policy_identity: str,
) -> None:
    logical_media_ref = f"subtitle-source:{value.ref.content_hash}"
    expected_lineage = {
        "parent_ids": [],
        "stage": "subtitle_import",
        "stage_version": "1",
        "source_subtitle_content_hash": value.ref.content_hash,
        "subtitle_parser_identity": parser_identity,
        "subtitle_policy_identity": policy_identity,
    }
    if policy_identity != subtitle_policy_id(parser_identity):
        raise SubtitleFailure("DF268", {})
    physical_source_id = value.artifact.artifact_id
    count = 0
    previous_start = -1
    try:
        with output_temp.open_for_read() as stream:
            for record in iter_record_ndjson(stream):
                metadata = record.metadata
                extensions = record.extensions.get("subtitle")
                if not isinstance(extensions, dict):
                    raise SubtitleFailure("DF265", {})
                start_ms = metadata.get("start_ms")
                end_ms = metadata.get("end_ms")
                segment_index = metadata.get("segment_index")
                source_cue_ordinal = extensions.get("source_cue_ordinal")
                if (
                    record.asset_id != value.asset.id
                    or type(start_ms) is not int
                    or type(end_ms) is not int
                    or type(segment_index) is not int
                    or segment_index != count
                    or start_ms < 0
                    or end_ms < start_ms
                    or start_ms < previous_start
                    or tuple(record.media_refs) != (logical_media_ref,)
                    or type(source_cue_ordinal) is not int
                ):
                    raise SubtitleFailure("DF265", {})
                if any(physical_source_id in ref for ref in record.media_refs) or _contains_string(
                    record.lineage, physical_source_id
                ):
                    raise SubtitleFailure("DF268", {})
                expected_id = _record_id(
                    value.asset.id,
                    value.ref.content_hash,
                    parser_identity,
                    SubtitleCue(source_cue_ordinal, start_ms, end_ms, record.content),
                )
                if record.id != expected_id:
                    raise SubtitleFailure("DF266", {})
                if dict(record.lineage) != expected_lineage:
                    raise SubtitleFailure("DF268", {})
                previous_start = start_ms
                count += 1
    except SubtitleFailure:
        raise
    except (TypeError, ValueError, KeyError) as exc:
        raise SubtitleFailure("DF265", {}) from exc
    if count != expected_count:
        raise SubtitleFailure("DF267", {})


class SubtitleImportStage(ProcessingStage):
    def __init__(
        self,
        store: ArtifactStore,
        config: SubtitleImportConfig | None = None,
    ) -> None:
        self.store = store
        self.config = config or SubtitleImportConfig()

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="subtitle_import",
            stage_class="dataforge.subtitles.SubtitleImportStage",
            stage_version="1",
            input=IOContract("dataforge.subtitle_source_input", "1"),
            output=IOContract(_RECORD_SCHEMA, "1"),
            resources=ResourceSpec(cpu=1.0, memory_mb=512, gpu=0, gpu_memory_mb=None, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, value: SubtitleSourceInput) -> str:
        return _digest(
            "stage-signature",
            {
                "stage_class": self.spec.stage_class,
                "stage_version": self.spec.stage_version,
                "schema_version": "1",
                "input_dependency_hashes": [value.ref.content_hash],
                "config": {
                    "contract": _CONTRACT,
                    "asset_id": value.asset.id,
                    "format": self.config.format,
                    "suffix_hint": _suffix_hint(value.asset.source_locator),
                    "media_type_hint": _media_hint(value.artifact.media_type),
                    "encoding": _ENCODING_IDENTITY,
                    "detection": _DETECTION_IDENTITY,
                    "text": _TEXT_IDENTITY,
                    "ordering": _ORDERING_IDENTITY,
                    "limits": _LIMITS_IDENTITY,
                    "parsers": _parser_identities(self.config.webvtt_profile),
                    "record_schema": f"{_RECORD_SCHEMA}@1",
                },
            },
        )

    stage_signature = signature

    def validate_input(self, item: Any, ctx: StageContext) -> None:
        del ctx
        if not isinstance(item, SubtitleSourceInput):
            raise SubtitleFailure("DF250", {})
        _validate_input(self.store, item)

    def process(
        self,
        inputs: Iterable[Any],
        ctx: StageContext,
    ) -> Iterator[Any]:
        del ctx
        value = _one_input(inputs)
        self.validate_input(value, StageContext())
        signature = self.signature(value)
        spool = tempfile.TemporaryFile(mode="w+b")  # noqa: SIM115 - spool spans parsing and sorted emission
        output_temp = self.store.put_temp()
        try:
            with transient_sqlite() as index:
                index.execute(
                    "CREATE TABLE cue_index("
                    "source_cue_ordinal INTEGER PRIMARY KEY,"
                    "start_ms INTEGER NOT NULL,"
                    "end_ms INTEGER NOT NULL,"
                    "spool_offset INTEGER NOT NULL,"
                    "spool_length INTEGER NOT NULL)"
                )
                encoding_label: list[str] = []
                with self.store.open(value.ref) as source_stream:
                    decoded = iter_decoded_lines(
                        source_stream,
                        encoding_label,
                        utf8_only=(
                            self.config.format == "webvtt"
                            and self.config.webvtt_profile == "w3c-2026-strict"
                        ),
                    )
                    probe, remainder = _probe(decoded)
                    selected, _, _ = select_format(
                        self.config.format,
                        value.asset.source_locator,
                        value.artifact.media_type,
                        probe,
                    )
                    if (
                        selected == "webvtt"
                        and self.config.webvtt_profile == "w3c-2026-strict"
                        and encoding_label
                        and encoding_label[0] != "utf-8"
                    ):
                        raise SubtitleFailure(
                            "DF255",
                            {
                                "encoding": encoding_label[0],
                                "webvtt_profile": self.config.webvtt_profile,
                            },
                        )
                    parser_identity = _parser_identities(self.config.webvtt_profile)[selected]
                    policy_identity = subtitle_policy_id(parser_identity)
                    for cue in parse_selected(
                        chain(probe, remainder),
                        selected,
                        webvtt_profile=self.config.webvtt_profile,
                    ):
                        envelope = _canonical_bytes(asdict(cue)) + b"\n"
                        offset = spool.tell()
                        spool.write(envelope)
                        index.execute(
                            "INSERT INTO cue_index(source_cue_ordinal,start_ms,end_ms,spool_offset,spool_length) VALUES(?,?,?,?,?)",
                            (cue.source_cue_ordinal, cue.start_ms, cue.end_ms, offset, len(envelope)),
                        )
                writer = RecordNDJSONWriter(output_temp)
                previous_start = -1
                for row in index.execute(
                    "SELECT source_cue_ordinal,start_ms,end_ms,spool_offset,spool_length "
                    "FROM cue_index ORDER BY start_ms,end_ms,source_cue_ordinal"
                ):
                    spool.seek(int(row[3]))
                    payload = spool.read(int(row[4]))
                    cue = SubtitleCue(**json.loads(payload.decode("utf-8")))
                    if cue.start_ms < previous_start:
                        raise SubtitleFailure("DF265", {})
                    previous_start = cue.start_ms
                    writer.write(_record(value, cue, parser_identity, policy_identity, writer.count))
            output_temp.close()
            _validate_published_records(
                value,
                output_temp,
                writer.count,
                parser_identity,
                policy_identity,
            )
            ref = self.store.publish_atomic(
                output_temp,
                artifact_id=f"record-artifact:subtitle:{uuid.uuid4().hex}",
            )
            artifact = Artifact(
                artifact_id=ref.artifact_id,
                content_hash=ref.content_hash,
                size_bytes=self.store.stat(ref).size_bytes,
                media_type="application/x-ndjson",
                schema_id=_RECORD_SCHEMA,
                schema_version="1",
                producer_stage_signature=signature,
                source_asset_id=value.asset.id,
                metadata={
                    "record_count": writer.count,
                    "subtitle_format": selected,
                    "subtitle_parser_identity": parser_identity,
                    "subtitle_policy_identity": policy_identity,
                    "encoding": encoding_label[0] if encoding_label else "unknown",
                    "ordering": _ORDERING_IDENTITY,
                },
                provenance={
                    "source_subtitle_artifact_id": value.artifact.artifact_id,
                    "source_subtitle_content_hash": value.ref.content_hash,
                    "source_asset_id": value.asset.id,
                    "subtitle_parser_identity": parser_identity,
                    "subtitle_policy_identity": policy_identity,
                },
            )
            from dataforge_workbench.media.models import RecordArtifact

            yield RecordArtifact(value.asset.id, artifact, ref, writer.count)
        except SubtitleFailure:
            try:
                output_temp.close()
            except (OSError, ValueError):
                pass
            raise
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            try:
                output_temp.close()
            except (OSError, ValueError):
                pass
            raise SubtitleFailure("DF269", {}) from exc
        finally:
            spool.close()
