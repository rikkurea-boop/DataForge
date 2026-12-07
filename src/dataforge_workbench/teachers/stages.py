from __future__ import annotations

import json
import tempfile
import uuid
from collections.abc import Iterable, Iterator, Mapping
from contextlib import suppress
from typing import Any

from dataforge_workbench.artifacts.record_ndjson import iter_record_ndjson
from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.external_job import ExternalJobState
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
from dataforge_workbench.state.external import TemporaryExternalIndex

from .errors import TeacherStageError
from .models import (
    ExternalTeacherInput,
    TeacherImportConfig,
    TeacherImportInput,
    TeacherRequestArtifact,
    TeacherRequestConfig,
    TeacherResponseArtifact,
    TeacherResult,
    TeacherResultArtifact,
)
from .wire import (
    MEDIA_TYPE,
    REQUEST_SCHEMA,
    RESPONSE_SCHEMA,
    RESULT_SCHEMA,
    batch_identity,
    iter_request_sections,
    iter_response_rows,
    json_value,
    request_id,
    request_signature,
    result_line,
)
from .wire import canonical_json as wire_json

_RECORD_SCHEMA = "dataforge.record.ndjson"
_CHUNK = 1024 * 1024


def _one(inputs: Iterable[Any], code: str) -> Any:
    iterator = iter(inputs)
    try:
        value = next(iterator)
    except StopIteration as exc:
        raise TeacherStageError(code) from exc
    try:
        next(iterator)
    except StopIteration:
        return value
    raise TeacherStageError(code)


def _artifact_valid(store: ArtifactStore, artifact: Artifact, ref: ArtifactRef) -> None:
    if artifact.artifact_id != ref.artifact_id or artifact.content_hash != ref.content_hash:
        raise TeacherStageError("DF300")
    try:
        if (
            not store.exists(ref)
            or store.hash(ref) != ref.content_hash
            or store.stat(ref).size_bytes != artifact.size_bytes
        ):
            raise TeacherStageError("DF300")
    except (OSError, ValueError) as exc:
        raise TeacherStageError("DF300") from exc


def _stage_signature(stage_class: str, stage_version: str, config: Mapping[str, Any], inputs: list[str]) -> str:
    return compute_stage_signature(
        stage_class=stage_class,
        stage_version=stage_version,
        non_secret_config=dict(config),
        schema_version="1",
        input_dependency_hashes=inputs,
    )


def _copy_stream(source, target) -> None:
    while True:
        chunk = source.read(_CHUNK)
        if not chunk:
            return
        target.write(chunk)


class TeacherRequestStage(ProcessingStage):
    def __init__(self, store: ArtifactStore, config: TeacherRequestConfig):
        self.store = store
        self.config = config

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="teacher_request",
            stage_class="dataforge.teachers.TeacherRequestStage",
            stage_version="1",
            input=IOContract(_RECORD_SCHEMA, "1"),
            output=IOContract(REQUEST_SCHEMA, "1"),
            resources=ResourceSpec(cpu=1.0, memory_mb=512, gpu=0, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, record_artifact: RecordArtifact) -> str:
        return _stage_signature(
            self.spec.stage_class,
            self.spec.stage_version,
            {
                "contract": "m6-teacher-request-v1",
                "provider_id": self.config.provider_id,
                "model_id": self.config.model_id,
                "prompt_id": self.config.prompt_id,
                "prompt_version": self.config.prompt_version,
                "request_config": json_value(self.config.request_config),
                "record_schema": "dataforge.record.ndjson@1",
                "request_schema": f"{REQUEST_SCHEMA}@1",
            },
            [record_artifact.ref.content_hash],
        )

    def validate_input(self, item: Any, ctx: StageContext) -> None:
        del ctx
        if not isinstance(item, RecordArtifact):
            raise TeacherStageError("DF300")
        if item.artifact.schema_id != _RECORD_SCHEMA or item.artifact.schema_version != "1":
            raise TeacherStageError("DF300")
        if item.artifact.metadata.get("record_count") != item.record_count:
            raise TeacherStageError("DF300")
        _artifact_valid(self.store, item.artifact, item.ref)

    def process(
        self, inputs: Iterable[RecordArtifact], ctx: StageContext
    ) -> Iterator[TeacherRequestArtifact]:
        del ctx
        source = _one(inputs, "DF300")
        self.validate_input(source, StageContext())
        input_hash = source.ref.content_hash
        try:
            with tempfile.TemporaryFile(mode="w+b") as expected_spool, tempfile.TemporaryFile(
                mode="w+b"
            ) as request_spool, tempfile.TemporaryFile(mode="w+b") as id_spool:
                count = 0
                with TemporaryExternalIndex() as index:
                    with self.store.open(source.ref) as stream:
                        for record in iter_record_ndjson(stream):
                            if not record.id or not record.asset_id or not isinstance(record.content, str):
                                raise TeacherStageError("DF300")
                            try:
                                if not index.add_seen(record.id):
                                    raise TeacherStageError("DF300")
                                payload = {
                                    "source_record_id": record.id,
                                    "content": record.content,
                                    "metadata": json_value(record.metadata),
                                    "extensions": json_value(record.extensions),
                                }
                                signature = request_signature(self.config, payload)
                                rid = request_id(record.id, signature)
                                expected_spool.write(
                                    (
                                        wire_json(
                                            {
                                                "kind": "expected",
                                                "request_id": rid,
                                                "request_signature": signature,
                                                "source_record_id": record.id,
                                            }
                                        )
                                        + "\n"
                                    ).encode("utf-8")
                                )
                                request_spool.write(
                                    (
                                        wire_json(
                                            {
                                                "kind": "request",
                                                "request": {
                                                    "request_id": rid,
                                                    "request_signature": signature,
                                                    "source_record_id": record.id,
                                                    "payload": payload,
                                                    "provider_id": self.config.provider_id,
                                                    "model_id": self.config.model_id,
                                                    "prompt_id": self.config.prompt_id,
                                                    "prompt_version": self.config.prompt_version,
                                                    "request_config": json_value(self.config.request_config),
                                                },
                                            }
                                        )
                                        + "\n"
                                    ).encode("utf-8")
                                )
                                id_spool.write((rid + "\n").encode("utf-8"))
                            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                                raise TeacherStageError("DF306") from exc
                            count += 1
                    id_spool.flush()
                    id_spool.seek(0)
                    ordered_ids = (line.decode("utf-8").rstrip("\n") for line in id_spool)
                    batch = batch_identity(
                        input_record_artifact_hash=input_hash,
                        config=self.config,
                        ordered_request_ids=ordered_ids,
                    )
                manifest = {
                    "schema_id": "dataforge.teacher-request-manifest",
                    "schema_version": "1",
                    "batch_identity": batch,
                    "input_record_artifact_id": source.artifact.artifact_id,
                    "input_record_artifact_hash": input_hash,
                    "expected_count": count,
                    "provider_id": self.config.provider_id,
                    "model_id": self.config.model_id,
                    "prompt_id": self.config.prompt_id,
                    "prompt_version": self.config.prompt_version,
                    "request_config": json_value(self.config.request_config),
                }
                temp = self.store.put_temp()
                try:
                    temp.write((wire_json({"kind": "manifest", "manifest": manifest}) + "\n").encode("utf-8"))
                    expected_spool.seek(0)
                    request_spool.seek(0)
                    _copy_stream(expected_spool, temp)
                    _copy_stream(request_spool, temp)
                    temp.close()
                    artifact_id = f"teacher-request-artifact:{uuid.uuid4()}"
                    ref = self.store.publish_atomic(temp, artifact_id=artifact_id)
                except Exception:
                    with suppress(OSError, ValueError):
                        temp.close()
                    raise
        except TeacherStageError:
            raise
        except (OSError, ValueError, TypeError) as exc:
            raise TeacherStageError("DF300") from exc
        artifact = Artifact(
            artifact_id=ref.artifact_id,
            content_hash=ref.content_hash,
            size_bytes=self.store.stat(ref).size_bytes,
            media_type=MEDIA_TYPE,
            schema_id=REQUEST_SCHEMA,
            schema_version="1",
            producer_stage_signature=self.signature(source),
            source_asset_id=source.source_asset_id,
            metadata={
                "expected_count": count,
                "batch_identity": batch,
                "provider_id": self.config.provider_id,
                "model_id": self.config.model_id,
                "prompt_id": self.config.prompt_id,
                "prompt_version": self.config.prompt_version,
            },
            provenance={
                "input_record_artifact_id": source.artifact.artifact_id,
                "input_record_artifact_hash": input_hash,
                "contract": "m6-teacher-request-v1",
            },
        )
        yield TeacherRequestArtifact(
            artifact=artifact,
            ref=ref,
            batch_identity=batch,
            expected_count=count,
            provider_id=self.config.provider_id,
            model_id=self.config.model_id,
            prompt_id=self.config.prompt_id,
            prompt_version=self.config.prompt_version,
        )


def _request_from_artifact(store: ArtifactStore, request: TeacherRequestArtifact) -> tuple[dict[str, Any], Iterator[dict[str, Any]]]:
    sections = iter_request_sections(store, request.ref)
    try:
        kind, manifest = next(sections)
    except StopIteration as exc:
        raise TeacherStageError("DF301") from exc
    if kind != "manifest":
        raise TeacherStageError("DF301")
    return manifest, (line for section, line in sections if section == "request")


class TeacherImportStage(ProcessingStage):
    def __init__(self, store: ArtifactStore, config: TeacherImportConfig | None = None):
        self.store = store
        self.config = config or TeacherImportConfig()

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="teacher_import",
            stage_class="dataforge.teachers.TeacherImportStage",
            stage_version="1",
            input=IOContract("dataforge.teacher_import_input", "1"),
            output=IOContract(RESULT_SCHEMA, "1"),
            resources=ResourceSpec(cpu=1.0, memory_mb=1024, gpu=0, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, item: TeacherImportInput) -> str:
        return _stage_signature(
            self.spec.stage_class,
            self.spec.stage_version,
            {"contract": "m6-teacher-import-v1", "strict": self.config.strict},
            [item.request.ref.content_hash, item.response.ref.content_hash],
        )

    def validate_input(self, item: Any, ctx: StageContext) -> None:
        del ctx
        if not isinstance(item, TeacherImportInput) or item.job.status != ExternalJobState.READY:
            raise TeacherStageError("DF380")
        if item.job.request_artifact_id != item.request.artifact.artifact_id or item.job.request_artifact_hash != item.request.ref.content_hash:
            raise TeacherStageError("DF387")
        if item.job.response_artifact_id != item.response.artifact.artifact_id or item.job.response_artifact_hash != item.response.ref.content_hash:
            raise TeacherStageError("DF387")
        _artifact_valid(self.store, item.request.artifact, item.request.ref)
        _artifact_valid(self.store, item.response.artifact, item.response.ref)

    def process(self, inputs: Iterable[TeacherImportInput], ctx: StageContext) -> Iterator[TeacherResultArtifact]:
        del ctx
        item = _one(inputs, "DF380")
        self.validate_input(item, StageContext())
        try:
            manifest, _requests = _request_from_artifact(self.store, item.request)
            response_manifest, response_rows = iter_response_rows(self.store, item.response.ref)
            expected_count = int(manifest["expected_count"])
            if expected_count != item.job.expected_records or int(response_manifest["received_count"]) != item.job.received_records:
                raise TeacherStageError("DF382")
            for key in (
                "batch_identity",
                "provider_id",
                "model_id",
                "prompt_id",
                "prompt_version",
            ):
                if manifest.get(key) != response_manifest.get(key) or manifest.get(key) != getattr(item.request, key):
                    raise TeacherStageError("DF387")
            if (
                response_manifest.get("attempt") != item.job.attempt
                or response_manifest.get("provider_adapter_id") != item.job.provider_adapter_id
            ):
                raise TeacherStageError("DF387")
            if response_manifest.get("request_artifact_id") != item.request.artifact.artifact_id or response_manifest.get("request_artifact_hash") != item.request.ref.content_hash:
                raise TeacherStageError("DF387")
            with tempfile.TemporaryFile(mode="w+b") as spool, TemporaryExternalIndex() as index:
                expected_rows = 0
                for section, expected in iter_request_sections(self.store, item.request.ref):
                    if section != "expected":
                        continue
                    try:
                        if not index.add_expected(
                            expected["request_id"], expected["source_record_id"], expected_rows
                        ):
                            raise TeacherStageError("DF301")
                    except KeyError as exc:
                        raise TeacherStageError("DF301") from exc
                    expected_rows += 1
                if index.expected_count() != expected_count:
                    raise TeacherStageError("DF301")
                received_count = 0
                for row in response_rows:
                    request_key = row.get("request_id")
                    if not isinstance(request_key, str):
                        raise TeacherStageError("DF381")
                    if not isinstance(row, Mapping) or "output" not in row:
                        raise TeacherStageError("DF388")
                    output = json_value(row["output"])
                    metadata = json_value(row.get("metadata", {}))
                    if not isinstance(metadata, dict):
                        raise TeacherStageError("DF388")
                    line = wire_json({"request_id": request_key, "output": output, "metadata": metadata}) + "\n"
                    raw = line.encode("utf-8")
                    offset = spool.tell()
                    spool.write(raw)
                    if not index.add_received(request_key, offset, len(raw)):
                        raise TeacherStageError("DF384")
                    received_count += 1
                if received_count != item.job.received_records or received_count != expected_count:
                    raise TeacherStageError("DF382")
                if index.has_unknown_received():
                    raise TeacherStageError("DF385")
                temp = self.store.put_temp()
                count = 0
                try:
                    for section, expected in iter_request_sections(self.store, item.request.ref):
                        if section != "expected":
                            continue
                        request_key = expected.get("request_id")
                        if not isinstance(request_key, str):
                            raise TeacherStageError("DF380")
                        location = index.received_location(request_key)
                        if location is None:
                            raise TeacherStageError("DF383")
                        spool.seek(location[0])
                        raw = spool.read(location[1])
                        response = json.loads(raw.decode("utf-8"))
                        source_record_id = expected.get("source_record_id")
                        result = TeacherResult(
                            request_id=request_key,
                            source_record_id=str(source_record_id),
                            output=response["output"],
                            provider_id=item.job.provider,
                            model_id=item.job.model_id,
                            prompt_id=item.request.prompt_id,
                            prompt_version=item.request.prompt_version,
                            request_artifact_id=item.request.artifact.artifact_id,
                            request_artifact_hash=item.request.ref.content_hash,
                            response_artifact_id=item.response.artifact.artifact_id,
                            response_artifact_hash=item.response.ref.content_hash,
                            batch_identity=item.job.batch_identity,
                            attempt=item.job.attempt,
                            metadata=response.get("metadata", {}),
                        )
                        temp.write(result_line(result.__dict__))
                        count += 1
                    if count != expected_count:
                        raise TeacherStageError("DF383")
                    temp.close()
                    artifact_id = f"teacher-result-artifact:{uuid.uuid4()}"
                    ref = self.store.publish_atomic(temp, artifact_id=artifact_id)
                except Exception:
                    with suppress(OSError, ValueError):
                        temp.close()
                    raise
        except TeacherStageError:
            raise
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise TeacherStageError("DF386") from exc
        artifact = Artifact(
            artifact_id=ref.artifact_id,
            content_hash=ref.content_hash,
            size_bytes=self.store.stat(ref).size_bytes,
            media_type=MEDIA_TYPE,
            schema_id=RESULT_SCHEMA,
            schema_version="1",
            producer_stage_signature=self.signature(item),
            metadata={
                "result_count": count,
                "batch_identity": item.job.batch_identity,
                "attempt": item.job.attempt,
                "provider_id": item.job.provider,
                "model_id": item.job.model_id,
                "prompt_id": item.request.prompt_id,
                "prompt_version": item.request.prompt_version,
            },
            provenance={
                "request_artifact_id": item.request.artifact.artifact_id,
                "request_artifact_hash": item.request.ref.content_hash,
                "response_artifact_id": item.response.artifact.artifact_id,
                "response_artifact_hash": item.response.ref.content_hash,
                "contract": "m6-teacher-result-v1",
            },
        )
        yield TeacherResultArtifact(
            artifact=artifact,
            ref=ref,
            result_count=count,
            batch_identity=item.job.batch_identity,
            attempt=item.job.attempt,
        )


class ExternalTeacherStage(ProcessingStage):
    def __init__(self, coordinator: Any, *, memory_mb: int = 512):
        if type(memory_mb) is not int or memory_mb <= 0:
            raise ValueError("memory_mb must be a positive integer")
        self.coordinator = coordinator
        self._memory_mb = memory_mb

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="external_teacher",
            stage_class="dataforge.teachers.ExternalTeacherStage",
            stage_version="1",
            input=IOContract(REQUEST_SCHEMA, "1"),
            output=IOContract(RESPONSE_SCHEMA, "1"),
            resources=ResourceSpec(cpu=1.0, memory_mb=self._memory_mb, gpu=0, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=False),
            execution_kind="external",
            resumable=True,
        )

    def process(self, inputs: Iterable[ExternalTeacherInput], ctx: StageContext) -> Iterator[TeacherResponseArtifact]:
        del ctx
        item = _one(inputs, "DF300")
        if not isinstance(item, ExternalTeacherInput):
            raise TeacherStageError("DF300")
        result = self.coordinator.run_once(item.request, item.job)
        if isinstance(result, TeacherResponseArtifact):
            yield result
        elif result.status == ExternalJobState.READY:
            yield self.coordinator.response_for_job(result)
