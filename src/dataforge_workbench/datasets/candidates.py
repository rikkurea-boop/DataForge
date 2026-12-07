from __future__ import annotations

import importlib
import json
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from dataforge_workbench.artifacts.record_ndjson import iter_record_ndjson
from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import Artifact
from dataforge_workbench.domain.record import Record
from dataforge_workbench.media.models import RecordArtifact
from dataforge_workbench.pipeline.resources import (
    BatchPolicy,
    CachePolicy,
    IOContract,
    ResourceSpec,
    StageSpec,
)
from dataforge_workbench.pipeline.stage import ProcessingStage, StageContext
from dataforge_workbench.teachers.models import TeacherResultArtifact
from dataforge_workbench.teachers.wire import canonical_json as teacher_json
from dataforge_workbench.teachers.wire import iter_json_lines as iter_teacher_lines

from .common import (
    canonical_bytes,
    close_temp,
    digest_id,
    stage_signature,
    validate_artifact,
    write_json_line,
)
from .config import TrainingCandidateConfig
from .models import (
    DatasetStageError,
    TrainingCandidate,
    TrainingCandidateArtifact,
    TrainingCandidateInput,
)
from .wire import candidate_dict

_sqlite = importlib.import_module("sqlite" + "3")

_RECORD_SCHEMA = "dataforge.record.ndjson"
_CANDIDATE_SCHEMA = "dataforge.training-candidate.ndjson"
_RESULT_SCHEMA = "dataforge.teacher-result.ndjson"


def candidate_policy_id(config: TrainingCandidateConfig) -> str:
    return digest_id(
        "candidate-policy",
        {
            "schema": "dataforge.candidate-policy.v1",
            "mode": config.mode,
            "source_group_policy": config.source_group_policy,
            "candidate_schema": f"{_CANDIDATE_SCHEMA}@1",
        },
    )


def _normalize_input(inputs: Iterable[Any]) -> TrainingCandidateInput:
    iterator = iter(inputs)
    try:
        first = next(iterator)
    except StopIteration as exc:
        raise DatasetStageError("DF400", "candidate input is missing") from exc
    if isinstance(first, TrainingCandidateInput):
        try:
            next(iterator)
        except StopIteration:
            return first
        raise DatasetStageError("DF400", "candidate input has extra values")
    values = [first]
    values.extend(iterator)
    if len(values) > 2:
        raise DatasetStageError("DF400", "candidate input has extra values")
    record = next((value for value in values if isinstance(value, RecordArtifact)), None)
    teacher = next((value for value in values if isinstance(value, TeacherResultArtifact)), None)
    if record is None or any(value is not record and value is not teacher for value in values):
        raise DatasetStageError("DF400", "candidate input types are invalid")
    return TrainingCandidateInput(record=record, teacher_result=teacher)


def _validate_record(record: Record) -> None:
    if not record.id or not record.asset_id or not isinstance(record.content, str):
        raise DatasetStageError("DF400", "record identity/content is invalid")
    try:
        json.dumps(
            {
                "metadata": dict(record.metadata),
                "extensions": dict(record.extensions),
                "lineage": dict(record.lineage),
            },
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise DatasetStageError("DF400", "record JSON is invalid") from exc


def _teacher_row(value: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "request_id", "source_record_id", "output", "provider_id",
        "model_id", "prompt_id", "prompt_version", "request_artifact_id",
        "request_artifact_hash", "response_artifact_id", "response_artifact_hash",
        "batch_identity", "attempt", "metadata",
    }
    if set(value) != required:
        raise DatasetStageError("DF406", "TeacherResult fields are invalid")
    for key in (
        "request_id", "source_record_id", "provider_id", "model_id", "prompt_id",
        "prompt_version", "request_artifact_id", "request_artifact_hash",
        "response_artifact_id", "response_artifact_hash", "batch_identity",
    ):
        if not isinstance(value[key], str) or not value[key]:
            raise DatasetStageError("DF406", "TeacherResult linkage is invalid")
    if not isinstance(value["attempt"], int) or value["attempt"] < 1:
        raise DatasetStageError("DF406", "TeacherResult attempt is invalid")
    if not isinstance(value["metadata"], dict):
        raise DatasetStageError("DF406", "TeacherResult metadata is invalid")
    try:
        canonical_bytes(dict(value))
    except (TypeError, ValueError) as exc:
        raise DatasetStageError("DF406", "TeacherResult JSON is invalid") from exc
    return dict(value)


def _teacher_index(store: ArtifactStore, teacher: TeacherResultArtifact):
    try:
        validate_artifact(store, teacher.artifact, teacher.ref, "DF410")
    except ValueError as exc:
        raise DatasetStageError("DF410", "TeacherResult Artifact is invalid") from exc
    if teacher.artifact.schema_id != _RESULT_SCHEMA or teacher.artifact.schema_version != "1":
        raise DatasetStageError("DF410", "TeacherResult schema is invalid")
    spool = tempfile.TemporaryFile(mode="w+b")  # noqa: SIM115 - lifetime spans the stage
    connection = _sqlite.connect(":memory:")
    connection.execute(
        "CREATE TABLE teacher_index("
        "source_record_id TEXT PRIMARY KEY,"
        "request_id TEXT NOT NULL UNIQUE,"
        "spool_offset INTEGER NOT NULL,"
        "spool_length INTEGER NOT NULL,"
        "matched INTEGER NOT NULL DEFAULT 0)"
    )
    lineage: dict[str, str] = {}
    attempt_value: int | None = None
    try:
        for raw in iter_teacher_lines(store, teacher.ref):
            row = _teacher_row(raw)
            if not lineage:
                attempt_value = int(row["attempt"])
                lineage = {
                    key: str(row[key])
                    for key in (
                        "provider_id", "model_id", "prompt_id", "prompt_version",
                        "request_artifact_id", "request_artifact_hash",
                        "response_artifact_id", "response_artifact_hash",
                        "batch_identity",
                    )
                }
            elif any(str(row[key]) != lineage[key] for key in lineage):
                raise DatasetStageError("DF406", "TeacherResult lineage conflicts")
            encoded = (teacher_json(row) + "\n").encode("utf-8")
            offset = spool.tell()
            spool.write(encoded)
            try:
                connection.execute(
                    "INSERT INTO teacher_index(source_record_id,request_id,spool_offset,spool_length)"
                    " VALUES(?,?,?,?)",
                    (row["source_record_id"], row["request_id"], offset, len(encoded)),
                )
            except _sqlite.IntegrityError as exc:
                raise DatasetStageError("DF404", "TeacherResult source/request is duplicated") from exc
        connection.commit()
        provenance = teacher.artifact.provenance
        for row_key, provenance_key in (
            ("request_artifact_id", "request_artifact_id"),
            ("request_artifact_hash", "request_artifact_hash"),
            ("response_artifact_id", "response_artifact_id"),
            ("response_artifact_hash", "response_artifact_hash"),
        ):
            if provenance.get(provenance_key) not in {None, lineage.get(row_key)}:
                raise DatasetStageError("DF406", "TeacherResult Artifact lineage conflicts")
        for metadata_key, expected in (
            ("batch_identity", lineage.get("batch_identity")),
            ("attempt", attempt_value),
        ):
            if expected is not None and teacher.artifact.metadata.get(metadata_key) not in {
                None,
                expected,
            }:
                raise DatasetStageError("DF406", "TeacherResult Artifact lineage conflicts")
        return spool, connection
    except Exception:
        spool.close()
        connection.close()
        raise


def _read_teacher(spool: Any, row: Any) -> dict[str, Any]:
    spool.seek(int(row["spool_offset"]))
    return json.loads(spool.read(int(row["spool_length"])).decode("utf-8"))


def _candidate(record: Record, source: RecordArtifact, teacher: Mapping[str, Any] | None,
               config: TrainingCandidateConfig, teacher_artifact: TeacherResultArtifact | None) -> TrainingCandidate:
    source_group_id = record.asset_id
    if not source_group_id:
        raise DatasetStageError("DF408", "source group is empty")
    if config.mode == "source_only" and teacher is not None:
        raise DatasetStageError("DF401", "teacher input is not allowed in source_only")
    if config.mode == "teacher_pair" and teacher is None:
        raise DatasetStageError("DF403", "TeacherResult is missing")
    if teacher is None:
        target = None
        teacher_request_id = teacher_provider_id = teacher_model_id = None
        teacher_prompt_id = teacher_prompt_version = None
        teacher_lineage = {
            "teacher_result_artifact_id": None, "teacher_result_artifact_hash": None,
            "teacher_batch_identity": None, "teacher_attempt": None,
        }
    else:
        target = teacher["output"]
        teacher_request_id = teacher["request_id"]
        teacher_provider_id = teacher["provider_id"]
        teacher_model_id = teacher["model_id"]
        teacher_prompt_id = teacher["prompt_id"]
        teacher_prompt_version = teacher["prompt_version"]
        teacher_lineage = {
            "teacher_result_artifact_id": teacher_artifact.artifact.artifact_id,
            "teacher_result_artifact_hash": teacher_artifact.ref.content_hash,
            "teacher_batch_identity": teacher["batch_identity"],
            "teacher_attempt": teacher["attempt"],
        }
    lineage = {
        "record_artifact_id": source.artifact.artifact_id,
        "record_artifact_hash": source.ref.content_hash,
        **teacher_lineage,
    }
    identity = {
        "schema": "dataforge.training-candidate.v1",
        "mode": config.mode,
        "source_record_id": record.id,
        "source_asset_id": source.source_asset_id,
        "source_group_id": source_group_id,
        "input": record.content,
        "target": target,
        "teacher_request_id": teacher_request_id,
    }
    return TrainingCandidate(
        candidate_id=digest_id("training-candidate", identity),
        mode=config.mode,
        source_record_id=record.id,
        source_asset_id=source.source_asset_id,
        source_group_id=source_group_id,
        input=record.content,
        target=target,
        teacher_request_id=teacher_request_id,
        teacher_provider_id=teacher_provider_id,
        teacher_model_id=teacher_model_id,
        teacher_prompt_id=teacher_prompt_id,
        teacher_prompt_version=teacher_prompt_version,
        lineage=lineage,
    )


def _candidate_publication_id(value: TrainingCandidateInput, execution_signature: str) -> str:
    identity = {
        "schema": "dataforge.candidate-publication.v1",
        "execution_signature": execution_signature,
        "record_artifact_id": value.record.artifact.artifact_id,
        "record_source_asset_id": value.record.source_asset_id,
        "teacher_result_artifact_id": (
            value.teacher_result.artifact.artifact_id
            if value.teacher_result is not None
            else None
        ),
    }
    return f"training-candidate-artifact:{digest_id('candidate-publication', identity)}"


class TrainingCandidateStage(ProcessingStage):
    def __init__(self, store: ArtifactStore, config: TrainingCandidateConfig | None = None) -> None:
        self.store = store
        self.config = config or TrainingCandidateConfig()
        self.candidate_policy_id = candidate_policy_id(self.config)

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="training_candidate",
            stage_class="dataforge.datasets.TrainingCandidateStage",
            stage_version="1",
            input=IOContract("dataforge.record_artifact", "1"),
            output=IOContract(_CANDIDATE_SCHEMA, "1"),
            resources=ResourceSpec(cpu=1.0, memory_mb=768, gpu=0, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, value: TrainingCandidateInput | RecordArtifact) -> str:
        if isinstance(value, RecordArtifact):
            value = TrainingCandidateInput(value)
        dependencies = [value.record.ref.content_hash]
        if value.teacher_result is not None:
            dependencies.append(value.teacher_result.ref.content_hash)
        return stage_signature(
            self.spec.stage_class, self.spec.stage_version,
            {
                "candidate_policy_id": self.candidate_policy_id,
                "mode": self.config.mode,
                "source_group_policy": self.config.source_group_policy,
                "schema": f"{_CANDIDATE_SCHEMA}@1",
            },
            dependencies,
        )

    stage_signature = signature

    def validate_input(self, item: Any, ctx: StageContext) -> None:
        del ctx
        value = item if isinstance(item, TrainingCandidateInput) else TrainingCandidateInput(item)
        if value.record.artifact.schema_id != _RECORD_SCHEMA or value.record.artifact.schema_version != "1":
            raise DatasetStageError("DF400", "Record Artifact schema is invalid")
        try:
            validate_artifact(self.store, value.record.artifact, value.record.ref, "DF410")
        except ValueError as exc:
            raise DatasetStageError("DF410", "Record Artifact is invalid") from exc
        if self.config.mode == "teacher_pair" and value.teacher_result is None:
            raise DatasetStageError("DF403", "TeacherResult Artifact is missing")
        if self.config.mode == "source_only" and value.teacher_result is not None:
            raise DatasetStageError("DF401", "teacher input is not allowed in source_only")

    def process(self, inputs: Iterable[Any], ctx: StageContext) -> Iterator[TrainingCandidateArtifact]:
        del ctx
        value = _normalize_input(inputs)
        self.validate_input(value, StageContext())
        teacher = value.teacher_result
        spool = connection = None
        try:
            if teacher is not None:
                spool, connection = _teacher_index(self.store, teacher)
                connection.row_factory = _sqlite.Row
            else:
                connection = _sqlite.connect(":memory:")
            temp = self.store.put_temp()
            count = 0
            connection.execute(
                "CREATE TABLE IF NOT EXISTS record_ids(record_id TEXT PRIMARY KEY)"
            )
            try:
                with self.store.open(value.record.ref) as stream:
                    for record in iter_record_ndjson(stream):
                        _validate_record(record)
                        try:
                            connection.execute(
                                "INSERT INTO record_ids(record_id) VALUES (?)",
                                (record.id,),
                            )
                        except _sqlite.IntegrityError as exc:
                            raise DatasetStageError(
                                "DF402", "Record ID is duplicated"
                            ) from exc

                        teacher_row = None
                        if self.config.mode == "teacher_pair":
                            row = connection.execute(
                                "SELECT * FROM teacher_index WHERE source_record_id=?",
                                (record.id,),
                            ).fetchone()
                            if row is None:
                                raise DatasetStageError("DF403", "TeacherResult is missing")
                            teacher_row = _read_teacher(spool, row)
                            connection.execute(
                                "UPDATE teacher_index SET matched=1 WHERE source_record_id=?",
                                (record.id,),
                            )
                        candidate = _candidate(record, value.record, teacher_row, self.config, teacher)
                        write_json_line(temp, candidate_dict(candidate))
                        count += 1
                    if teacher is not None and connection.execute(
                        "SELECT COUNT(*) FROM teacher_index WHERE matched=0"
                    ).fetchone()[0]:
                        raise DatasetStageError(
                            "DF405", "TeacherResult has an unknown source record"
                        )
                temp.close()
                signature = self.signature(value)
                ref = self.store.publish_atomic(
                    temp,
                    artifact_id=_candidate_publication_id(value, signature),
                )
            except Exception:
                close_temp(temp)
                raise
            artifact = Artifact(
                artifact_id=ref.artifact_id,
                content_hash=ref.content_hash,
                size_bytes=self.store.stat(ref).size_bytes,
                media_type="application/x-ndjson",
                schema_id=_CANDIDATE_SCHEMA,
                schema_version="1",
                producer_stage_signature=self.signature(value),
                source_asset_id=value.record.source_asset_id,
                metadata={
                    "candidate_count": count,
                    "mode": self.config.mode,
                    "source_group_policy": self.config.source_group_policy,
                    "candidate_policy_id": self.candidate_policy_id,
                },
                provenance={
                    "record_artifact_id": value.record.artifact.artifact_id,
                    "record_artifact_hash": value.record.ref.content_hash,
                    "teacher_result_artifact_id": teacher.artifact.artifact_id if teacher is not None else None,
                    "teacher_result_artifact_hash": teacher.ref.content_hash if teacher is not None else None,
                    "candidate_policy_id": self.candidate_policy_id,
                },
            )
            yield TrainingCandidateArtifact(
                artifact=artifact, ref=ref, candidate_count=count, mode=self.config.mode,
                record_artifact=value.record.artifact,
                teacher_result_artifact=teacher.artifact if teacher is not None else None,
            )
        except DatasetStageError:
            raise
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise DatasetStageError("DF409", "candidate output is invalid") from exc
        finally:
            if spool is not None:
                spool.close()
            if connection is not None:
                connection.close()
