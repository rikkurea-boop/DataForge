from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import Artifact
from dataforge_workbench.pipeline.resources import (
    BatchPolicy,
    CachePolicy,
    IOContract,
    ResourceSpec,
    StageSpec,
)
from dataforge_workbench.pipeline.stage import ProcessingStage, StageContext

from .common import (
    canonical_bytes,
    close_temp,
    digest_id,
    iter_jsonl,
    stage_signature,
    validate_artifact,
    write_json_line,
)
from .config import DatasetSplitConfig
from .models import (
    DatasetStageError,
    SplitAssignment,
    SplitAssignmentArtifact,
    TrainingRecordArtifact,
)
from .wire import accepted_from_dict, split_dict

_TRAINING_SCHEMA = "dataforge.training-record.ndjson"
_SPLIT_SCHEMA = "dataforge.dataset-split.ndjson"


def split_policy_id(config: DatasetSplitConfig) -> str:
    return digest_id(
        "split-policy",
        {
            "schema": "dataforge.split-policy.v1",
            "algorithm": "sha256-first8-mod10000-v1",
            "seed": config.seed,
            "group_policy": config.source_group_policy,
            "train_basis_points": config.train_basis_points,
            "validation_basis_points": config.validation_basis_points,
            "test_basis_points": config.test_basis_points,
        },
    )


def split_bucket(source_group_id: str, config: DatasetSplitConfig | None = None) -> int:
    config = config or DatasetSplitConfig()
    payload = {
        "schema": "dataforge.split-bucket.v1",
        "seed": config.seed,
        "source_group_id": source_group_id,
    }
    digest = hashlib.sha256(canonical_bytes(payload)).digest()
    return int.from_bytes(digest[:8], "big", signed=False) % 10000


def _split_for_bucket(bucket: int, config: DatasetSplitConfig) -> str:
    if bucket < config.train_basis_points:
        return "train"
    if bucket < config.train_basis_points + config.validation_basis_points:
        return "validation"
    return "test"


def _assignment(value: Any, config: DatasetSplitConfig, policy: str) -> SplitAssignment:
    bucket = split_bucket(value.source_group_id, config)
    split = _split_for_bucket(bucket, config)
    return SplitAssignment(
        split_assignment_id=digest_id(
            "split-assignment",
            {
                "schema": "dataforge.split-assignment.v1",
                "training_record_id": value.training_record_id,
                "source_group_id": value.source_group_id,
                "split": split,
                "split_policy_id": policy,
            },
        ),
        training_record_id=value.training_record_id,
        source_record_id=value.source_record_id,
        source_group_id=value.source_group_id,
        split=split,
        split_policy_id=policy,
    )


class DatasetSplitStage(ProcessingStage):
    def __init__(self, store: ArtifactStore, config: DatasetSplitConfig | None = None) -> None:
        self.store = store
        self.config = config or DatasetSplitConfig()
        self.split_policy_id = split_policy_id(self.config)

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="dataset_split",
            stage_class="dataforge.datasets.DatasetSplitStage",
            stage_version="1",
            input=IOContract(_TRAINING_SCHEMA, "1"),
            output=IOContract(_SPLIT_SCHEMA, "1"),
            resources=ResourceSpec(cpu=0.5, memory_mb=256, gpu=0, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, value: TrainingRecordArtifact) -> str:
        return stage_signature(
            self.spec.stage_class,
            self.spec.stage_version,
            {
                "split_policy_id": self.split_policy_id,
                "schema": f"{_SPLIT_SCHEMA}@1",
            },
            [value.ref.content_hash],
        )

    stage_signature = signature

    def validate_input(self, item: Any, ctx: StageContext) -> None:
        del ctx
        if not isinstance(item, TrainingRecordArtifact):
            raise DatasetStageError("DF450", "training Artifact input is invalid")
        try:
            validate_artifact(self.store, item.artifact, item.ref, "DF450")
        except ValueError as exc:
            raise DatasetStageError("DF450", "training Artifact is invalid") from exc
        if item.artifact.schema_id != _TRAINING_SCHEMA or item.artifact.schema_version != "1":
            raise DatasetStageError("DF450", "training schema is invalid")

    def process(self, inputs: Iterable[TrainingRecordArtifact], ctx: StageContext) -> Iterator[SplitAssignmentArtifact]:
        del ctx
        iterator = iter(inputs)
        training = next(iterator, None)
        if training is not None and next(iterator, None) is not None:
            raise DatasetStageError("DF450", "training input has extra values")
        if not isinstance(training, TrainingRecordArtifact):
            raise DatasetStageError("DF450", "training Artifact input is invalid")
        self.validate_input(training, StageContext())
        temp = self.store.put_temp()
        count = 0
        try:
            with self.store.open(training.ref) as stream:
                for row in iter_jsonl(stream):
                    try:
                        record = accepted_from_dict(row)
                    except (TypeError, ValueError, KeyError) as exc:
                        raise DatasetStageError("DF450", "training record is invalid") from exc
                    write_json_line(temp, split_dict(_assignment(record, self.config, self.split_policy_id)))
                    count += 1
            temp.close()
            signature = self.signature(training)
            ref = self.store.publish_atomic(temp, artifact_id=f"dataset-split-artifact:{signature}")
        except DatasetStageError:
            close_temp(temp)
            raise
        except Exception as exc:
            close_temp(temp)
            raise DatasetStageError("DF455", "split stage failed") from exc
        artifact = Artifact(
            artifact_id=ref.artifact_id,
            content_hash=ref.content_hash,
            size_bytes=self.store.stat(ref).size_bytes,
            media_type="application/x-ndjson",
            schema_id=_SPLIT_SCHEMA,
            schema_version="1",
            producer_stage_signature=signature,
            metadata={"record_count": count, "split_policy_id": self.split_policy_id},
            provenance=dict(training.artifact.provenance) | {
                "accepted_training_artifact_id": training.artifact.artifact_id,
                "accepted_training_artifact_hash": training.ref.content_hash,
                "split_policy_id": self.split_policy_id,
                "seed": self.config.seed,
                "source_group_policy": self.config.source_group_policy,
                "train_basis_points": self.config.train_basis_points,
                "validation_basis_points": self.config.validation_basis_points,
                "test_basis_points": self.config.test_basis_points,
            },
        )
        yield SplitAssignmentArtifact(artifact, ref, count, training.artifact)
