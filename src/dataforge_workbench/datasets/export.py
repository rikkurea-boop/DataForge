from __future__ import annotations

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
from .config import DatasetExportConfig
from .models import (
    DatasetExportArtifact,
    DatasetExportInput,
    DatasetManifest,
    DatasetManifestArtifact,
    DatasetStageError,
    SplitAssignmentArtifact,
    TrainingRecordArtifact,
)
from .verify import verify_dataset_manifest
from .wire import accepted_from_dict, export_dict, split_from_dict

_TRAINING_SCHEMA = "dataforge.training-record.ndjson"
_SPLIT_SCHEMA = "dataforge.dataset-split.ndjson"
_EXPORT_SCHEMA = "dataforge.dataset-record.jsonl"
_MANIFEST_SCHEMA = "dataforge.dataset-manifest.json"


def export_policy_id(config: DatasetExportConfig | None = None) -> str:
    config = config or DatasetExportConfig()
    return digest_id(
        "export-policy",
        {
            "schema": "dataforge.export-policy.v1",
            "row_schema": config.export_schema,
            "fields": ["id", "input", "output", "source_group_id", "source_record_id"],
            "ordering": "accepted-record-order-within-split",
            "format": "jsonl",
        },
    )


def _normalize_input(inputs: Iterable[Any]) -> DatasetExportInput:
    iterator = iter(inputs)
    first = next(iterator, None)
    if isinstance(first, DatasetExportInput):
        if next(iterator, None) is not None:
            raise DatasetStageError("DF470", "export input has extra values")
        return first
    values = [first] if first is not None else []
    values.extend(iterator)
    accepted = next((value for value in values if isinstance(value, TrainingRecordArtifact)), None)
    split = next((value for value in values if isinstance(value, SplitAssignmentArtifact)), None)
    if accepted is None or split is None:
        raise DatasetStageError("DF470", "export inputs are incomplete")
    if len(values) != 2:
        raise DatasetStageError("DF470", "export input has extra values")
    return DatasetExportInput(accepted_training=accepted, split_assignment=split)


def _ref(artifact: Artifact | None) -> dict[str, str] | None:
    if artifact is None:
        return None
    return {"artifact_id": artifact.artifact_id, "content_hash": artifact.content_hash}


def _provenance_input(value: DatasetExportInput, key: str, hash_key: str) -> dict[str, str] | None:
    artifact = getattr(value, key)
    if artifact is not None:
        return _ref(artifact)
    provenance = value.accepted_training.artifact.provenance
    artifact_id = provenance.get(key + "_id")
    content_hash = provenance.get(hash_key)
    if isinstance(artifact_id, str) and isinstance(content_hash, str):
        return {"artifact_id": artifact_id, "content_hash": content_hash}
    return None


def _manifest_semantics(manifest: dict[str, Any]) -> dict[str, Any]:
    inputs = {
        key: (value.get("content_hash") if value else None)
        for key, value in manifest["inputs"].items()
    }
    intermediates = {
        key: value["content_hash"] for key, value in manifest["intermediates"].items()
    }
    exports = {
        key: {"content_hash": value["content_hash"], "record_count": value["record_count"]}
        for key, value in manifest["exports"].items()
    }
    return {
        "schema": "dataforge.dataset-id.v1",
        "policies": manifest["policies"],
        "split": manifest["split"],
        "inputs": inputs,
        "intermediates": intermediates,
        "counts": manifest["counts"],
        "exports": exports,
    }


class DatasetExportStage(ProcessingStage):
    def __init__(self, store: ArtifactStore, config: DatasetExportConfig | None = None) -> None:
        self.store = store
        self.config = config or DatasetExportConfig()
        self.export_policy_id = export_policy_id(self.config)

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="dataset_export",
            stage_class="dataforge.datasets.DatasetExportStage",
            stage_version="1",
            input=IOContract(_TRAINING_SCHEMA, "1"),
            output=IOContract(_EXPORT_SCHEMA, "1"),
            resources=ResourceSpec(cpu=1.0, memory_mb=512, gpu=0, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, value: DatasetExportInput | TrainingRecordArtifact) -> str:
        if isinstance(value, TrainingRecordArtifact):
            return stage_signature(
                self.spec.stage_class,
                self.spec.stage_version,
                {"export_policy_id": self.export_policy_id, "schema": f"{_EXPORT_SCHEMA}@1"},
                [value.ref.content_hash],
            )
        return stage_signature(
            self.spec.stage_class,
            self.spec.stage_version,
            {
                "export_policy_id": self.export_policy_id,
                "manifest_schema": f"{_MANIFEST_SCHEMA}@1",
            },
            [value.accepted_training.ref.content_hash, value.split_assignment.ref.content_hash],
        )

    stage_signature = signature

    def validate_input(self, item: Any, ctx: StageContext) -> None:
        del ctx
        value = item if isinstance(item, DatasetExportInput) else _normalize_input([item])
        for candidate, code, schema in (
            (value.accepted_training, "DF470", _TRAINING_SCHEMA),
            (value.split_assignment, "DF470", _SPLIT_SCHEMA),
        ):
            if not isinstance(candidate, (TrainingRecordArtifact, SplitAssignmentArtifact)):
                raise DatasetStageError(code, "export input is invalid")
            try:
                validate_artifact(self.store, candidate.artifact, candidate.ref, code)
            except ValueError as exc:
                raise DatasetStageError(code, "export Artifact is invalid") from exc
            if candidate.artifact.schema_id != schema or candidate.artifact.schema_version != "1":
                raise DatasetStageError(code, "export schema is invalid")

    def process(self, inputs: Iterable[Any], ctx: StageContext) -> Iterator[Any]:
        del ctx
        value = _normalize_input(inputs)
        self.validate_input(value, StageContext())
        temps = {name: self.store.put_temp() for name in ("train", "validation", "test")}
        counts = {"train": 0, "validation": 0, "test": 0}
        accepted_count = 0
        try:
            with self.store.open(value.accepted_training.ref) as accepted_stream, self.store.open(value.split_assignment.ref) as split_stream:
                accepted_rows = iter_jsonl(accepted_stream)
                split_rows = iter_jsonl(split_stream)
                while True:
                    accepted_row = next(accepted_rows, None)
                    split_row = next(split_rows, None)
                    if accepted_row is None or split_row is None:
                        if accepted_row is not None or split_row is not None:
                            raise DatasetStageError("DF471", "accepted/split streams have different lengths")
                        break
                    try:
                        record = accepted_from_dict(accepted_row)
                        assignment = split_from_dict(split_row)
                    except (TypeError, ValueError, KeyError) as exc:
                        raise DatasetStageError("DF470", "export row is invalid") from exc
                    if (
                        record.training_record_id != assignment.training_record_id
                        or record.source_record_id != assignment.source_record_id
                        or record.source_group_id != assignment.source_group_id
                    ):
                        raise DatasetStageError("DF471", "export row identity does not match")
                    write_json_line(temps[assignment.split], export_dict(record))
                    counts[assignment.split] += 1
                    accepted_count += 1
            for temp in temps.values():
                temp.close()
            signature = self.signature(value)
            refs = {
                split: self.store.publish_atomic(
                    temp, artifact_id=f"dataset-export-artifact:{split}:{signature}"
                )
                for split, temp in temps.items()
            }
        except DatasetStageError:
            for temp in temps.values():
                close_temp(temp)
            raise
        except Exception as exc:
            for temp in temps.values():
                close_temp(temp)
            raise DatasetStageError("DF474", "export stage failed") from exc
        exports: dict[str, dict[str, Any]] = {}
        artifacts: dict[str, Artifact] = {}
        for split, ref in refs.items():
            artifact = Artifact(
                artifact_id=ref.artifact_id,
                content_hash=ref.content_hash,
                size_bytes=self.store.stat(ref).size_bytes,
                media_type="application/x-ndjson",
                schema_id=_EXPORT_SCHEMA,
                schema_version="1",
                producer_stage_signature=signature,
                metadata={"record_count": counts[split], "split": split},
                provenance={
                    "accepted_training_artifact_id": value.accepted_training.artifact.artifact_id,
                    "accepted_training_artifact_hash": value.accepted_training.ref.content_hash,
                    "split_assignment_artifact_id": value.split_assignment.artifact.artifact_id,
                    "split_assignment_artifact_hash": value.split_assignment.ref.content_hash,
                },
            )
            artifacts[split] = artifact
            exports[split] = {
                "artifact_id": artifact.artifact_id,
                "content_hash": artifact.content_hash,
                "record_count": counts[split],
            }
        candidate_ref = _provenance_input(value, "candidate_artifact", "candidate_artifact_hash")
        qa_ref = _provenance_input(value, "qa_result_artifact", "qa_result_artifact_hash")
        record_ref = _provenance_input(value, "record_artifact", "record_artifact_hash")
        teacher_ref = _provenance_input(value, "teacher_result_artifact", "teacher_result_artifact_hash")
        policies = {
            "candidate_policy_id": str(value.accepted_training.artifact.provenance.get("candidate_policy_id", "")),
            "qa_policy_id": str(value.accepted_training.artifact.provenance.get("qa_policy_id", "")),
            "split_policy_id": str(value.split_assignment.artifact.provenance.get("split_policy_id", "")),
            "export_policy_id": self.export_policy_id,
        }
        split_provenance = value.split_assignment.artifact.provenance
        manifest_without_id = {
            "schema_id": _MANIFEST_SCHEMA,
            "schema_version": "1",
            "dataset_id": "",
            "policies": policies,
            "split": {
                "algorithm": "sha256-first8-mod10000-v1",
                "seed": split_provenance.get("seed", "dataforge-m7-v1"),
                "source_group_policy": split_provenance.get(
                    "source_group_policy", "asset_id_v1"
                ),
                "train_basis_points": int(
                    split_provenance.get("train_basis_points", 9000)
                ),
                "validation_basis_points": int(
                    split_provenance.get("validation_basis_points", 500)
                ),
                "test_basis_points": int(
                    split_provenance.get("test_basis_points", 500)
                ),
            },
            "inputs": {
                "record_artifact": record_ref,
                "teacher_result_artifact": teacher_ref,
            },
            "intermediates": {
                "candidate_artifact": candidate_ref,
                "qa_result_artifact": qa_ref,
                "accepted_training_artifact": _ref(value.accepted_training.artifact),
                "split_assignment_artifact": _ref(value.split_assignment.artifact),
            },
            "counts": {
                "candidate": int(
                    value.accepted_training.artifact.provenance.get(
                        "candidate_count", accepted_count
                    )
                ),
                "accepted": accepted_count,
                "rejected": int(
                    value.accepted_training.artifact.provenance.get(
                        "rejected_count", 0
                    )
                ),
                "suspicious": int(
                    value.accepted_training.artifact.provenance.get(
                        "suspicious_count", 0
                    )
                ),
            },
            "exports": exports,
        }
        dataset_id = digest_id("dataset", _manifest_semantics(manifest_without_id))
        manifest_dict = dict(manifest_without_id)
        manifest_dict["dataset_id"] = dataset_id
        verification = verify_dataset_manifest(self.store, manifest_dict)
        if not verification.ok:
            raise DatasetStageError(
                verification.findings[0] if verification.findings else "DF475",
                "manifest deep verification failed",
            )
        manifest_bytes = canonical_bytes(manifest_dict) + b"\n"
        manifest_temp = self.store.put_temp()
        try:
            manifest_temp.write(manifest_bytes)
            manifest_temp.close()
            manifest_ref = self.store.publish_atomic(
                manifest_temp, artifact_id=f"dataset-manifest-artifact:{dataset_id}"
            )
        except Exception:
            close_temp(manifest_temp)
            raise
        manifest_artifact = Artifact(
            artifact_id=manifest_ref.artifact_id,
            content_hash=manifest_ref.content_hash,
            size_bytes=self.store.stat(manifest_ref).size_bytes,
            media_type="application/json",
            schema_id=_MANIFEST_SCHEMA,
            schema_version="1",
            producer_stage_signature=signature,
            metadata={"dataset_id": dataset_id, "accepted_count": accepted_count},
            provenance={
                "candidate_artifact_id": candidate_ref["artifact_id"] if candidate_ref else None,
                "qa_result_artifact_id": qa_ref["artifact_id"] if qa_ref else None,
                "accepted_training_artifact_id": value.accepted_training.artifact.artifact_id,
                "split_assignment_artifact_id": value.split_assignment.artifact.artifact_id,
            },
        )
        manifest = DatasetManifest(
            schema_id=_MANIFEST_SCHEMA,
            schema_version="1",
            dataset_id=dataset_id,
            policies=policies,
            split=manifest_dict["split"],
            inputs=manifest_dict["inputs"],
            intermediates=manifest_dict["intermediates"],
            counts=manifest_dict["counts"],
            exports=exports,
        )
        for split in ("train", "validation", "test"):
            yield DatasetExportArtifact(artifacts[split], refs[split], split, counts[split])
        yield DatasetManifestArtifact(manifest_artifact, manifest_ref, manifest)
