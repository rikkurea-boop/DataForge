from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Iterator
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.datasets.common import (
    canonical_bytes,
    close_temp,
    iter_jsonl,
    stage_signature,
    validate_artifact,
)
from dataforge_workbench.datasets.models import DatasetStageError
from dataforge_workbench.datasets.wire import candidate_from_dict, qa_from_dict
from dataforge_workbench.domain.artifact import Artifact
from dataforge_workbench.pipeline.resources import (
    BatchPolicy,
    CachePolicy,
    IOContract,
    ResourceSpec,
    StageSpec,
)
from dataforge_workbench.pipeline.stage import ProcessingStage, StageContext
from dataforge_workbench.state._transient_sqlite import transient_sqlite

from .models import (
    ReviewSelectionArtifact,
    ReviewSelectionConfig,
    ReviewSelectionInput,
    ReviewSelectionRow,
)
from .wire import (
    finding_wire,
    qa_identity,
    selection_dict,
    selection_policy_id,
    selection_row_id,
)


class ReviewSelectionStage(ProcessingStage):
    """Build deterministic review work from M7 Candidate and QA Artifacts."""

    def __init__(self, store: ArtifactStore, config: ReviewSelectionConfig | None = None) -> None:
        self.store = store
        self.config = config or ReviewSelectionConfig()
        if self.config.policy != "reject-and-suspicious-v1":
            raise ValueError("unsupported review selection policy")
        self.selection_policy_id = selection_policy_id()

    @staticmethod
    def _candidate_schema_version(value: ReviewSelectionInput) -> str:
        version = value.candidates.artifact.schema_version
        if version not in {"1", "2"}:
            raise DatasetStageError("DF428", "candidate schema version is unsupported")
        return version

    def _policy_id(self, value: ReviewSelectionInput) -> str:
        return selection_policy_id(self._candidate_schema_version(value))

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="review_selection",
            stage_class="dataforge.reviews.ReviewSelectionStage",
            stage_version="1",
            input=IOContract("dataforge.review_selection_input", "1"),
            output=IOContract("dataforge.review-selection.ndjson", "1"),
            resources=ResourceSpec(cpu=1.0, memory_mb=512, gpu=0, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, value: ReviewSelectionInput) -> str:
        return stage_signature(
            self.spec.stage_class,
            self.spec.stage_version,
            {
                "selection_policy_id": self._policy_id(value),
                "candidate_schema": (
                    f"dataforge.training-candidate.ndjson@{self._candidate_schema_version(value)}"
                ),
                "qa_schema": "dataforge.qa-result.ndjson@1",
            },
            [value.candidates.ref.content_hash, value.qa_results.ref.content_hash],
        )

    stage_signature = signature

    def validate_input(self, item: Any, ctx: StageContext) -> None:
        del ctx
        if not isinstance(item, ReviewSelectionInput):
            raise DatasetStageError("DF428", "review selection input is invalid")
        candidate_version = self._candidate_schema_version(item)
        candidate_mode = item.candidates.mode
        if (
            (candidate_version == "1" and candidate_mode not in {"source_only", "teacher_pair"})
            or (candidate_version == "2" and candidate_mode != "source_pair")
        ):
            raise DatasetStageError("DF428", "candidate mode and schema version differ")
        for wrapped, schema, expected_version, code in (
            (
                item.candidates,
                "dataforge.training-candidate.ndjson",
                candidate_version,
                "DF428",
            ),
            (item.qa_results, "dataforge.qa-result.ndjson", "1", "DF428"),
        ):
            try:
                validate_artifact(self.store, wrapped.artifact, wrapped.ref, code)
            except ValueError as exc:
                raise DatasetStageError(code, "review selection Artifact is invalid") from exc
            if (
                wrapped.artifact.schema_id != schema
                or wrapped.artifact.schema_version != expected_version
            ):
                raise DatasetStageError(code, "review selection schema is invalid")
            count = wrapped.artifact.metadata.get("candidate_count")
            if count is None and schema == "dataforge.qa-result.ndjson":
                count = wrapped.artifact.metadata.get("candidate")
            if not isinstance(count, int) or count < 0 or count != wrapped.candidate_count:
                raise DatasetStageError(code, "review selection count metadata is invalid")

    def _build_index(self, value: ReviewSelectionInput) -> tuple[int, int]:
        with transient_sqlite() as index:
            index.execute("CREATE TABLE candidates(candidate_id TEXT PRIMARY KEY, source_record_id TEXT NOT NULL, source_group_id TEXT NOT NULL, ordinal INTEGER NOT NULL UNIQUE)")
            index.execute("CREATE TABLE qa(candidate_id TEXT PRIMARY KEY, qa_result_id TEXT NOT NULL UNIQUE, source_record_id TEXT NOT NULL, source_group_id TEXT NOT NULL, status TEXT NOT NULL, findings_json TEXT NOT NULL)")
            with self.store.open(value.candidates.ref) as stream:
                for ordinal, row in enumerate(iter_jsonl(stream)):
                    try:
                        candidate = candidate_from_dict(
                            row,
                            schema_version=value.candidates.artifact.schema_version,
                        )
                        if candidate.mode != value.candidates.mode:
                            raise ValueError("candidate mode")
                    except (TypeError, ValueError, KeyError) as exc:
                        raise DatasetStageError("DF428", "candidate identity is invalid") from exc
                    try:
                        index.execute(
                            "INSERT INTO candidates(candidate_id,source_record_id,source_group_id,ordinal) VALUES(?,?,?,?)",
                            (candidate.candidate_id, candidate.source_record_id, candidate.source_group_id, ordinal),
                        )
                    except Exception as exc:  # sqlite error is deliberately hidden at this boundary
                        raise DatasetStageError("DF431", "candidate identities are not unique") from exc
            with self.store.open(value.qa_results.ref) as stream:
                for row in iter_jsonl(stream):
                    try:
                        result = qa_from_dict(row)
                        if result.status not in {"ACCEPT", "REJECT", "SUSPICIOUS"}:
                            raise ValueError("status")
                        if result.qa_result_id != qa_identity(result):
                            raise ValueError("qa identity")
                        if any(
                            item.severity not in {"REJECT", "SUSPICIOUS"}
                            or not item.validator_id
                            or not item.detail_code
                            for item in result.findings
                        ):
                            raise ValueError("finding")
                    except (TypeError, ValueError, KeyError) as exc:
                        raise DatasetStageError("DF430", "QA identity or status is invalid") from exc
                    candidate_row = index.execute(
                        "SELECT source_record_id,source_group_id FROM candidates WHERE candidate_id=?",
                        (result.candidate_id,),
                    ).fetchone()
                    if candidate_row is None:
                        raise DatasetStageError("DF429", "QA candidate is unknown")
                    if (result.source_record_id, result.source_group_id) != tuple(candidate_row):
                        raise DatasetStageError("DF429", "Candidate and QA source lineage differs")
                    try:
                        index.execute(
                            "INSERT INTO qa(candidate_id,qa_result_id,source_record_id,source_group_id,status,findings_json) VALUES(?,?,?,?,?,?)",
                            (
                                result.candidate_id,
                                result.qa_result_id,
                                result.source_record_id,
                                result.source_group_id,
                                result.status,
                                json.dumps([finding_wire(item) for item in result.findings], sort_keys=True, separators=(",", ":")),
                            ),
                        )
                    except Exception as exc:
                        raise DatasetStageError("DF429", "QA identities are not unique") from exc
            candidate_count = int(index.execute("SELECT COUNT(*) FROM candidates").fetchone()[0])
            qa_count = int(index.execute("SELECT COUNT(*) FROM qa").fetchone()[0])
            if candidate_count != value.candidates.candidate_count or qa_count != value.qa_results.candidate_count:
                raise DatasetStageError("DF429", "Artifact counts do not match rows")
            if candidate_count != qa_count:
                raise DatasetStageError("DF429", "Candidate and QA sets differ")
            missing = index.execute("SELECT COUNT(*) FROM candidates c LEFT JOIN qa q ON q.candidate_id=c.candidate_id WHERE q.candidate_id IS NULL").fetchone()[0]
            if missing:
                raise DatasetStageError("DF429", "Candidate has no QA result")
            selected = int(index.execute("SELECT COUNT(*) FROM qa WHERE status IN ('REJECT','SUSPICIOUS')").fetchone()[0])
            return candidate_count, selected

    def process(self, inputs: Iterable[Any], ctx: StageContext) -> Iterator[Any]:
        del ctx
        iterator = iter(inputs)
        try:
            value = next(iterator)
        except StopIteration as exc:
            raise DatasetStageError("DF428", "review selection input is missing") from exc
        if next(iterator, None) is not None or not isinstance(value, ReviewSelectionInput):
            raise DatasetStageError("DF428", "review selection input is invalid")
        self.validate_input(value, StageContext())
        candidate_count, selection_count = self._build_index(value)
        temp = self.store.put_temp()
        policy_id = self._policy_id(value)
        try:
            with transient_sqlite() as index:
                index.execute("CREATE TABLE qa(candidate_id TEXT PRIMARY KEY, qa_result_id TEXT NOT NULL, source_record_id TEXT NOT NULL, source_group_id TEXT NOT NULL, status TEXT NOT NULL, findings_json TEXT NOT NULL)")
                with self.store.open(value.qa_results.ref) as stream:
                    for row in iter_jsonl(stream):
                        result = qa_from_dict(row)
                        index.execute(
                            "INSERT INTO qa VALUES(?,?,?,?,?,?)",
                            (result.candidate_id, result.qa_result_id, result.source_record_id, result.source_group_id, result.status, json.dumps([finding_wire(item) for item in result.findings], sort_keys=True, separators=(",", ":"))),
                        )
                with self.store.open(value.candidates.ref) as stream:
                    for ordinal, row in enumerate(iter_jsonl(stream)):
                        candidate = candidate_from_dict(
                            row,
                            schema_version=value.candidates.artifact.schema_version,
                        )
                        match = index.execute("SELECT qa_result_id,source_record_id,source_group_id,status,findings_json FROM qa WHERE candidate_id=?", (candidate.candidate_id,)).fetchone()
                        if match is None:
                            raise DatasetStageError("DF429", "Candidate and QA sets differ")
                        status = match[3]
                        if status not in {"REJECT", "SUSPICIOUS"}:
                            continue
                        findings = json.loads(match[4])
                        wire = selection_dict(
                            ReviewSelectionRow(
                                selection_id=selection_row_id(policy_id=policy_id, candidate_id=candidate.candidate_id, qa_result_id=match[0], qa_status=status, findings=findings),
                                selection_policy_id=policy_id,
                                candidate_id=candidate.candidate_id,
                                qa_result_id=match[0],
                                source_record_id=match[1],
                                source_group_id=match[2],
                                qa_status=status,
                                findings=tuple(findings),
                                candidate_ordinal=ordinal,
                            )
                        )
                        temp.write(canonical_bytes(wire) + b"\n")
            temp.close()
            signature = self.signature(value)
            artifact_id = f"review-selection-artifact:{uuid.uuid4().hex}"
            ref = self.store.publish_atomic(temp, artifact_id=artifact_id)
            artifact = Artifact(
                artifact_id=ref.artifact_id,
                content_hash=ref.content_hash,
                size_bytes=self.store.stat(ref).size_bytes,
                media_type="application/x-ndjson",
                schema_id="dataforge.review-selection.ndjson",
                schema_version="1",
                producer_stage_signature=signature,
                metadata={"candidate_count": candidate_count, "selection_count": selection_count, "selection_policy_id": policy_id},
                provenance={"candidate_artifact_id": value.candidates.artifact.artifact_id, "candidate_artifact_hash": value.candidates.ref.content_hash, "qa_artifact_id": value.qa_results.artifact.artifact_id, "qa_artifact_hash": value.qa_results.ref.content_hash},
            )
        except DatasetStageError:
            close_temp(temp)
            raise
        except Exception as exc:
            close_temp(temp)
            raise DatasetStageError("DF432", "review selection output is invalid") from exc
        yield ReviewSelectionArtifact(artifact, ref, candidate_count, selection_count, policy_id)
