from __future__ import annotations

from typing import Any

from .common import canonical_json, digest_id
from .models import (
    AcceptedTrainingRecord,
    QAFinding,
    QAResult,
    SplitAssignment,
    TrainingCandidate,
)


def candidate_dict(value: TrainingCandidate) -> dict[str, Any]:
    return {
        "candidate_id": value.candidate_id,
        "mode": value.mode,
        "source_record_id": value.source_record_id,
        "source_asset_id": value.source_asset_id,
        "source_group_id": value.source_group_id,
        "input": value.input,
        "target": value.target,
        "teacher_request_id": value.teacher_request_id,
        "teacher_provider_id": value.teacher_provider_id,
        "teacher_model_id": value.teacher_model_id,
        "teacher_prompt_id": value.teacher_prompt_id,
        "teacher_prompt_version": value.teacher_prompt_version,
        "lineage": dict(value.lineage),
    }


def candidate_from_dict(
    value: dict[str, Any], *, schema_version: str = "1"
) -> TrainingCandidate:
    required = {
        "candidate_id", "mode", "source_record_id", "source_asset_id",
        "source_group_id", "input", "target", "teacher_request_id",
        "teacher_provider_id", "teacher_model_id", "teacher_prompt_id",
        "teacher_prompt_version", "lineage",
    }
    if set(value) != required or not isinstance(value["lineage"], dict):
        raise ValueError("candidate fields")
    if schema_version == "1":
        if value["mode"] not in {"source_only", "teacher_pair"}:
            raise ValueError("candidate mode")
    elif schema_version == "2":
        if value["mode"] != "source_pair":
            raise ValueError("candidate v2 mode")
    else:
        raise ValueError("candidate schema version")
    for field in ("candidate_id", "source_record_id", "source_asset_id", "source_group_id"):
        if not isinstance(value[field], str) or not value[field]:
            raise ValueError("candidate identity")
    if not isinstance(value["input"], str):
        raise TypeError("candidate input")
    lineage = value["lineage"]
    base_lineage = {
        "record_artifact_id", "record_artifact_hash", "teacher_result_artifact_id",
        "teacher_result_artifact_hash", "teacher_batch_identity", "teacher_attempt",
    }
    if schema_version == "1" and set(lineage) != base_lineage:
        raise ValueError("candidate lineage")
    if schema_version == "2" and set(lineage) != base_lineage | {
        "source_pair_evidence_id", "source_pair_target_origin",
        "source_pair_edit_decision_id",
    }:
        raise ValueError("candidate v2 lineage")
    teacher_fields = (
        value["teacher_request_id"], value["teacher_provider_id"],
        value["teacher_model_id"], value["teacher_prompt_id"],
        value["teacher_prompt_version"],
    )
    if value["mode"] in {"source_only", "source_pair"} and any(
        field is not None for field in teacher_fields
    ):
        raise ValueError("source-only teacher fields")
    if value["mode"] == "source_only" and value["target"] is not None:
        raise ValueError("source-only target")
    if value["mode"] == "teacher_pair" and not all(
        isinstance(field, str) and field for field in teacher_fields
    ):
        raise ValueError("teacher-pair fields")
    if schema_version == "2":
        evidence_id = lineage["source_pair_evidence_id"]
        target_origin = lineage["source_pair_target_origin"]
        edit_decision_id = lineage["source_pair_edit_decision_id"]
        if (
            not isinstance(evidence_id, str)
            or not evidence_id
            or not isinstance(value["target"], str)
            or target_origin not in {"source_authored", "human_edited"}
            or (target_origin == "source_authored" and edit_decision_id is not None)
            or (
                target_origin == "human_edited"
                and (not isinstance(edit_decision_id, str) or not edit_decision_id)
            )
        ):
            raise ValueError("candidate v2 source-pair lineage")
    identity = {
        "schema": f"dataforge.training-candidate.v{schema_version}",
        "mode": value["mode"],
        "source_record_id": value["source_record_id"],
        "source_asset_id": value["source_asset_id"],
        "source_group_id": value["source_group_id"],
        "input": value["input"],
        "target": value["target"],
        "teacher_request_id": value["teacher_request_id"],
    }
    if schema_version == "2":
        identity.update(
            source_pair_evidence_id=lineage["source_pair_evidence_id"],
            source_pair_target_origin=lineage["source_pair_target_origin"],
            source_pair_edit_decision_id=lineage["source_pair_edit_decision_id"],
        )
    if value["candidate_id"] != digest_id("training-candidate", identity):
        raise ValueError("candidate identity")
    return TrainingCandidate(
        candidate_id=str(value["candidate_id"]),
        mode=value["mode"],
        source_record_id=str(value["source_record_id"]),
        source_asset_id=str(value["source_asset_id"]),
        source_group_id=str(value["source_group_id"]),
        input=value["input"],
        target=value["target"],
        teacher_request_id=value["teacher_request_id"],
        teacher_provider_id=value["teacher_provider_id"],
        teacher_model_id=value["teacher_model_id"],
        teacher_prompt_id=value["teacher_prompt_id"],
        teacher_prompt_version=value["teacher_prompt_version"],
        lineage=dict(value["lineage"]),
    )


def finding_dict(value: QAFinding) -> dict[str, str]:
    return {
        "validator_id": value.validator_id,
        "severity": value.severity,
        "detail_code": value.detail_code,
    }


def qa_dict(value: QAResult) -> dict[str, Any]:
    return {
        "qa_result_id": value.qa_result_id,
        "candidate_id": value.candidate_id,
        "source_record_id": value.source_record_id,
        "source_group_id": value.source_group_id,
        "status": value.status,
        "findings": [finding_dict(item) for item in value.findings],
        "qa_policy_id": value.qa_policy_id,
    }


def qa_from_dict(value: dict[str, Any]) -> QAResult:
    required = {
        "qa_result_id", "candidate_id", "source_record_id", "source_group_id",
        "status", "findings", "qa_policy_id",
    }
    if set(value) != required or not isinstance(value["findings"], list):
        raise ValueError("qa result fields")
    findings = tuple(
        QAFinding(
            str(item["validator_id"]),
            item["severity"],
            str(item["detail_code"]),
        )
        for item in value["findings"]
    )
    return QAResult(
        qa_result_id=str(value["qa_result_id"]),
        candidate_id=str(value["candidate_id"]),
        source_record_id=str(value["source_record_id"]),
        source_group_id=str(value["source_group_id"]),
        status=value["status"],
        findings=findings,
        qa_policy_id=str(value["qa_policy_id"]),
    )


def accepted_dict(value: AcceptedTrainingRecord) -> dict[str, Any]:
    result = {
        "training_record_id": value.training_record_id,
        "candidate_id": value.candidate_id,
        "qa_result_id": value.qa_result_id,
        "source_record_id": value.source_record_id,
        "source_group_id": value.source_group_id,
        "mode": value.mode,
        "input": value.input,
        "output": value.output,
        "teacher_request_id": value.teacher_request_id,
    }
    if value.mode == "source_pair":
        if not value.source_pair_evidence_id:
            raise ValueError("source-pair training record evidence is missing")
        result["source_pair_evidence_id"] = value.source_pair_evidence_id
    return result


def accepted_from_dict(
    value: dict[str, Any], *, schema_version: str = "1"
) -> AcceptedTrainingRecord:
    required = {
        "training_record_id", "candidate_id", "qa_result_id", "source_record_id",
        "source_group_id", "mode", "input", "output", "teacher_request_id",
    }
    if schema_version == "1":
        if set(value) != required or value.get("mode") not in {"source_only", "teacher_pair"}:
            raise ValueError("training record fields")
    elif schema_version == "2":
        if (
            set(value) != required | {"source_pair_evidence_id"}
            or value.get("mode") != "source_pair"
            or not isinstance(value.get("source_pair_evidence_id"), str)
            or not value["source_pair_evidence_id"]
        ):
            raise ValueError("training record v2 fields")
    else:
        raise ValueError("training record fields")
    if schema_version == "2":
        identity = {
            "schema": "dataforge.training-record.v2",
            "candidate_id": value["candidate_id"],
            "qa_result_id": value["qa_result_id"],
            "source_record_id": value["source_record_id"],
            "source_group_id": value["source_group_id"],
            "mode": value["mode"],
            "input": value["input"],
            "output": value["output"],
            "teacher_request_id": value["teacher_request_id"],
            "source_pair_evidence_id": value["source_pair_evidence_id"],
        }
        if value["training_record_id"] != digest_id("training-record", identity):
            raise ValueError("training record v2 identity")
    return AcceptedTrainingRecord(
        training_record_id=str(value["training_record_id"]),
        candidate_id=str(value["candidate_id"]),
        qa_result_id=str(value["qa_result_id"]),
        source_record_id=str(value["source_record_id"]),
        source_group_id=str(value["source_group_id"]),
        mode=value["mode"],
        input=value["input"],
        output=value["output"],
        teacher_request_id=value["teacher_request_id"],
        source_pair_evidence_id=(
            value.get("source_pair_evidence_id") if schema_version == "2" else None
        ),
    )


def split_dict(value: SplitAssignment) -> dict[str, Any]:
    return {
        "split_assignment_id": value.split_assignment_id,
        "training_record_id": value.training_record_id,
        "source_record_id": value.source_record_id,
        "source_group_id": value.source_group_id,
        "split": value.split,
        "split_policy_id": value.split_policy_id,
    }


def split_from_dict(value: dict[str, Any]) -> SplitAssignment:
    required = {
        "split_assignment_id", "training_record_id", "source_record_id",
        "source_group_id", "split", "split_policy_id",
    }
    if set(value) != required:
        raise ValueError("split fields")
    if value["split"] not in {"train", "validation", "test"}:
        raise ValueError("split")
    return SplitAssignment(
        split_assignment_id=str(value["split_assignment_id"]),
        training_record_id=str(value["training_record_id"]),
        source_record_id=str(value["source_record_id"]),
        source_group_id=str(value["source_group_id"]),
        split=value["split"],
        split_policy_id=str(value["split_policy_id"]),
    )


def export_dict(value: AcceptedTrainingRecord) -> dict[str, Any]:
    return {
        "id": value.training_record_id,
        "input": value.input,
        "output": value.output,
        "source_group_id": value.source_group_id,
        "source_record_id": value.source_record_id,
    }


def canonical_wire(value: dict[str, Any]) -> bytes:
    return canonical_json(value).encode("utf-8") + b"\n"
