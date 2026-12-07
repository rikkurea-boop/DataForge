from __future__ import annotations

import json
from typing import Any

from dataforge_workbench.datasets.common import digest_id
from dataforge_workbench.datasets.models import QAFinding, QAResult, TrainingCandidate
from dataforge_workbench.datasets.wire import candidate_dict
from dataforge_workbench.domain.review import ReviewAction

from .models import REVIEW_CONTRACT_VERSION, DecisionEvidence, ReviewSelectionRow


def finding_wire(finding: QAFinding) -> dict[str, str]:
    return {
        "validator_id": finding.validator_id,
        "severity": finding.severity,
        "detail_code": finding.detail_code,
    }


def qa_identity(value: QAResult) -> str:
    return digest_id(
        "qa-result",
        {
            "schema": "dataforge.qa-result.v1",
            "candidate_id": value.candidate_id,
            "qa_policy_id": value.qa_policy_id,
            "status": value.status,
            "findings": [finding_wire(item) for item in value.findings],
        },
    )


def selection_policy_id(candidate_schema_version: str = "1") -> str:
    if candidate_schema_version not in {"1", "2"}:
        raise ValueError("unsupported candidate schema version")
    return digest_id(
        "review-selection-policy",
        {
            "schema": "dataforge.review-selection-policy.v1",
            "statuses": ["REJECT", "SUSPICIOUS"],
            "candidate_schema": f"dataforge.training-candidate.ndjson@{candidate_schema_version}",
            "qa_schema": "dataforge.qa-result.ndjson@1",
        },
    )


def selection_row_id(
    *,
    policy_id: str,
    candidate_id: str,
    qa_result_id: str,
    qa_status: str,
    findings: list[dict[str, str]],
) -> str:
    return digest_id(
        "review-selection",
        {
            "schema": "dataforge.review-selection.v1",
            "selection_policy_id": policy_id,
            "candidate_id": candidate_id,
            "qa_result_id": qa_result_id,
            "qa_status": qa_status,
            "findings": findings,
        },
    )


def selection_dict(value: ReviewSelectionRow) -> dict[str, Any]:
    return {
        "selection_id": value.selection_id,
        "selection_policy_id": value.selection_policy_id,
        "candidate_id": value.candidate_id,
        "qa_result_id": value.qa_result_id,
        "source_record_id": value.source_record_id,
        "source_group_id": value.source_group_id,
        "qa_status": value.qa_status,
        "findings": [dict(item) for item in value.findings],
        "candidate_ordinal": value.candidate_ordinal,
    }


def selection_from_dict(value: dict[str, Any]) -> ReviewSelectionRow:
    required = {
        "selection_id", "selection_policy_id", "candidate_id", "qa_result_id",
        "source_record_id", "source_group_id", "qa_status", "findings",
        "candidate_ordinal",
    }
    if set(value) != required or not isinstance(value["findings"], list):
        raise ValueError("selection fields")
    if value["qa_status"] not in {"REJECT", "SUSPICIOUS"}:
        raise ValueError("selection status")
    if not isinstance(value["candidate_ordinal"], int) or value["candidate_ordinal"] < 0:
        raise ValueError("selection ordinal")
    findings: list[dict[str, str]] = []
    for item in value["findings"]:
        if not isinstance(item, dict) or set(item) != {"validator_id", "severity", "detail_code"}:
            raise ValueError("selection finding")
        if item["severity"] not in {"REJECT", "SUSPICIOUS"}:
            raise ValueError("selection finding severity")
        if not all(isinstance(item[key], str) and item[key] for key in item):
            raise ValueError("selection finding value")
        findings.append(dict(item))
    expected = selection_row_id(
        policy_id=value["selection_policy_id"],
        candidate_id=value["candidate_id"],
        qa_result_id=value["qa_result_id"],
        qa_status=value["qa_status"],
        findings=findings,
    )
    if value["selection_id"] != expected:
        raise ValueError("selection identity")
    return ReviewSelectionRow(
        selection_id=value["selection_id"],
        selection_policy_id=value["selection_policy_id"],
        candidate_id=value["candidate_id"],
        qa_result_id=value["qa_result_id"],
        source_record_id=value["source_record_id"],
        source_group_id=value["source_group_id"],
        qa_status=value["qa_status"],
        findings=tuple(findings),
        candidate_ordinal=value["candidate_ordinal"],
    )


def decision_id(
    *,
    review_id: str,
    candidate_id: str,
    qa_result_id: str,
    expected_item_version: int,
    action: ReviewAction,
    edit_value: dict[str, Any] | None,
    reason_codes: tuple[str, ...] | list[str],
) -> str:
    return digest_id(
        "review-decision",
        {
            "schema": "dataforge.review-decision-evidence.v1",
            "review_contract_version": REVIEW_CONTRACT_VERSION,
            "review_id": review_id,
            "candidate_id": candidate_id,
            "qa_result_id": qa_result_id,
            "expected_item_version": expected_item_version,
            "action": action.value,
            "edit_value": edit_value,
            "reason_codes": sorted(set(reason_codes)),
        },
    )


def _edit_value(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"input", "target"}:
        raise ValueError("edit_value")
    if not isinstance(value["input"], str):
        raise TypeError("edit input")
    json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {"input": value["input"], "target": value["target"]}


def evidence_dict(value: DecisionEvidence) -> dict[str, Any]:
    return {
        "decision_id": value.decision_id,
        "review_id": value.review_id,
        "candidate_id": value.candidate_id,
        "qa_result_id": value.qa_result_id,
        "expected_item_version": value.expected_item_version,
        "action": value.action.value,
        "edit_value": value.edit_value,
        "reason_codes": list(value.reason_codes),
        "review_contract_version": value.review_contract_version,
    }


def evidence_from_dict(value: dict[str, Any]) -> DecisionEvidence:
    required = {
        "decision_id", "review_id", "candidate_id", "qa_result_id",
        "expected_item_version", "action", "edit_value", "reason_codes",
        "review_contract_version",
    }
    if set(value) != required:
        raise ValueError("decision evidence fields")
    try:
        action = ReviewAction(value["action"])
    except (TypeError, ValueError) as exc:
        raise ValueError("decision action") from exc
    if not isinstance(value["expected_item_version"], int) or value["expected_item_version"] < 1:
        raise ValueError("decision version")
    if value["review_contract_version"] != REVIEW_CONTRACT_VERSION:
        raise ValueError("decision contract")
    if not isinstance(value["reason_codes"], list) or len(value["reason_codes"]) > 32:
        raise ValueError("decision reason codes")
    if not all(isinstance(item, str) and item and " " not in item for item in value["reason_codes"]):
        raise ValueError("decision reason code")
    reasons = tuple(sorted(set(value["reason_codes"])))
    if len(reasons) != len(value["reason_codes"]):
        raise ValueError("duplicate reason code")
    edit_value = _edit_value(value["edit_value"])
    if action is ReviewAction.EDIT and edit_value is None:
        raise ValueError("edit requires edit_value")
    if action is not ReviewAction.EDIT and edit_value is not None:
        raise ValueError("non-edit edit_value")
    expected = decision_id(
        review_id=value["review_id"], candidate_id=value["candidate_id"],
        qa_result_id=value["qa_result_id"], expected_item_version=value["expected_item_version"],
        action=action, edit_value=edit_value, reason_codes=reasons,
    )
    if value["decision_id"] != expected:
        raise ValueError("decision identity")
    return DecisionEvidence(
        decision_id=value["decision_id"], review_id=value["review_id"],
        candidate_id=value["candidate_id"], qa_result_id=value["qa_result_id"],
        expected_item_version=value["expected_item_version"], action=action,
        edit_value=edit_value, reason_codes=reasons,
    )


def candidate_semantic(value: TrainingCandidate) -> dict[str, Any]:
    return candidate_dict(value)
