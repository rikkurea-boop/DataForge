"""Normalize externally supplied per-sample evaluation reports."""

from __future__ import annotations

from pathlib import Path

from dataforge_workbench.impact.eval_contract import (
    MAX_SAMPLES,
    _digest,
    _finite_score,
    _normalize_split,
    _summarize,
    check_split_contamination,
    redact_provenance,
    validate_eval_run_payload,
)
from dataforge_workbench.impact.lm_eval_adapter import (
    _DEFAULT_MAX_BYTES,
    _decode_json,
    _jsonl_rows,
    _parse_lm_eval_output,
    _read_report,
    _result_paths,
)

from .paired_stats import _run_metrics, _trial_score


def _report_sample(row, metric_name: str | None, threshold: float) -> dict:
    sample_id = row.get("sample_id", row.get("id")) if isinstance(row, dict) else None
    if type(sample_id) not in (str, int) or not str(sample_id).strip():
        raise ValueError("Report sample is missing sample_id or id")
    passed = row.get("passed")
    if "passed" in row and type(passed) is not bool:
        raise ValueError("sample passed must be a boolean")
    trial_score = _trial_score(row, metric_name)
    if trial_score is not None:
        score = trial_score
        passed = score >= threshold
        row = {**row, "trial_pass_threshold": threshold, "trial_metric_name": metric_name}
    elif "score" in row:
        score = _finite_score(row["score"])
    elif metric_name is not None and metric_name in row:
        score = _finite_score(row[metric_name], "sample metric")
    elif passed is not None:
        score = float(passed)
    else:
        raise ValueError("Report sample must have passed or a numeric score")
    sample = {**row, "sample_id": str(sample_id), "score": score, "passed": score >= threshold if passed is None else passed}
    if "provenance" in sample:
        sample["provenance"] = redact_provenance(sample["provenance"])
    return sample


def _is_operational_completion_row(row) -> bool:
    if not isinstance(row, dict):
        return False
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    return (
        row.get("metric_kind") == "operational_completion"
        or meta.get("metric_kind") == "operational_completion"
        or row.get("is_quality_score") is False
        or meta.get("is_quality_score") is False
    )


def _generic_report(path: Path, root, *, split: str, metric_name: str | None, threshold: float) -> dict:
    is_jsonl = path.suffix.lower() == ".jsonl"
    metadata = root if isinstance(root, dict) and "samples" in root else {}
    is_eval_lab = {"eval_id", "suite_name", "rubric_id"} <= metadata.keys()
    report_format = "dataforge_eval_lab" if is_eval_lab else "generic_jsonl" if is_jsonl else "generic_json"
    if is_jsonl or isinstance(root, list):
        rows = root
    elif "samples" in metadata:
        rows = metadata["samples"]
        if not isinstance(rows, list):
            raise ValueError("Report samples must be a list")
    else:
        rows = [root]

    operational_seen = False
    non_operational_seen = False
    samples = []
    for row in rows:
        if len(samples) == MAX_SAMPLES:
            raise ValueError(f"Report exceeds {MAX_SAMPLES} samples")
        if _is_operational_completion_row(row):
            operational_seen = True
            if metric_name is not None and metric_name != "operational_completion":
                raise ValueError(
                    "Operational completion rows cannot be ingested as quality or accuracy metrics"
                )
        else:
            non_operational_seen = True
        if operational_seen and non_operational_seen:
            raise ValueError(
                "Cannot mix operational completion rows with quality evaluation rows"
            )
        samples.append(_report_sample(row, metric_name, threshold))
    operational_only = operational_seen and not non_operational_seen
    summary = {**_summarize(samples), **_run_metrics(metadata, samples, ingest=True)}
    if operational_only:
        summary.update(
            {
                "metric_kind": "operational_completion",
                "is_quality_score": False,
                "quality_evaluated": False,
            }
        )
    params = {"metric_name": metric_name, "pass_threshold": threshold}
    suite = {
        "suite_name": metadata.get("suite_name"),
        "rubric_id": metadata.get("rubric_id"),
        "rubric_digest": metadata.get("rubric_digest"),
        **params,
    }
    return {
        "eval_id": metadata.get("eval_id") or f"report-{_digest([suite, samples])[:24]}",
        "suite_name": metadata.get("suite_name") or "External evaluation",
        "suite": suite,
        "eval_params": params,
        "split": split,
        "samples": samples,
        "summary": summary,
        **({"tool_call_breakdown": metadata["tool_call_breakdown"]} if "tool_call_breakdown" in metadata else {}),
        "provenance": {
            "report_format": report_format,
            "report_path": str(path),
            "reported_provenance": metadata.get("provenance"),
            "reported_artifact_path": metadata.get("artifact_path"),
            "reported_adapter_path": metadata.get("adapter_path"),
            **(
                {
                    "metric_kind": "operational_completion",
                    "is_quality_score": False,
                }
                if operational_only
                else {}
            ),
        },
    }


def ingest_external_report(
    path, *, source_platform="external", split="unknown", metric_name=None, pass_threshold=0.5,
    train_sample_digests=None, max_bytes=_DEFAULT_MAX_BYTES,
) -> dict:
    """Ingest report data and derive the leakage status from caller-supplied evidence."""
    path = Path(path)
    split = _normalize_split(split)
    threshold = _finite_score(pass_threshold, "pass_threshold")
    is_jsonl = path.suffix.lower() == ".jsonl"
    root = None
    is_harness = path.is_dir() or (
        is_jsonl and path.name.startswith(("samples_", "samples.")) and bool(_result_paths(path))
    )
    if not is_harness:
        content = _read_report(path, max_bytes)
        root = _jsonl_rows(content) if is_jsonl else _decode_json(content)
        is_harness = isinstance(root, dict) and "results" in root and "samples" not in root

    if is_harness:
        run = _parse_lm_eval_output(
            path, metric_key=metric_name, pass_threshold=threshold, split=split, max_bytes=max_bytes,
        )
    else:
        run = _generic_report(path, root, split=split, metric_name=metric_name, threshold=threshold)

    status, reasons = check_split_contamination(run["samples"], train_sample_digests=train_sample_digests)
    if status == "CLEAN" and split != "held_out":
        status, reasons = "CONTAMINATION_UNKNOWN", ["Only a held_out split can be verified clean"]
    return validate_eval_run_payload({
        **run,
        "source_kind": "external_report_only",
        "source_platform": redact_provenance(source_platform),
        "verification_tier": "REPORT_ONLY_UNVERIFIED",
        "contamination_status": status,
        "contamination_reasons": reasons,
        "provenance": {
            **run["provenance"],
            "verified_clean_provenance": status == "CLEAN",
        },
    })
