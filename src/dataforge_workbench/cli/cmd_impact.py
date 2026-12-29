"""Standalone CLI commands for Forge Impact."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Any

from dataforge_workbench.impact import (
    ImpactError,
    ImpactGatePolicy,
    ImpactService,
    redact_provenance,
)
from dataforge_workbench.impact.report_export import _report_value
from dataforge_workbench.security.paths import reject_link_ancestors
from dataforge_workbench.state.repository import DatabaseError


def _load_json_file(path: Path) -> Any:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular JSON file: {path.name}")
    reject_link_ancestors(path)
    def _reject_non_finite(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {token}")
    return json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=_reject_non_finite)


def _run_offline_operation(args: argparse.Namespace) -> dict[str, Any]:
    from dataforge_workbench.impact.retrieval_gate import (
        ExpertRoutingProfile,
        RetrievalQueryCase,
        RetrievalRunResult,
        compare_moe_routing,
        compute_expert_balance_metrics,
        evaluate_retrieval_gate,
    )

    if args.impact_command == "retrieval-gate":
        raw_cases = _load_json_file(args.cases)
        if isinstance(raw_cases, dict):
            raw_cases = raw_cases.get("cases")
        if not isinstance(raw_cases, list) or not all(isinstance(item, dict) for item in raw_cases):
            raise ValueError("Cases JSON must be an array of query case objects or {'cases': [...]}")
        raw_baseline = _load_json_file(args.baseline)
        raw_candidate = _load_json_file(args.candidate)
        if not isinstance(raw_baseline, dict) or not isinstance(raw_candidate, dict):
            raise ValueError("Baseline and candidate JSON files must be objects")
        cases = [RetrievalQueryCase.from_dict(item) for item in raw_cases]
        baseline = RetrievalRunResult.from_dict(raw_baseline)
        candidate = RetrievalRunResult.from_dict(raw_candidate)
        return evaluate_retrieval_gate(
            cases,
            baseline,
            candidate,
            primary_metric=args.primary_metric,
            eval_split=args.eval_split,
            min_query_count=args.min_query_count,
        ).to_dict()
    raw_profile = _load_json_file(args.profile)
    if not isinstance(raw_profile, dict):
        raise TypeError("Profile JSON must be an object")
    profile = ExpertRoutingProfile.from_dict(raw_profile)
    payload: dict[str, Any] = {"metrics": compute_expert_balance_metrics(profile).to_dict()}
    if args.baseline is not None:
        raw_baseline = _load_json_file(args.baseline)
        if not isinstance(raw_baseline, dict):
            raise TypeError("Baseline profile JSON must be an object")
        baseline_profile = ExpertRoutingProfile.from_dict(raw_baseline)
        payload["comparison"] = compare_moe_routing(baseline_profile, profile).to_dict()
    return payload


def _train_digests(path: Path | None) -> list[str] | None:
    if path is None:
        return None
    text = path.read_text(encoding="utf-8-sig").strip()
    if text.startswith("[") or path.suffix.lower() == ".json":
        digests = json.loads(text)
        if not isinstance(digests, list) or not all(isinstance(item, str) and item for item in digests):
            raise ValueError("Training digests JSON must be an array of non-empty strings")
        return digests
    return [line.strip() for line in text.splitlines() if line.strip()]


def _run_operation(svc: ImpactService, args: argparse.Namespace) -> dict[str, Any]:
    match args.impact_command:
        case "list":
            return svc.list_artifacts()
        case "import":
            return svc.import_artifact(
                args.path, artifact_kind=args.kind, model_family=args.family, trainer_source=args.trainer,
                base_artifact_id=args.base_id, allow_unpinned_base=not args.strict_pin,
            )
        case "xray":
            return svc.xray_artifact(args.target, baseline_id_or_path=args.baseline)
        case "eval-ingest":
            return svc.ingest_eval(
                args.artifact_id, args.report_path, source_platform=args.platform, split=args.split,
                metric_name=args.metric, pass_threshold=args.threshold, train_sample_digests=_train_digests(args.train_digests),
            )
        case "eval-run":
            return svc.run_lm_eval(
                args.artifact_id, model=args.model, model_args=args.model_args, tasks=args.tasks, output_path=args.output,
                limit=args.limit, batch_size=args.batch_size, split=args.split, metric_key=args.metric,
                pass_threshold=args.threshold, runner=partial(subprocess.run, check=False, stdout=sys.stderr),
            )
        case "calibrate-aa":
            return svc.calibrate_aa(args.eval_id, min_samples=args.min_samples)
        case "compare":
            return svc.compare_evals(
                args.baseline_eval_id, args.candidate_eval_id, release_artifact_id=args.release_artifact_id,
                aa_noise_band=args.aa_noise_band, min_coverage_ratio=args.min_coverage_ratio,
                min_samples=args.min_samples,
            )
        case "gate" | "report":
            policy = ImpactGatePolicy(
                aa_noise_band=args.aa_noise_band, min_coverage_ratio=args.min_coverage_ratio,
                require_stat_sig_improvement=args.require_stat_sig_improvement,
                max_regression_rate=args.max_regression_rate, max_pass_to_fail=args.max_pass_to_fail,
                min_pass_rate=args.min_pass_rate, min_samples=args.min_samples,
                allow_contamination_unknown=args.allow_contamination_unknown, allow_report_only=args.allow_report_only,
            )
            if args.impact_command == "gate":
                return svc.run_gate(
                    args.comparison_id, release_artifact_id=args.release_artifact_id, policy=policy,
                    xray_baseline=args.xray_baseline, xray_candidate=args.xray_candidate,
                )
            return svc.export_report(
                args.comparison_id, output_dir=args.output_dir, stem=args.stem,
                release_artifact_id=args.release_artifact_id, policy=policy,
            )
        case "sweep":
            return svc.sweep_lora(args.artifact_id, scales=map(float, args.scales.split(",")), enabled=not args.disabled)
    raise ValueError("Unknown impact command")


def _impact_command(args: argparse.Namespace, json_output: bool) -> int:
    try:
        if args.impact_command in {"retrieval-gate", "moe-balance"}:
            result = _run_offline_operation(args)
        else:
            with ImpactService(args.workspace) as svc:
                result = _run_operation(svc, args)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, DatabaseError) as exc:
        message = redact_provenance(str(exc))
        code = exc.code if isinstance(exc, ImpactError) else "DF701"
        if json_output:
            print(json.dumps({"ok": False, "error": message, "code": code}))
        else:
            print(f"{code} {message}", file=sys.stderr)
        return 1
    if args.impact_command == "gate":
        if json_output:
            print(json.dumps(result, allow_nan=False))
        else:
            print(result["verdict"], *result["reasons"], sep="\n")
        return result["exit_code"]
    print(json.dumps(_report_value(result), indent=None if json_output else 2, allow_nan=False))
    return 0
