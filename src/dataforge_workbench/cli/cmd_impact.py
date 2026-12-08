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
from dataforge_workbench.state.repository import DatabaseError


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
        case "compare":
            return svc.compare_evals(
                args.baseline_eval_id, args.candidate_eval_id, release_artifact_id=args.release_artifact_id,
                min_samples=args.min_samples,
            )
        case "gate" | "report":
            policy = ImpactGatePolicy(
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
        with ImpactService(args.workspace) as svc:
            result = _run_operation(svc, args)
    except (OSError, RuntimeError, ValueError, TypeError, DatabaseError) as exc:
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
