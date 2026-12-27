"""Explicit offline Behavior Lab commands."""

import argparse
import json
import sqlite3
from pathlib import Path

from dataforge_workbench.behavior import (
    BehaviorStore,
    build_dataset,
    import_transcript,
    replay_cases,
)
from dataforge_workbench.behavior.models import SOURCES, SPLITS, STATUSES
from dataforge_workbench.studio.models import StudioError


def add_behavior_subparsers(commands: argparse._SubParsersAction) -> None:
    group = commands.add_parser("behavior", help="review, replay and export model failures")
    actions = group.add_subparsers(dest="behavior_command", required=True)

    def add(name):
        parser = actions.add_parser(name)
        parser.add_argument("--workspace", type=Path, required=True)
        parser.add_argument("--json", action="store_true")
        return parser

    capture = add("capture")
    capture.add_argument("--prompt", required=True)
    capture.add_argument("--task", default="")
    capture.add_argument("--expected-output", default=None)
    capture.add_argument("--bad-output", required=True)
    capture.add_argument("--source", choices=SOURCES, default="manual")
    capture.add_argument("--rubric", type=Path)
    capture.add_argument("--model-id", default="")
    capture.add_argument("--model-sha256", default="")
    capture.add_argument("--runtime-attestation", type=Path)
    ingest = add("import")
    ingest.add_argument("transcript_path", type=Path)
    for parser in (capture, ingest):
        parser.add_argument("--split", choices=SPLITS, default="train")
    listing = add("list")
    listing.add_argument("--status", choices=STATUSES)
    listing.add_argument("--split", choices=SPLITS)
    edit = add("edit")
    edit.add_argument("case_id")
    edit.add_argument("--corrected-output", default=None)
    edit.add_argument("--status", choices=STATUSES, default="pending")
    add("delete").add_argument("case_id")
    approve = add("approve")
    approve.add_argument("case_id")
    approve.add_argument("--corrected-output")
    replay = add("replay")
    replay.add_argument("candidate_outputs_json", type=Path, help="JSON object mapping each case ID to text")
    replay.add_argument("--baseline-config", type=Path)
    replay.add_argument("--candidate-config", type=Path)
    replay.add_argument("--split", choices=("dev", "train", "holdout", "all"), default="dev")
    replay.add_argument("--include-holdout", action="store_true")
    replay.add_argument("--rubric", type=Path, help="Eval Lab rubric or single rule JSON")
    build = add("build-dataset")
    build.add_argument("--out-dir", type=Path, required=True)
    build.add_argument("--format", choices=("sft", "preference"), default="sft")
    handoff = add("handoff")
    handoff.add_argument("--out-dir", type=Path)
    handoff.add_argument("--format", choices=("sft", "preference"), default="sft")
    handoff.add_argument("--objective", choices=("sft", "dpo", "orpo"))
    handoff.add_argument("--display-name")
    handoff.add_argument("--trait")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path else None


def _run(store, args):
    match args.behavior_command:
        case "capture":
            return store.capture(
                args.prompt,
                args.bad_output,
                task=args.task,
                corrected_output=(args.expected_output.strip() or None) if args.expected_output else None,
                source=args.source,
                split=args.split,
                expected_rule=_read(args.rubric),
                model_id=args.model_id,
                model_sha256=args.model_sha256,
                runtime_attestation=_read(args.runtime_attestation),
            ).to_dict()
        case "import":
            cases = import_transcript(store, args.transcript_path, split=args.split)
            return {
                "count": len(cases),
                "case_ids": [c.case_id for c in cases],
                "redaction_count": sum(c.redaction_count for c in cases),
            }
        case "list":
            cases = store.list_cases(status=args.status, split=args.split)
            return {"cases": [c.to_dict() for c in cases], "count": len(cases)}
        case "edit":
            return store.review(args.case_id, args.status, args.corrected_output).to_dict()
        case "delete":
            store.delete(args.case_id)
            return {"deleted": args.case_id}
        case "approve":
            return store.approve(args.case_id, args.corrected_output).to_dict()
        case "replay":
            return replay_cases(
                store, _read(args.candidate_outputs_json), rubric=_read(args.rubric),
                baseline_config=_read(args.baseline_config),
                candidate_config=_read(args.candidate_config),
                split=args.split, include_holdout=args.include_holdout,
            )
        case "build-dataset":
            return build_dataset(store, args.out_dir, format=args.format)
        case "handoff":
            from dataforge_workbench.studio.training_handoff import handoff_behavior_dataset_to_studio

            return handoff_behavior_dataset_to_studio(
                args.workspace,
                out_dir=args.out_dir,
                format=args.format,
                objective=args.objective,
                display_name=args.display_name,
                trait=args.trait,
            )


def _behavior_command(args, json_output: bool) -> int:
    try:
        with BehaviorStore(args.workspace) as store:
            result = {"ok": True, **_run(store, args)}
    except (OSError, sqlite3.Error):
        result = {"ok": False, "error": "Cannot access Behavior Lab workspace or file"}
    except (TypeError, ValueError, StudioError) as exc:
        result = {"ok": False, "error": str(exc)}
    print(json.dumps(result, ensure_ascii=False, indent=None if json_output else 2, allow_nan=False))
    return 0 if result["ok"] else 1
