from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from .cmd_workflow import _render


def _load_json_object(path: Path) -> dict[str, Any]:
    from dataforge_workbench.security.paths import reject_link_ancestors

    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected regular JSON file")
    reject_link_ancestors(path)
    def _reject_non_finite(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {token}")
    parsed = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)
    if not isinstance(parsed, dict):
        raise TypeError("Expected a JSON object")
    return parsed


def _studio_command(args: argparse.Namespace, json_output: bool) -> int:
    from dataforge_workbench.diagnostics.catalog import make_finding
    from dataforge_workbench.diagnostics.report import DiagnosticReport
    from dataforge_workbench.studio import StudioError, StudioService

    operation = args.studio_command
    try:
        if operation == "fork-serve-check":
            from ..studio.fork_history_ops import check_fork_promotion

            data = check_fork_promotion(
                args.workspace, args.project_id, args.checkpoint_id, active_sha256=args.active_sha256,
                fencing_token=args.fencing_token, confirmed=args.confirmed,
            )
            return _render(DiagnosticReport.build("studio fork-serve-check", data=data), json_output)
        if operation in {"fork-history", "fork-branch"}:
            from ..studio.fork_history_ops import (
                list_all_milestones,
                revert_and_fork_branch,
            )

            if operation == "fork-history":
                data = list_all_milestones(args.workspace, args.project_id)
            else:
                data = revert_and_fork_branch(
                    args.workspace, args.project_id, args.checkpoint_id, args.new_branch_name,
                    expected_fencing_token=args.fencing_token,
                    create_draft=True, draft_name=args.new_branch_name,
                )
            return _render(DiagnosticReport.build(f"studio {operation}", data=data), json_output)
        if operation in {"fork-capture", "fork-train"}:
            from ..studio.fork_training import capture_run, resume_training

            svc = StudioService(args.workspace)
            if operation == "fork-capture":
                data = capture_run(svc, args.project_id, args.run_id, args.fencing_token)
            else:
                data = resume_training(
                    svc, args.project_id, args.checkpoint_id, args.fencing_token, confirmed=args.confirm_training,
                )
            return _render(DiagnosticReport.build(f"studio {operation}", data=data), json_output)
        if operation == "project-memory":
            from ..memory.project import project_memory

            data = project_memory(args.workspace, args.project_id, query=args.query, limit=args.limit)
            return _render(DiagnosticReport.build("studio project-memory", data=data), json_output)
        if operation == "research-memory":
            from ..memory.research_memory import list_experiments

            records = list_experiments(args.workspace, args.project_id)
            data = {
                "project_id": args.project_id,
                "count": len(records),
                "experiments": [record.to_summary_dict() for record in records],
            }
            return _render(DiagnosticReport.build("studio research-memory", data=data), json_output)
        if operation == "idle-status":
            from ..studio.idle_research import IdleResearchScheduler

            scheduler = IdleResearchScheduler.load(args.workspace, project_id=args.project_id)
            return _render(DiagnosticReport.build("studio idle-status", data=scheduler.to_dict()), json_output)
        if operation == "share-inspect":
            from ..memory.research_sharing import inspect_received_bundle

            bundle = _load_json_object(args.bundle)
            local_conditions = _load_json_object(args.local_conditions)
            inspection = inspect_received_bundle(bundle, local_conditions=local_conditions)
            return _render(DiagnosticReport.build("studio share-inspect", data=inspection.to_dict()), json_output)
        if operation == "transfer-status":
            from ..memory.cross_project_transfer import (
                list_approved_transfers,
                list_transfer_grants,
                list_transfer_proposals,
            )
            from ..security.project_gate import verify_project_target

            identity = verify_project_target(
                args.workspace,
                expected_project_id=args.project_id,
                require_expected=True,
                require_persisted_identity=True,
            )
            pid = identity.project_id or args.project_id
            grants_by_id = {
                grant.grant_id: grant
                for grant in (
                    *list_transfer_grants(args.workspace, source_project_id=pid),
                    *list_transfer_grants(args.workspace, target_project_id=pid),
                )
            }
            proposals_by_id = {
                prop.proposal_id: prop
                for prop in (
                    *list_transfer_proposals(args.workspace, source_project_id=pid),
                    *list_transfer_proposals(args.workspace, target_project_id=pid),
                )
            }
            grants = [grants_by_id[key] for key in sorted(grants_by_id)]
            proposals = [proposals_by_id[key] for key in sorted(proposals_by_id)]
            approved = list_approved_transfers(args.workspace, pid)
            data = {
                "project_id": pid,
                "grants": [grant.to_dict() for grant in grants],
                "active_grants_count": sum(1 for grant in grants if grant.is_active()),
                "proposals": [prop.to_dict() for prop in proposals],
                "approved_transfers_count": len(approved),
                "scanned_other_projects": False,
            }
            return _render(DiagnosticReport.build("studio transfer-status", data=data), json_output)
        if operation == "coordinator-snapshot":
            from ..security.paths import reject_link_ancestors
            from ..studio.distributed_coordinator import DistributedCoordinator

            if args.ledger.is_symlink() or not args.ledger.is_file():
                raise ValueError("Expected regular coordinator ledger file")
            reject_link_ancestors(args.ledger)
            coord = DistributedCoordinator.load_ledger(args.ledger)
            now = args.now if args.now is not None else time.time()
            snapshot = coord.cluster_snapshot(now)
            return _render(DiagnosticReport.build("studio coordinator-snapshot", data=snapshot.to_dict()), json_output)
        svc = StudioService(args.workspace)
        if operation == "overview":
            data = svc.overview()
        elif operation == "colab-status":
            data = svc.colab_status()
        elif operation == "colab-login":
            data = svc.colab_login(
                client_id=args.client_id,
                client_secret=args.client_secret,
                client_id_file=args.client_id_file,
                open_browser=not args.no_browser,
                timeout_s=args.timeout,
                on_authorize_url=lambda url: print(f"Google OAuth URL:\n{url}", file=sys.stderr),
            )
        elif operation == "pairs-list":
            data = svc.pairs_list(trait=args.trait)
        elif operation == "pairs-add":
            data = svc.pairs_add(
                trait=args.trait,
                prompt=args.prompt,
                positive_response=args.positive,
                negative_response=args.negative,
            )
        elif operation == "finetune":
            data = svc.finetune_launch(
                base_model=args.base_model,
                manifest_artifact_id=args.manifest,
                epochs=args.epochs,
                lora_r=args.lora_r,
                learning_rate=args.learning_rate,
                runtime_spec=args.runtime_spec,
                execution_mode=args.execution_mode,
                vaccine_vector_id=args.vaccine_vector_id,
            )
        elif operation == "steer-extract":
            data = svc.steering_extract(
                base_model=args.base_model,
                trait=args.trait,
                layer_fraction=args.layer_fraction,
                runtime_spec=args.runtime_spec,
                execution_mode=args.execution_mode,
            )
        else:
            data = svc.steering_compare(
                vector_id=args.vector_id,
                prompt=args.prompt,
                alpha=args.alpha,
                bake_mode=args.bake_mode,
                execution_mode=args.execution_mode,
            )
        from .live_client import notify_live_best_effort

        eval_ops = {"steer-compare"}
        notify_live_best_effort(
            f"studio.{operation}",
            route="eval" if operation in eval_ops else "studio",
            scopes=["eval", "studio"] if operation in eval_ops else ["studio"],
            summary=f"CLI studio {operation}",
            enabled=not bool(getattr(args, "no_live", False)),
        )
        return _render(DiagnosticReport.build(f"studio {operation}", data=data), json_output)
    except StudioError as exc:
        report = DiagnosticReport.build(
            f"studio {operation}",
            findings=(make_finding(exc.code, stage="studio", evidence={"detail": exc.message}),),
        )
        return _render(report, json_output)
    except Exception as exc:  # noqa: BLE001 - redact raw paths and secrets
        report = DiagnosticReport.build(
            f"studio {operation}",
            findings=(make_finding("DF099", stage="studio", evidence={"exception_type": type(exc).__name__}),),
        )
        return _render(report, json_output)
