from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dataforge_workbench.diagnostics.report import DiagnosticReport

from .render import render_human


def _path_argument(value: str | None, environment_name: str) -> Path | None:
    resolved = value or os.environ.get(environment_name)
    return Path(resolved) if resolved else None


def _diagnostic_paths(args: argparse.Namespace) -> tuple[Path | None, Path | None]:
    if getattr(args, "workspace", None) is not None:
        from .single_node import workspace_paths

        _root, state_path, artifact_path = workspace_paths(
            args.workspace,
            state_db=getattr(args, "state_db", None),
            artifact_root=getattr(args, "artifact_root", None),
        )
        return state_path, artifact_path
    return (
        _path_argument(getattr(args, "state_db", None), "DATAFORGE_STATE_DB"),
        _path_argument(getattr(args, "artifact_root", None), "DATAFORGE_ARTIFACT_ROOT"),
    )


def _workflow_command(args: argparse.Namespace, json_output: bool) -> int:
    from dataforge_workbench.diagnostics.catalog import make_finding

    from .single_node import (
        export_workspace,
        init_workspace,
        resume_workspace,
        retry_workspace,
        run_workspace,
    )

    command = args.command
    try:
        paths = {
            "workspace": args.workspace,
            "state_db": args.state_db,
            "artifact_root": args.artifact_root,
        }
        if command == "init":
            data = init_workspace(**paths, display_name=getattr(args, "name", None))
        elif command == "run":
            data = run_workspace(
                **paths,
                source=args.source,
                profile=args.profile,
                teacher=args.teacher,
                args=args,
            )
        elif command == "resume":
            data = resume_workspace(**paths, run_id=args.run_id, args=args)
        elif command == "retry":
            data = retry_workspace(**paths, run_id=args.run_id, args=args)
        else:
            data = export_workspace(**paths, run_id=args.run_id, output=args.output)
        report = DiagnosticReport.build(command, data=data)
    except Exception as exc:  # noqa: BLE001 - workflow errors are reported without payload/path text
        code = getattr(exc, "diagnostic_code", None) or getattr(exc, "code", None) or "DF099"
        try:
            finding = make_finding(str(code))
        except ValueError:
            finding = make_finding("DF099", evidence={"exception_type": type(exc).__name__})
        run_id = getattr(exc, "run_id", None)
        data = {"run_id": run_id, "state": getattr(exc, "run_state", "FAILED")} if isinstance(run_id, str) else None
        report = DiagnosticReport.build(command, data=data, findings=(finding,))
        return _render(report, json_output)

    try:
        from .live_client import notify_live_best_effort

        route_map = {
            "init": ("home", ["workspace", "jobs", "datasets", "review", "studio", "eval"]),
            "run": ("jobs", ["jobs", "sources", "datasets", "review"]),
            "resume": ("jobs", ["jobs", "datasets", "review"]),
            "retry": ("jobs", ["jobs", "datasets", "review"]),
            "export": ("export", ["export", "datasets"]),
        }
        route, scopes = route_map.get(command, ("home", ["workspace"]))
        notify_live_best_effort(
            f"cli.{command}",
            route=route,
            scopes=scopes,
            summary=f"CLI {command}",
            enabled=not bool(getattr(args, "no_live", False)),
        )
    except Exception:  # noqa: BLE001, S110 - notification must not replace a successful workflow result
        pass
    return _render(report, json_output)


def _m11_profile_command(args: argparse.Namespace, json_output: bool) -> int:
    from dataforge_workbench.diagnostics.catalog import make_finding

    from .single_node import (
        resume_m11_profile_workspace,
        retry_m11_profile_workspace,
        run_m11_profile_workspace,
    )

    try:
        if args.dataset_command == "run":
            data = run_m11_profile_workspace(
                workspace=args.workspace,
                profile=args.profile,
                record_artifact_id=args.record_artifact,
                pair_manifest_artifact_id=args.pair_manifest,
                state_db=args.state_db,
                artifact_root=args.artifact_root,
            )
        elif args.dataset_command == "resume":
            data = resume_m11_profile_workspace(
                workspace=args.workspace,
                run_id=args.run_id,
                state_db=args.state_db,
                artifact_root=args.artifact_root,
            )
        else:
            data = retry_m11_profile_workspace(
                workspace=args.workspace,
                run_id=args.run_id,
                state_db=args.state_db,
                artifact_root=args.artifact_root,
            )
        report = DiagnosticReport.build(f"dataset {args.dataset_command}", data=data)
    except Exception as exc:  # noqa: BLE001 - emit only catalog-safe findings
        code = getattr(exc, "diagnostic_code", None) or getattr(exc, "code", None) or "DF099"
        try:
            finding = make_finding(str(code))
        except ValueError:
            finding = make_finding("DF099", evidence={"exception_type": type(exc).__name__})
        run_id = getattr(exc, "run_id", None)
        data = {"run_id": run_id, "state": getattr(exc, "run_state", "FAILED")} if isinstance(run_id, str) else None
        report = DiagnosticReport.build(
            f"dataset {args.dataset_command}", data=data, findings=(finding,)
        )
    return _render(report, json_output)


def _render(report: DiagnosticReport, json_output: bool) -> int:
    print(report.as_json() if json_output else render_human(report))
    return report.exit_code


def _multiworker_command(args: argparse.Namespace, json_output: bool) -> int:
    from dataforge_workbench.diagnostics.catalog import make_finding
    from dataforge_workbench.multiworker.service import (
        MultiworkerService,
        _safe_failure_code,
    )

    operation = args.multiworker_command
    try:
        with MultiworkerService(
            args.workspace,
            state_db=args.state_db,
            artifact_root=args.artifact_root,
        ) as service:
            if operation == "submit-source":
                runtime_options = {
                    name: getattr(args, name)
                    for name in (
                        "document_policy",
                        "docling_artifacts",
                        "ffmpeg",
                        "ffprobe",
                        "asr_model",
                        "asr_device",
                        "compute_type",
                        "asr_language",
                        "teacher_model_root",
                        "teacher_model_id",
                        "teacher_memory_mb",
                        "source_language",
                        "target_language",
                    )
                }
                data = service.submit_source_profiles(
                    args.materialization,
                    profile=args.profile,
                    teacher=args.teacher,
                    runtime_options=runtime_options,
                )
            elif operation == "submit-replacement":
                data = service.submit_review_replacements(args.review_id)
            elif operation == "run":
                data = service.run_available(args.job, max_tasks=args.max_tasks)
            elif operation == "recover":
                data = service.recover_interrupted(args.job)
            elif operation == "cancel":
                data = service.cancel(args.job)
            elif operation == "status":
                data = service.status(args.job)
            else:
                raise AssertionError("unsupported M8 command")
        findings = ()
        if operation == "run":
            code_by_state = {
                "FAILED": "DF025",
                "RETRYABLE": "DF024",
                "STALE": "DF022",
            }
            codes = sorted(
                {
                    code_by_state[item["state"]]
                    for item in data["completed_this_process"]
                    if item["state"] in code_by_state
                }
            )
            findings = tuple(make_finding(code) for code in codes)
        report = DiagnosticReport.build(f"multiworker {operation}", data=data, findings=findings)
    except Exception as exc:  # noqa: BLE001 - expose only a catalog-safe finding
        code = _safe_failure_code(exc)
        try:
            finding = make_finding(code)
        except ValueError:
            finding = make_finding("DF027")
        report = DiagnosticReport.build(f"multiworker {operation}", findings=(finding,))
    return _render(report, json_output)


def _tool_command(args: argparse.Namespace) -> int:
    from dataforge_workbench.datasets.common import canonical_bytes
    from dataforge_workbench.tools import ToolsService

    try:
        request = json.loads(args.request_json)
        service = ToolsService(
            args.workspace,
            state_db=getattr(args, "state_db", None),
            artifact_root=getattr(args, "artifact_root", None),
        )
        response = service.invoke(args.name, request)
        print(canonical_bytes(response).decode("utf-8"))
        return 0 if response["ok"] else 1
    except Exception:  # noqa: BLE001 - keep malformed CLI input and unexpected details out of output
        from dataforge_workbench.diagnostics.catalog import make_finding

        report = DiagnosticReport.build(
            "tools.cli", findings=(make_finding("DF600"),)
        )
        print(report.as_json())
        return report.exit_code
