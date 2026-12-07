from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from dataforge_workbench.diagnostics.engine import DiagnosticEngine
from dataforge_workbench.diagnostics.report import DiagnosticReport

from .render import render_human


def _add_output_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="emit stable JSON")
    parser.add_argument("--no-live", action="store_true", help="skip notifying the running Desktop App")


def _add_config_options(parser: argparse.ArgumentParser) -> None:
    if "--workspace" not in parser._option_string_actions:
        parser.add_argument("--workspace", type=Path, default=argparse.SUPPRESS)
    parser.add_argument("--state-db", default=argparse.SUPPRESS, help="M1 SQLite state database")
    parser.add_argument("--artifact-root", default=argparse.SUPPRESS, help="local ArtifactStore root")


def _add_workflow_options(parser: argparse.ArgumentParser, *, runtime: bool = False) -> None:
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--state-db", default=argparse.SUPPRESS, help="M1 SQLite state database override")
    parser.add_argument("--artifact-root", default=argparse.SUPPRESS, help="local ArtifactStore root override")
    if runtime:
        parser.add_argument(
            "--document-policy",
            choices=("docling", "unstructured", "docling_then_unstructured"),
            default="docling_then_unstructured",
        )
        parser.add_argument("--docling-artifacts")
        parser.add_argument("--ffmpeg", default="ffmpeg")
        parser.add_argument("--ffprobe", default="ffprobe")
        parser.add_argument("--asr-model")
        parser.add_argument("--asr-device", choices=("cpu", "cuda"), default="cpu")
        parser.add_argument("--compute-type", default="int8")
        parser.add_argument("--asr-language")
        parser.add_argument("--teacher-model-root")
        parser.add_argument("--teacher-model-id", default="facebook/nllb-200-distilled-600M")
        parser.add_argument("--teacher-memory-mb", type=int, default=4096)
        parser.add_argument("--source-language")
        parser.add_argument("--target-language")
    _add_output_options(parser)


def _bounded_task_count(value: str) -> int:
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer from 1 to 1000") from exc
    if not 1 <= count <= 1000:
        raise argparse.ArgumentTypeError("must be an integer from 1 to 1000")
    return count


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dataforge")
    parser.add_argument("--state-db", default=None, help="M1 SQLite state database")
    parser.add_argument("--artifact-root", default=None, help="local ArtifactStore root")
    commands = parser.add_subparsers(dest="command", required=True)

    initialize = commands.add_parser("init", help="create or reuse a local workspace")
    _add_workflow_options(initialize)

    run = commands.add_parser("run", help="run one local file through existing DataForge stages")
    _add_workflow_options(run, runtime=True)
    run.add_argument("--source", required=True, type=Path)
    run.add_argument("--profile", required=True, choices=("text", "subtitle", "document", "media"))
    run.add_argument("--teacher", choices=("none", "nllb"), default="none")

    resume = commands.add_parser("resume", help="continue a RUNNING workflow")
    _add_workflow_options(resume, runtime=True)
    resume.add_argument("--run", dest="run_id", required=True)
    resume.add_argument("--profile", choices=("text", "subtitle", "document", "media"))
    resume.add_argument("--teacher", choices=("none", "nllb"))

    retry = commands.add_parser("retry", help="start a new run from a FAILED workflow")
    _add_workflow_options(retry, runtime=True)
    retry.add_argument("--run", dest="run_id", required=True)
    retry.add_argument("--profile", choices=("text", "subtitle", "document", "media"))
    retry.add_argument("--teacher", choices=("none", "nllb"))

    export = commands.add_parser("export", help="copy a verified M7 dataset to a new directory")
    _add_workflow_options(export)
    export.add_argument("--run", dest="run_id", required=True)
    export.add_argument("--output", required=True, type=Path)

    status = commands.add_parser("status")
    status.add_argument("--run", dest="run_id")
    _add_config_options(status)
    _add_output_options(status)

    doctor = commands.add_parser("doctor")
    doctor.add_argument("--fix", action="store_true", help="apply only whitelisted cache fixes")
    doctor.add_argument("--media", action="store_true", help="run optional M4 media checks")
    doctor.add_argument("--ffmpeg", default="ffmpeg")
    doctor.add_argument("--ffprobe", default="ffprobe")
    doctor.add_argument("--asr-model")
    doctor.add_argument("--asr-device", choices=("cpu", "cuda"), default="cpu")
    doctor.add_argument("--compute-type", default="int8")
    doctor.add_argument("--documents", action="store_true", help="run optional M5 document checks")
    doctor.add_argument("--teachers", action="store_true", help="run read-only M6 teacher checks")
    doctor.add_argument(
        "--document-policy",
        choices=("docling", "unstructured", "docling_then_unstructured"),
        default="docling_then_unstructured",
    )
    doctor.add_argument("--docling-artifacts")
    _add_config_options(doctor)
    _add_output_options(doctor)

    inspect = commands.add_parser("inspect")
    inspect_commands = inspect.add_subparsers(dest="inspect_kind", required=True)
    for kind in ("run", "stage", "artifact"):
        target = inspect_commands.add_parser(kind)
        target.add_argument("identifier")
        _add_config_options(target)
        _add_output_options(target)

    verify = commands.add_parser("verify")
    selector = verify.add_mutually_exclusive_group()
    selector.add_argument("--all", action="store_true")
    selector.add_argument("--run", dest="run_id")
    selector.add_argument("--artifact", dest="artifact_id")
    _add_config_options(verify)
    _add_output_options(verify)

    diagnose = commands.add_parser("diagnose")
    diagnose.add_argument("--run", dest="run_id")
    _add_config_options(diagnose)
    _add_output_options(diagnose)

    artifacts = commands.add_parser("artifacts")
    artifacts.add_argument("--run", dest="run_id")
    _add_config_options(artifacts)
    _add_output_options(artifacts)

    cache = commands.add_parser("cache")
    cache_commands = cache.add_subparsers(dest="cache_command", required=True)
    cache_explain = cache_commands.add_parser("explain")
    cache_explain.add_argument("stage_signature")
    _add_config_options(cache_explain)
    _add_output_options(cache_explain)

    teacher = commands.add_parser("teacher")
    teacher_commands = teacher.add_subparsers(dest="teacher_command", required=True)
    teacher_status = teacher_commands.add_parser("status")
    teacher_status.add_argument("job_id")
    _add_config_options(teacher_status)
    _add_output_options(teacher_status)
    teacher_cache = teacher_commands.add_parser("cache-explain")
    teacher_cache.add_argument("request_signature")
    _add_config_options(teacher_cache)
    _add_output_options(teacher_cache)

    qa = commands.add_parser("qa")
    qa_commands = qa.add_subparsers(dest="qa_command", required=True)
    qa_inspect = qa_commands.add_parser("inspect")
    qa_inspect.add_argument("artifact_id")
    _add_config_options(qa_inspect)
    _add_output_options(qa_inspect)

    dataset = commands.add_parser("dataset")
    dataset_commands = dataset.add_subparsers(dest="dataset_command", required=True)
    dataset_verify = dataset_commands.add_parser("verify")
    dataset_verify.add_argument("manifest_artifact_id")
    _add_config_options(dataset_verify)
    _add_output_options(dataset_verify)

    tool = commands.add_parser("tool", help="invoke one bounded local DataForge tool")
    tool.add_argument("name", choices=(
        "search_corpus", "ingest_source", "start_job", "status",
        "diagnose", "list_review_items", "export_dataset",
    ))
    tool.add_argument("--workspace", type=Path, required=True)
    tool.add_argument("--request-json", required=True)
    dataset_run = dataset_commands.add_parser("run", help="run one approved M11 dataset profile")
    _add_workflow_options(dataset_run)
    dataset_run.add_argument(
        "--profile",
        required=True,
        choices=("monolingual_cleanup", "instruction_dataset", "parallel_book_dataset"),
    )
    dataset_run.add_argument("--record-artifact", help="existing immutable Record Artifact ID")
    dataset_run.add_argument("--pair-manifest", help="existing explicit pair-manifest Artifact ID")
    for operation in ("resume", "retry"):
        command = dataset_commands.add_parser(operation, help=f"{operation} an M11 profile run")
        _add_workflow_options(command)
        command.add_argument("--run", dest="run_id", required=True)

    state = commands.add_parser("state")
    state_commands = state.add_subparsers(dest="state_command", required=True)
    state_explain = state_commands.add_parser("explain")
    state_explain.add_argument("run_id")
    state_explain.add_argument("--stage-index", type=int)
    _add_config_options(state_explain)
    _add_output_options(state_explain)

    multiworker = commands.add_parser("multiworker", help="coordinate bounded local DataForge work units")
    multiworker_commands = multiworker.add_subparsers(dest="multiworker_command", required=True)
    submit_source = multiworker_commands.add_parser("submit-source")
    _add_workflow_options(submit_source, runtime=True)
    submit_source.add_argument("--materialization", action="append", required=True)
    submit_source.add_argument("--profile", required=True, choices=("text", "document", "subtitle", "media"))
    submit_source.add_argument("--teacher", choices=("none", "nllb"), default="none")

    submit_replacement = multiworker_commands.add_parser("submit-replacement")
    _add_workflow_options(submit_replacement)
    submit_replacement.add_argument("--review-id", action="append", required=True)

    worker_run = multiworker_commands.add_parser("run")
    _add_workflow_options(worker_run)
    worker_run.add_argument("--job", required=True)
    worker_run.add_argument("--max-tasks", type=_bounded_task_count, default=1)

    for name in ("status", "cancel", "recover"):
        command = multiworker_commands.add_parser(name)
        _add_workflow_options(command)
        command.add_argument("--job", required=True)

    studio = commands.add_parser("studio", help="operate Data-Forge v2 All-in-One Studio")
    studio_commands = studio.add_subparsers(dest="studio_command", required=True)

    studio_overview = studio_commands.add_parser("overview")
    studio_overview.add_argument("--workspace", type=Path, required=True)
    _add_output_options(studio_overview)

    studio_colab = studio_commands.add_parser("colab-status")
    studio_colab.add_argument("--workspace", type=Path, required=True)
    _add_output_options(studio_colab)

    studio_login = studio_commands.add_parser(
        "colab-login",
        help="sign in with your Google OAuth Desktop credentials for Google Colab API",
    )
    studio_login.add_argument("--workspace", type=Path, required=True)
    studio_login.add_argument("--client-id-file", type=Path, default=None)
    studio_login.add_argument("--client-id", default=None)
    studio_login.add_argument("--client-secret", default="")
    studio_login.add_argument("--no-browser", action="store_true")
    studio_login.add_argument("--timeout", type=int, default=180)
    _add_output_options(studio_login)

    studio_pairs_list = studio_commands.add_parser("pairs-list")
    studio_pairs_list.add_argument("--workspace", type=Path, required=True)
    studio_pairs_list.add_argument("--trait", default=None)
    _add_output_options(studio_pairs_list)

    studio_pairs_add = studio_commands.add_parser("pairs-add")
    studio_pairs_add.add_argument("--workspace", type=Path, required=True)
    studio_pairs_add.add_argument("--trait", required=True)
    studio_pairs_add.add_argument("--prompt", required=True)
    studio_pairs_add.add_argument("--positive", required=True)
    studio_pairs_add.add_argument("--negative", required=True)
    _add_output_options(studio_pairs_add)

    studio_ft = studio_commands.add_parser("finetune")
    studio_ft.add_argument("--workspace", type=Path, required=True)
    studio_ft.add_argument("--base-model", required=True)
    studio_ft.add_argument("--manifest", required=True)
    studio_ft.add_argument("--epochs", type=int, default=1)
    studio_ft.add_argument("--lora-r", type=int, default=16)
    studio_ft.add_argument("--learning-rate", type=float, default=2e-4)
    studio_ft.add_argument("--runtime-spec", default=None)
    studio_ft.add_argument("--execution-mode", choices=("colab_api", "notebook_fallback", "local", "local_mlx", "ssh_remote"), default=None)
    studio_ft.add_argument("--vaccine-vector-id", default=None)
    _add_output_options(studio_ft)

    studio_steer_ext = studio_commands.add_parser("steer-extract")
    studio_steer_ext.add_argument("--workspace", type=Path, required=True)
    studio_steer_ext.add_argument("--base-model", required=True)
    studio_steer_ext.add_argument("--trait", required=True)
    studio_steer_ext.add_argument("--layer-fraction", type=float, default=0.6)
    studio_steer_ext.add_argument("--runtime-spec", default=None)
    studio_steer_ext.add_argument("--execution-mode", choices=("colab_api", "notebook_fallback", "local", "local_mlx", "ssh_remote"), default=None)
    _add_output_options(studio_steer_ext)

    studio_steer_cmp = studio_commands.add_parser("steer-compare")
    studio_steer_cmp.add_argument("--workspace", type=Path, required=True)
    studio_steer_cmp.add_argument("--vector-id", required=True)
    studio_steer_cmp.add_argument("--prompt", required=True)
    studio_steer_cmp.add_argument("--alpha", type=float, default=1.0)
    studio_steer_cmp.add_argument("--bake-mode", choices=("none", "orthogonalize", "bias_shift"), default="none")
    studio_steer_cmp.add_argument("--execution-mode", choices=("colab_api", "notebook_fallback", "local", "local_mlx", "ssh_remote"), default=None)
    _add_output_options(studio_steer_cmp)

    live = commands.add_parser("live", help="synchronize and control the running DataForge Desktop App")
    live_commands = live.add_subparsers(dest="live_command", required=True)

    live_status = live_commands.add_parser("status", help="inspect active Desktop Live IPC status")
    live_status.add_argument("--compact", action="store_true")

    live_go = live_commands.add_parser("go", help="focus a view inside the running Desktop App")
    live_go.add_argument("route")
    live_go.add_argument("--query", default=None)
    live_go.add_argument("--split", default=None)
    live_go.add_argument("--actor", default="agent")
    live_go.add_argument("--compact", action="store_true")

    live_gpu = live_commands.add_parser("gpu", help="toggle or configure GPU power live inside Studio")
    live_gpu.add_argument("power", choices=("on", "off", "toggle"), nargs="?", default="toggle")
    live_gpu.add_argument("--target", default=None)
    live_gpu.add_argument("--no-follow", action="store_true")
    live_gpu.add_argument("--actor", default="agent")
    live_gpu.add_argument("--compact", action="store_true")

    live_rpc = live_commands.add_parser("rpc", help="call any desktop sidecar RPC method through Live IPC")
    live_rpc.add_argument("method")
    live_rpc.add_argument("payload_json", nargs="?", default="{}")
    live_rpc.add_argument("--ws", type=Path, default=None)
    live_rpc.add_argument("--no-follow", action="store_true")
    live_rpc.add_argument("--dry-run", action="store_true")
    live_rpc.add_argument("-y", "--yes", action="store_true")
    live_rpc.add_argument("--actor", default="agent")
    live_rpc.add_argument("--compact", action="store_true")

    live_batch = live_commands.add_parser("batch", help="execute multiple Live IPC ops in one round-trip")
    live_batch.add_argument("--file", type=Path, default=None)
    live_batch.add_argument("--ws", type=Path, default=None)
    live_batch.add_argument("--stop-on-error", action="store_true")
    live_batch.add_argument("--dry-run", action="store_true")
    live_batch.add_argument("-y", "--yes", action="store_true")
    live_batch.add_argument("--actor", default="agent")
    live_batch.add_argument("--compact", action="store_true")

    live_schema = live_commands.add_parser("schema", help="fetch live schema of routes, aliases, and RPC methods")
    live_schema.add_argument("filter", nargs="?", default=None)
    live_schema.add_argument("--full", action="store_true")
    live_schema.add_argument("--compact", action="store_true")

    live_commands.add_parser("watch", help="stream real-time desktop & agent events as NDJSON")

    live_comp = live_commands.add_parser("completions", help="print shell completion script")
    live_comp.add_argument("shell", choices=("zsh", "bash", "fish"), default="zsh", nargs="?")
    return parser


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
    from dataforge_workbench.diagnostics.report import DiagnosticReport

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
            data = init_workspace(**paths)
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
    except Exception:  # noqa: BLE001 - notification must not replace a successful workflow result
        pass
    return _render(report, json_output)


def _m11_profile_command(args: argparse.Namespace, json_output: bool) -> int:
    from dataforge_workbench.diagnostics.catalog import make_finding
    from dataforge_workbench.diagnostics.report import DiagnosticReport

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
    from dataforge_workbench.multiworker.service import MultiworkerService, _safe_failure_code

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


def _studio_command(args: argparse.Namespace, json_output: bool) -> int:
    from dataforge_workbench.diagnostics.catalog import make_finding
    from dataforge_workbench.diagnostics.report import DiagnosticReport
    from dataforge_workbench.studio import StudioError, StudioService

    operation = args.studio_command
    try:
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


def _live_command(args: argparse.Namespace) -> int:
    from .live_client import LiveClient, LiveSyncError

    op = args.live_command
    compact = bool(getattr(args, "compact", False))

    def dump(val: object) -> None:
        if compact:
            print(json.dumps(val, ensure_ascii=False, separators=(",", ":")))
        else:
            print(json.dumps(val, ensure_ascii=False, indent=2))

    if op == "completions":
        shell = args.shell
        if shell == "zsh":
            print(
                "#compdef dataforge dforge\n"
                "_arguments '*:arg:(status go gpu rpc batch watch schema completions)'"
            )
        elif shell == "bash":
            print("complete -W 'status go gpu rpc batch watch schema completions' dataforge dforge")
        else:
            print("complete -c dataforge -f -a 'status go gpu rpc batch watch schema completions'")
        return 0

    try:
        if op == "status":
            dump(LiveClient().status())
            return 0
        if op == "go":
            dump(
                LiveClient().navigate(
                    args.route,
                    query=args.query,
                    split=args.split,
                    actor=args.actor,
                )
            )
            return 0
        if op == "gpu":
            dump(
                LiveClient().gpu(
                    args.power,
                    target=args.target,
                    follow=not args.no_follow,
                    actor=args.actor,
                )
            )
            return 0
        if op == "rpc":
            raw_json = sys.stdin.read() if args.payload_json == "-" else args.payload_json
            payload = json.loads(raw_json) if raw_json.strip() else {}
            if not isinstance(payload, dict):
                raise ValueError("rpc payload must be a JSON object")
            ws_str = str(args.ws.expanduser().resolve()) if args.ws is not None else None
            dump(
                LiveClient().rpc(
                    args.method,
                    payload,
                    workspace=ws_str,
                    follow=not args.no_follow,
                    dry_run=bool(getattr(args, "dry_run", False)),
                    confirm=bool(getattr(args, "yes", False)),
                    enforce_confirm=True,
                    actor=args.actor,
                )
            )
            return 0
        if op == "batch":
            raw_batch = (
                args.file.read_text(encoding="utf-8")
                if args.file is not None
                else sys.stdin.read()
            ).strip()
            if not raw_batch:
                raise LiveSyncError("batch input is empty")
            if raw_batch.startswith("["):
                ops = json.loads(raw_batch)
            else:
                ops = [json.loads(line) for line in raw_batch.splitlines() if line.strip()]
            if not isinstance(ops, list):
                raise LiveSyncError("batch ops must be a JSON array or NDJSON")
            ws_arg = getattr(args, "ws", None)
            ws_str = str(ws_arg.expanduser().resolve()) if ws_arg is not None else None
            res = LiveClient().batch(
                ops,
                workspace=ws_str,
                stop_on_error=args.stop_on_error,
                dry_run=bool(getattr(args, "dry_run", False)),
                confirm=bool(getattr(args, "yes", False)),
                enforce_confirm=True,
                actor=args.actor,
            )
            dump(res)
            if res.get("allOk") is False:
                for step in res.get("results") or ():
                    if isinstance(step, dict) and step.get("ok") is False:
                        detail = step.get("errorDetail")
                        if isinstance(detail, dict):
                            raw_exit = detail.get("exitCode")
                            if isinstance(raw_exit, int) and not isinstance(raw_exit, bool):
                                return raw_exit
                        return 1
                return 1
            return 0
        if op == "schema":
            dump(
                LiveClient().schema(
                    filter=getattr(args, "filter", None),
                    include_params=bool(getattr(args, "full", False)),
                )
            )
            return 0
        if op == "watch":
            for event in LiveClient().watch():
                print(json.dumps(event, ensure_ascii=False, separators=(",", ":")), flush=True)
            return 0
    except (LiveSyncError, ValueError, OSError) as exc:
        err_body: dict[str, object] = {"ok": False, "error": str(exc)}
        exit_code = 2 if isinstance(exc, ValueError) else 1
        if isinstance(exc, ValueError):
            err_body["hint"] = "Provide valid JSON: an object for live rpc, or an array of operations for live batch."
        if isinstance(exc, LiveSyncError) and exc.code is not None:
            err_body["errorDetail"] = exc.to_detail()
            exit_code = exc.exit_code
        print(json.dumps(err_body, ensure_ascii=False))
        return exit_code
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    json_output = bool(getattr(args, "json", False))
    if args.command == "live":
        return _live_command(args)
    if args.command == "studio":
        return _studio_command(args, json_output)
    if args.command == "tool":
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
            from dataforge_workbench.diagnostics.report import DiagnosticReport

            report = DiagnosticReport.build(
                "tools.cli", findings=(make_finding("DF600"),)
            )
            print(report.as_json())
            return report.exit_code
    if args.command == "multiworker":
        return _multiworker_command(args, json_output)
    if args.command in {"init", "run", "resume", "retry", "export"}:
        return _workflow_command(args, json_output)
    if args.command == "dataset" and args.dataset_command in {"run", "resume", "retry"}:
        return _m11_profile_command(args, json_output)
    state_db, artifact_root = _diagnostic_paths(args)
    engine = DiagnosticEngine(
        state_db,
        artifact_root,
    )
    if args.command == "status":
        return _render(engine.status(run_id=args.run_id), json_output)
    if args.command == "doctor":
        if args.documents:
            return _render(
                engine.document_doctor(
                    policy=args.document_policy,
                    artifacts_path=Path(args.docling_artifacts) if args.docling_artifacts else None,
                ),
                json_output,
            )
        if args.teachers:
            return _render(engine.teacher_doctor(), json_output)
        if args.media:
            return _render(
                engine.media_doctor(
                    ffmpeg=args.ffmpeg,
                    ffprobe=args.ffprobe,
                    model_path=Path(args.asr_model) if args.asr_model else None,
                    device=args.asr_device,
                    compute_type=args.compute_type,
                ),
                json_output,
            )
        return _render(engine.doctor(fix=args.fix), json_output)
    if args.command == "inspect":
        return _render(engine.inspect(args.inspect_kind, args.identifier), json_output)
    if args.command == "verify":
        return _render(
            engine.verify(run_id=args.run_id, artifact_id=args.artifact_id),
            json_output,
        )
    if args.command == "diagnose":
        return _render(engine.diagnose(run_id=args.run_id), json_output)
    if args.command == "artifacts":
        return _render(engine.artifacts(run_id=args.run_id), json_output)
    if args.command == "cache" and args.cache_command == "explain":
        return _render(engine.cache_explain(args.stage_signature), json_output)
    if args.command == "teacher" and args.teacher_command == "status":
        return _render(engine.teacher_status(args.job_id), json_output)
    if args.command == "teacher" and args.teacher_command == "cache-explain":
        return _render(engine.teacher_cache_explain(args.request_signature), json_output)
    if args.command == "qa" and args.qa_command == "inspect":
        return _render(engine.qa_inspect(args.artifact_id), json_output)
    if args.command == "dataset" and args.dataset_command == "verify":
        return _render(engine.dataset_verify(args.manifest_artifact_id), json_output)
    if args.command == "state" and args.state_command == "explain":
        return _render(
            engine.state_explain(args.run_id, stage_index=args.stage_index),
            json_output,
        )
    parser.error("unsupported diagnostic command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
