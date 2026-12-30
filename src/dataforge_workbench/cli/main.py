from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from dataforge_workbench.diagnostics.engine import DiagnosticEngine

from .cmd_behavior import _behavior_command
from .cmd_hf import _hf_command
from .cmd_impact import _impact_command
from .cmd_live import _live_command
from .cmd_sandbox import _sandbox_command
from .cmd_studio import _studio_command
from .cmd_workflow import (
    _diagnostic_paths,
    _m11_profile_command,
    _multiworker_command,
    _path_argument,
    _render,
    _tool_command,
    _workflow_command,
)
from .parser import (
    _add_config_options,
    _add_output_options,
    _add_workflow_options,
    _bounded_task_count,
    _build_parser,
)

__all__ = [
    "_add_config_options",
    "_add_output_options",
    "_add_workflow_options",
    "_bounded_task_count",
    "_build_parser",
    "_diagnostic_paths",
    "_hf_command",
    "_impact_command",
    "_live_command",
    "_m11_profile_command",
    "_multiworker_command",
    "_path_argument",
    "_render",
    "_studio_command",
    "_workflow_command",
    "main",
]


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    json_output = bool(getattr(args, "json", False))
    if args.command == "behavior" or (
        args.command == "studio" and args.studio_command not in {"share-inspect", "coordinator-snapshot"}
    ):
        from dataforge_workbench.security.project_gate import (
            ProjectGateError,
            verify_project_target,
        )

        try:
            verify_project_target(args.workspace.absolute(), expected_project_id=getattr(args, "project_id", None))
        except ProjectGateError as exc:
            message = f"{exc} Open an existing project or run dataforge init first."
            print(json.dumps({"ok": False, "error": message, "code": exc.code}) if json_output else message)
            return 1
    if args.command in {"verify-bundle", "bench"}:
        from .cmd_trust_bench import trust_bench_command

        return trust_bench_command(args)
    if args.command == "surgery":
        from .cmd_surgery import surgery_command

        return surgery_command(args)
    if args.command == "convert":
        from .cmd_convert import handle_convert_command

        return handle_convert_command(args)
    if args.command == "sandbox":
        return _sandbox_command(args, json_output)
    if args.command == "live":
        return _live_command(args)
    if args.command == "studio":
        return _studio_command(args, json_output)
    if args.command == "hf":
        return _hf_command(args, json_output)
    if args.command == "research-map":
        from .cmd_research_map import research_map_command

        return research_map_command(args)
    if args.command == "behavior":
        return _behavior_command(args, json_output)
    if args.command == "impact":
        return _impact_command(args, json_output)
    if args.command == "tool":
        return _tool_command(args)
    if args.command == "multiworker":
        return _multiworker_command(args, json_output)
    if args.command in {"init", "run", "resume", "retry", "export"}:
        return _workflow_command(args, json_output)
    if args.command == "dataset" and args.dataset_command in {"run", "resume", "retry"}:
        return _m11_profile_command(args, json_output)
    if args.command == "diagnose" and args.hardware_gate:
        from dataforge_workbench.studio.hardware_gate import run_hardware_gate

        try:
            result = run_hardware_gate(pid=args.pid, endpoint=args.endpoint, timeout_s=args.timeout_s)
        except ValueError as exc:
            print(json.dumps({"ok": False, "error": str(exc)}) if json_output else str(exc))
            return 1
        print(json.dumps(result, indent=None if json_output else 2, allow_nan=False))
        return 0 if result["passed"] else 1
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
