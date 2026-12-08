from __future__ import annotations

import argparse
import sys

from .cmd_workflow import _render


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
