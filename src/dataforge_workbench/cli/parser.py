from __future__ import annotations

import argparse
from pathlib import Path

from .cmd_convert import register_convert_parser
from .cmd_sandbox import add_sandbox_subparsers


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


def _add_hf_commands(commands: argparse._SubParsersAction) -> None:
    hf = commands.add_parser("hf", help="inspect pinned Hugging Face repositories and downloads")
    subcommands = hf.add_subparsers(dest="hf_command", required=True)
    tree = subcommands.add_parser("tree", help="list safe files and available quantizations")
    tree.add_argument("repo_id")
    tree.add_argument("--revision", required=True, help="40-character lowercase Git commit SHA")
    tree.add_argument("--kind", choices=("model", "dataset"), default="model")
    tree.add_argument("--vram-mb", type=int, help="GPU memory in MiB")
    tree.add_argument("--ram-mb", type=int, help="system memory in MiB")
    tree.add_argument("--unified", action="store_true", help="CPU and GPU share system memory")
    downloads = subcommands.add_parser("downloads", help="list transfers and pulled artifacts")
    cancel = subcommands.add_parser("cancel", help="cancel an active transfer")
    cancel.add_argument("download_id")
    cancel.add_argument("--cleanup-partial", action="store_true", help="remove staged partial files")
    for name in ("model-store-get-config", "model-store-set-dir", "list-local-models",
                 "scan-external-models", "register-external-model-path", "unregister-external-model-path"):
        command = subcommands.add_parser(name)
        if name == "model-store-set-dir":
            choice = command.add_mutually_exclusive_group(required=True)
            choice.add_argument("--directory")
            choice.add_argument("--reset", action="store_true")
        elif name == "scan-external-models":
            command.add_argument("--folder", action="append")
        elif name == "list-local-models":
            command.add_argument("--workspace", type=Path, required=True)
        elif name.endswith("-model-path"):
            command.add_argument("path")
        _add_output_options(command)
    for sub in (tree, downloads, cancel):
        sub.add_argument("--workspace", type=Path, required=True)
        _add_output_options(sub)


def _add_impact_commands(commands: argparse._SubParsersAction) -> None:
    from dataforge_workbench.impact import (
        ARTIFACT_KINDS,
        MODEL_FAMILIES,
        TRAINER_SOURCES,
        ImpactGatePolicy,
    )

    impact = commands.add_parser("impact", help="evaluate model artifacts and gate releases")
    subcommands = impact.add_subparsers(dest="impact_command", required=True)

    def add(name: str) -> argparse.ArgumentParser:
        sub = subcommands.add_parser(name)
        sub.add_argument("--workspace", type=Path, required=True)
        _add_output_options(sub)
        return sub

    add("list")
    artifact_import = add("import")
    artifact_import.add_argument("path", type=Path)
    artifact_import.add_argument("--kind", choices=sorted(ARTIFACT_KINDS))
    artifact_import.add_argument("--family", choices=sorted(MODEL_FAMILIES), default="text_llm")
    artifact_import.add_argument("--trainer", choices=sorted(TRAINER_SOURCES), default="unknown")
    artifact_import.add_argument("--base-id")
    artifact_import.add_argument("--strict-pin", action="store_true")

    xray = add("xray")
    xray.add_argument("target")
    xray.add_argument("--baseline")

    ingest = add("eval-ingest")
    ingest.add_argument("artifact_id")
    ingest.add_argument("report_path", type=Path)
    ingest.add_argument("--platform", default="external")
    ingest.add_argument("--train-digests", type=Path, help="file with a JSON array or one training digest per line")

    evaluate = add("eval-run")
    evaluate.add_argument("artifact_id")
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--model-args", default="")
    evaluate.add_argument("--tasks", required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--limit", type=float)
    evaluate.add_argument("--batch-size", default="auto")
    for sub, split in ((ingest, "unknown"), (evaluate, "held_out")):
        sub.add_argument("--split", choices=("held_out", "dev", "unknown"), default=split)
        sub.add_argument("--metric")
        sub.add_argument("--threshold", type=float, default=0.5)

    policy = ImpactGatePolicy()
    calibration = add("calibrate-aa")
    calibration.add_argument("eval_id")
    calibration.add_argument("--min-samples", type=int, default=policy.min_samples)
    compare = add("compare")
    compare.add_argument("baseline_eval_id")
    compare.add_argument("candidate_eval_id")
    compare.add_argument("--release-artifact-id")
    compare.add_argument("--min-samples", type=int, default=policy.min_samples)

    gate = add("gate")
    gate.add_argument("--xray-baseline")
    gate.add_argument("--xray-candidate")
    report = add("report")
    report.add_argument("--output-dir", type=Path)
    report.add_argument("--stem", default="impact_report")
    for sub in (compare, gate, report):
        sub.add_argument("--aa-noise-band", type=float)
        sub.add_argument("--min-coverage-ratio", type=float)
    for sub in (gate, report):
        sub.add_argument("--require-stat-sig-improvement", action="store_true")
        sub.add_argument("comparison_id")
        sub.add_argument("--release-artifact-id")
        sub.add_argument("--max-regression-rate", type=float, default=policy.max_regression_rate)
        sub.add_argument("--max-pass-to-fail", type=int)
        sub.add_argument("--min-pass-rate", type=float, default=policy.min_pass_rate)
        sub.add_argument("--min-samples", type=int, default=policy.min_samples)
        sub.add_argument("--allow-contamination-unknown", action="store_true")
        sub.add_argument("--allow-report-only", action="store_true")

    sweep = add("sweep")
    sweep.add_argument("artifact_id")
    sweep.add_argument("--scales", required=True, help="comma-separated LoRA scales, e.g. 0.0,0.5,1.0")
    sweep.add_argument("--disabled", action="store_true")

    retrieval_gate = add("retrieval-gate")
    retrieval_gate.add_argument("--cases", type=Path, required=True, help="JSON array (or {cases: [...]}) of query cases")
    retrieval_gate.add_argument("--baseline", type=Path, required=True, help="baseline RetrievalRunResult JSON")
    retrieval_gate.add_argument("--candidate", type=Path, required=True, help="candidate RetrievalRunResult JSON")
    retrieval_gate.add_argument("--primary-metric", default="ndcg@10")
    retrieval_gate.add_argument("--eval-split", choices=("dev", "holdout"), default="holdout")
    retrieval_gate.add_argument("--min-query-count", type=int, default=20)

    moe_balance = add("moe-balance")
    moe_balance.add_argument("--profile", type=Path, required=True, help="candidate ExpertRoutingProfile JSON")
    moe_balance.add_argument("--baseline", type=Path, default=None, help="optional baseline ExpertRoutingProfile JSON")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dataforge")
    parser.add_argument("--state-db", default=None, help="M1 SQLite state database")
    parser.add_argument("--artifact-root", default=None, help="local ArtifactStore root")
    commands = parser.add_subparsers(dest="command", required=True)
    add_sandbox_subparsers(commands)
    register_convert_parser(commands)

    surgery = commands.add_parser("surgery", help="Merge adapters and evaluate weight edits")
    actions = surgery.add_subparsers(dest="surgery_command", required=True)
    merge = actions.add_parser("lora-merge", help="Merge PEFT adapters into dense deltas")
    merge.add_argument("--adapters", nargs="+", type=Path, required=True)
    merge.add_argument("--output", type=Path, required=True)
    merge.add_argument("--method", choices=("iso_c", "tsv_m", "ties", "dare"), default="iso_c")
    merge.add_argument("--alpha", type=float, default=1.0)
    merge.add_argument("--receipt", type=Path)

    quant = actions.add_parser("quant-plan", help="Plan GGUF and MLX precision for edited tensors")
    quant.add_argument("--receipt", type=Path, required=True)
    quant.add_argument("--write-gguf-rules", type=Path)
    quant.add_argument("--base-bits", type=int, default=4)
    quant.add_argument("--edited-bits", type=int, default=6)

    pareto = actions.add_parser("pareto-eval", help="Select feasible surgery candidates")
    pareto.add_argument("--candidates", type=Path, required=True, help="JSON array of candidate objects")
    pareto.add_argument("--max-ppl-delta", type=float, default=0.03)
    pareto.add_argument("--max-kl", type=float, default=0.1)

    demo = actions.add_parser("quickstart-demo", help="Run a synthetic surgery example")
    demo.add_argument("--output-dir", type=Path, required=True)

    stack_preview = actions.add_parser("merge-stack-preview", help="Preview an ordered merge/surgery stack without mutating weights")
    stack_preview.add_argument("--plan", type=Path, required=True, help="JSON list of steps or object with 'steps'")
    stack_preview.add_argument("--tensors", type=Path, required=True, help="JSON object mapping tensor names to 2D matrices")
    stack_preview.add_argument("--family", default="llm", help="model family policy key")

    stack_gate = actions.add_parser("merge-stack-gate", help="Evaluate fail-closed GGUF export gate for a merge stack")
    stack_gate.add_argument("--stack-id", required=True)
    stack_gate.add_argument("--current-digest", required=True)
    stack_gate.add_argument(
        "--verdict",
        required=True,
        choices=("PASS", "FAIL", "STALE", "INCONCLUSIVE", "MISSING"),
    )
    stack_gate.add_argument("--evaluated-digest", default=None)

    for action in (merge, quant, pareto, demo, stack_preview, stack_gate):
        _add_output_options(action)

    from ..benchmark.schema import DEFAULT_ENDPOINT

    verify_bundle = commands.add_parser("verify-bundle", help="verify files against a pinned offline manifest")
    verify_bundle.add_argument("bundle_dir", type=Path)
    verify_bundle.add_argument("manifest_path", type=Path)
    verify_bundle.add_argument("--revocations", type=Path, help="offline revoked_key_ids snapshot (JSON)")
    verify_bundle.add_argument("--allow-extra", action="store_true")
    verify_bundle.add_argument("--json", action="store_true")

    bench = commands.add_parser("bench", help="run all scheduled trials against a loopback chat endpoint")
    bench.add_argument("prompts_path", type=Path, help="JSON array of prompt strings")
    bench.add_argument("--model", required=True)
    bench.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    bench.add_argument("--cold-runs", type=int, default=1)
    bench.add_argument("--warm-runs", type=int, default=0)
    bench.add_argument("--out", type=Path)
    bench.add_argument("--impact-out", type=Path)
    bench.add_argument("--json", action="store_true")

    initialize = commands.add_parser("init", help="create or reuse a local workspace")
    initialize.add_argument("--name", dest="name", default=None, help="optional project display name")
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
    diagnose.add_argument("--hardware-gate", action="store_true")
    diagnose.add_argument("--pid", type=int)
    diagnose.add_argument("--endpoint")
    diagnose.add_argument("--timeout-s", type=float, default=15.0)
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

    promotion = studio_commands.add_parser("fork-serve-check")
    promotion.add_argument("--workspace", type=Path, required=True)
    promotion.add_argument("--project-id", required=True)
    promotion.add_argument("--checkpoint-id", required=True)
    promotion.add_argument("--fencing-token", type=int, required=True)
    promotion.add_argument("--active-sha256", required=True)
    promotion.add_argument("--confirmed", action="store_true", required=True)
    _add_output_options(promotion)

    for operation in ("fork-history", "fork-branch"):
        fork = studio_commands.add_parser(operation)
        fork.add_argument("--workspace", type=Path, required=True)
        fork.add_argument("--project-id", required=True)
        if operation == "fork-branch":
            fork.add_argument("--checkpoint-id", required=True)
            fork.add_argument("--new-branch-name", required=True)
            fork.add_argument("--fencing-token", type=int, required=True)
        _add_output_options(fork)

    for operation in ("fork-capture", "fork-train"):
        fork = studio_commands.add_parser(operation)
        fork.add_argument("--workspace", type=Path, required=True)
        fork.add_argument("--project-id", required=True)
        fork.add_argument("--fencing-token", type=int, required=True)
        if operation == "fork-capture":
            fork.add_argument("--run-id", required=True)
        else:
            fork.add_argument("--checkpoint-id", required=True)
            fork.add_argument("--confirm-training", action="store_true", required=True)
        _add_output_options(fork)

    memory = studio_commands.add_parser("project-memory", help="read approved case and Studio run references")
    memory.add_argument("--workspace", type=Path, required=True)
    memory.add_argument("--project-id", required=True)
    memory.add_argument("--query", default="")
    memory.add_argument("--limit", type=int, default=20)
    _add_output_options(memory)

    research_mem = studio_commands.add_parser("research-memory", help="list immutable project-scoped research memory summaries")
    research_mem.add_argument("--workspace", type=Path, required=True)
    research_mem.add_argument("--project-id", required=True)
    _add_output_options(research_mem)

    idle_status = studio_commands.add_parser("idle-status", help="inspect opt-in idle research scheduler state (read-only)")
    idle_status.add_argument("--workspace", type=Path, required=True)
    idle_status.add_argument("--project-id", required=True)
    _add_output_options(idle_status)

    share_inspect = studio_commands.add_parser("share-inspect", help="inspect a received research sharing bundle without executing")
    share_inspect.add_argument("--bundle", type=Path, required=True)
    share_inspect.add_argument("--local-conditions", type=Path, required=True)
    _add_output_options(share_inspect)

    transfer_status = studio_commands.add_parser("transfer-status", help="read-only summary of cross-project transfer grants and proposals")
    transfer_status.add_argument("--workspace", type=Path, required=True)
    transfer_status.add_argument("--project-id", required=True)
    _add_output_options(transfer_status)

    coord_snapshot = studio_commands.add_parser("coordinator-snapshot", help="inspect cluster resource snapshot from a coordinator ledger")
    coord_snapshot.add_argument("--ledger", type=Path, required=True)
    coord_snapshot.add_argument("--now", type=float, default=None)
    _add_output_options(coord_snapshot)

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
    studio_ft.add_argument("--execution-mode", choices=("colab_api", "notebook_fallback", "local", "local_mlx", "ssh_remote", "kaggle_api"), default=None)
    studio_ft.add_argument("--vaccine-vector-id", default=None)
    _add_output_options(studio_ft)

    studio_steer_ext = studio_commands.add_parser("steer-extract")
    studio_steer_ext.add_argument("--workspace", type=Path, required=True)
    studio_steer_ext.add_argument("--base-model", required=True)
    studio_steer_ext.add_argument("--trait", required=True)
    studio_steer_ext.add_argument("--layer-fraction", type=float, default=0.6)
    studio_steer_ext.add_argument("--runtime-spec", default=None)
    studio_steer_ext.add_argument("--execution-mode", choices=("colab_api", "notebook_fallback", "local", "local_mlx", "ssh_remote", "kaggle_api"), default=None)
    _add_output_options(studio_steer_ext)

    studio_steer_cmp = studio_commands.add_parser("steer-compare")
    studio_steer_cmp.add_argument("--workspace", type=Path, required=True)
    studio_steer_cmp.add_argument("--vector-id", required=True)
    studio_steer_cmp.add_argument("--prompt", required=True)
    studio_steer_cmp.add_argument("--alpha", type=float, default=1.0)
    studio_steer_cmp.add_argument("--bake-mode", choices=("none", "orthogonalize", "bias_shift"), default="none")
    studio_steer_cmp.add_argument("--execution-mode", choices=("colab_api", "notebook_fallback", "local", "local_mlx", "ssh_remote", "kaggle_api"), default=None)
    _add_output_options(studio_steer_cmp)

    from .cmd_research_map import add_research_map_subparsers

    add_research_map_subparsers(commands)
    from .cmd_behavior import add_behavior_subparsers

    add_behavior_subparsers(commands)
    _add_impact_commands(commands)
    _add_hf_commands(commands)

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
