"""Shared compilation and execution for Studio vision and speech training."""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import json
import shutil
import tempfile
import threading
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from dataforge_workbench.security.paths import (
    external_relative_path,
    open_artifact_file,
)
from dataforge_workbench.security.supply_chain import safe_zip_members

from .bundles import (
    DEFAULT_WHISPER_MAX_DURATION_MS,
    MultimodalBundleStore,
    cleanup_readonly_view,
)
from .colab import _redact_colab_output, redact_colab_sensitive_text
from .compute import ComputeRunHandle
from .local import StudioRunCancelled, terminate_local_process_tree
from .models import (
    VALID_EXECUTION_MODES,
    ExecutionMode,
    StudioError,
    StudioRunRecord,
    atomic_write_text,
    utc_now_iso,
)
from .recipes import JobPlan, RecipeCapabilities, verify_output_manifest
from .telemetry import append_telemetry_event, bounded_telemetry_events
from .training_config import ProTrainingConfig, parse_pro_training_config

if TYPE_CHECKING:
    from .service import StudioService


def bundles_get(
    service: StudioService,
    *,
    bundle_id: str,
    verify: bool = False,
    preview_asset_digest: str | None = None,
    preview_max_bytes: int = 262_144,
    include_waveform: bool = False,
    waveform_bins: int = 128,
    include_held_out_samples: bool = False,
) -> dict[str, Any]:
    """Add opt-in media and held-out previews to the bundle response."""
    from .media_preview import (
        build_audio_waveform_preview,
        build_vqa_asset_preview,
        extract_held_out_samples,
    )

    if preview_asset_digest is None and not include_held_out_samples:
        return service.bundles_get(bundle_id=bundle_id, verify=verify)
    with MultimodalBundleStore.for_workspace(service.workspace) as store:
        manifest = store.load_bundle(bundle_id)
        payload: dict[str, Any] = {"bundle": manifest.to_dict()}
        if verify:
            payload["verification"] = store.verify_bundle(bundle_id)
        if preview_asset_digest is not None:
            digest = preview_asset_digest.lower()
            if not any(asset.asset_digest == digest for asset in manifest.assets):
                raise StudioError("DF102", "Preview asset does not belong to the selected bundle")
            payload["asset_preview"] = build_vqa_asset_preview(store, digest, max_bytes=preview_max_bytes)
            if include_waveform:
                payload["waveform_preview"] = build_audio_waveform_preview(store, digest, bins=waveform_bins)
        if include_held_out_samples:
            payload["held_out_samples"] = extract_held_out_samples(store, manifest)
    return payload


_RECIPE_ENTRY_POINT = '\nif __name__ == "__main__":\n    main()'
_TRANSPORT_RUNNER = '''
import hashlib
import os
import shutil
import tempfile
import zipfile
from pathlib import Path


def _run_with_artifact_transport():
    recipe_emit = emit

    def emit_with_archive(stage, **fields):
        if stage == "training_completed" and "adapter_dir" in fields and "adapter_zip_path" not in fields:
            adapter = Path(fields["adapter_dir"])
            if not adapter.resolve().is_relative_to(Path.cwd().resolve()) or adapter.is_symlink():
                raise ValueError("Adapter output must stay within the training directory")
            archive_path = adapter.parent / "dataforge_adapter.zip"
            with zipfile.ZipFile(archive_path, "x") as archive:
                for path in sorted(adapter.rglob("*")):
                    if path.is_symlink():
                        raise ValueError("Symbolic links are forbidden in adapter output")
                    if path.is_file():
                        archive.write(path, path.relative_to(adapter).as_posix())
            with archive_path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            fields.update(adapter_zip_path=str(archive_path), adapter_zip_bytes=archive_path.stat().st_size,
                          adapter_zip_sha256=f"sha256:{digest}")
        recipe_emit(stage, **fields)

    globals()["emit"] = emit_with_archive
    try:
        if not _BUNDLE_ARCHIVE:
            main()
            return
        with tempfile.TemporaryDirectory(prefix="dataforge-bundle-") as temporary:
            root = Path(temporary)
            with zipfile.ZipFile(_BUNDLE_ARCHIVE) as archive:
                for relative_path in _BUNDLE_FILES:
                    target = root / relative_path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(relative_path) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output)
            previous = os.environ.get("DATAFORGE_BUNDLE_ROOT")
            os.environ["DATAFORGE_BUNDLE_ROOT"] = str(root)
            try:
                main()
            finally:
                if previous is None:
                    os.environ.pop("DATAFORGE_BUNDLE_ROOT", None)
                else:
                    os.environ["DATAFORGE_BUNDLE_ROOT"] = previous
    finally:
        globals()["emit"] = recipe_emit


if __name__ == "__main__":
    _run_with_artifact_transport()
'''


def _script_with_transport(
    script: str, *, bundle_archive: str = "", bundle_files: tuple[str, ...] = (),
) -> str:
    # Keep custom runners that supply their own artifact transfer contract.
    if not script.rstrip().endswith(_RECIPE_ENTRY_POINT):
        return script
    source = script.rstrip().removesuffix(_RECIPE_ENTRY_POINT)
    return f"{source}\n\n_BUNDLE_ARCHIVE = {bundle_archive!r}\n_BUNDLE_FILES = {bundle_files!r}\n" + _TRANSPORT_RUNNER


def _verify_downloaded_adapter(
    download_dir: Path, plan: JobPlan, downloaded: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, Any]]:
    def verify(root: Path) -> dict[str, Any]:
        return verify_output_manifest(
            root, plan.expected_outputs,
            expected_bundle_digest=plan.bundle_digest, expected_plan_digest=plan.plan_digest,
        )

    raw_archive = downloaded.get("adapter_zip_path")
    if not raw_archive:
        return dict(downloaded), verify(download_dir)

    archive_path = Path(raw_archive)
    if archive_path.parent != download_dir:
        raise StudioError("DF618", "Adapter archive must be in the run download directory")
    installed = download_dir / "adapter"
    try:
        with tempfile.TemporaryDirectory(prefix=".adapter-", dir=download_dir) as temporary:
            root = Path(temporary)
            with open_artifact_file(archive_path) as source:
                # Bound the central directory before ZipFile allocates its index.
                central = zipfile._EndRecData(source)
                if not central or not 0 <= central[zipfile._ECD_SIZE] <= 4 * 1024**2:
                    raise ValueError("Invalid or oversized adapter archive directory")
                with zipfile.ZipFile(source) as archive:
                    names = set()
                    for member in safe_zip_members(archive):
                        if member.is_dir():
                            continue
                        relative = external_relative_path(member.filename)
                        names.add(relative.as_posix())
                        target = root.joinpath(*relative.parts)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(member) as data, target.open("xb") as output:
                            shutil.copyfileobj(data, output)
            verified = verify(root)
            if names != {plan.expected_outputs.manifest_filename, *verified["verified_files"]}:
                raise ValueError("Adapter archive contains files outside the verified manifest")
            root.replace(installed)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        raise StudioError("DF618", f"Invalid downloaded adapter archive: {exc}") from exc
    return {**downloaded, "adapter_dir": str(installed)}, verified


def _probe_installed_training_packages() -> dict[str, str | None]:
    packages: dict[str, str | None] = {}
    for name in ("torch", "transformers", "peft", "trl", "accelerate", "bitsandbytes", "unsloth", "faster_whisper"):
        packages[name] = None
        spec = None
        with contextlib.suppress(Exception):
            spec = importlib.util.find_spec(name)
        if spec is None:
            continue
        # Importable modules can lack distribution metadata.
        packages[name] = "present"
        with contextlib.suppress(Exception):
            packages[name] = importlib.metadata.version(name)
    return packages


def vlm_finetune_launch_pro(
    service: StudioService,
    *,
    bundle_id: str,
    base_model: str,
    output_name: str | None = None,
    epochs: int = 1,
    lora_r: int = 16,
    lora_alpha: int | None = None,
    learning_rate: float = 2e-4,
    batch_size: int = 1,
    max_seq_length: int = 2048,
    min_pixels: int = 256 * 28 * 28,
    max_pixels: int = 1024 * 28 * 28,
    load_in_4bit: bool = False,
    model_revision: str = "",
    require_pinned_revision: bool = False,
    execution_mode: ExecutionMode | None = None,
    runtime_spec: str | None = None,
    allow_unsloth_lgpl: bool = False,
    async_mode: bool = False,
    pro_config: ProTrainingConfig | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile and launch a verified VLM bundle with optional Pro settings."""
    return _launch_multimodal_training(
        service,
        bundle_id=bundle_id,
        modality="vlm",
        task="vlm_sft",
        model_family="vlm",
        run_prefix="vlm",
        artifact_suffix="vlm_sft",
        execution_mode=execution_mode,
        runtime_spec=runtime_spec,
        async_mode=async_mode,
        allow_unsloth_lgpl=allow_unsloth_lgpl,
        options={
            "base_model": base_model,
            "output_name": output_name,
            "epochs": epochs,
            "lora_r": lora_r,
            "lora_alpha": lora_r if lora_alpha is None else lora_alpha,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "max_seq_length": max_seq_length,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "load_in_4bit": bool(load_in_4bit),
            "model_revision": model_revision,
            "require_pinned_revision": require_pinned_revision,
            "pro_config": parse_pro_training_config(pro_config),
        },
    )


def whisper_finetune_launch(
    service: StudioService,
    *,
    bundle_id: str,
    base_model: str,
    output_name: str | None = None,
    epochs: int = 1,
    lora_r: int = 16,
    lora_alpha: int | None = None,
    learning_rate: float = 2e-4,
    batch_size: int = 1,
    language: str | None = None,
    task: Literal["transcribe", "translate"] = "transcribe",
    max_duration_ms: int = DEFAULT_WHISPER_MAX_DURATION_MS,
    load_in_4bit: bool = False,
    model_revision: str = "",
    require_pinned_revision: bool = False,
    execution_mode: ExecutionMode | None = None,
    runtime_spec: str | None = None,
    async_mode: bool = True,
    pro_config: ProTrainingConfig | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile and launch Whisper LoRA on a CUDA runtime."""
    return _launch_multimodal_training(
        service,
        bundle_id=bundle_id,
        modality="audio_stt",
        task="audio_whisper_lora",
        model_family="whisper",
        run_prefix="whisper",
        artifact_suffix="whisper_lora",
        execution_mode=execution_mode,
        runtime_spec=runtime_spec,
        async_mode=async_mode,
        options={
            "base_model": base_model,
            "output_name": output_name,
            "epochs": epochs,
            "lora_r": lora_r,
            "lora_alpha": lora_r if lora_alpha is None else lora_alpha,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "language": language,
            "whisper_task": task,
            "max_duration_ms": max_duration_ms,
            "load_in_4bit": load_in_4bit,
            "model_revision": model_revision,
            "require_pinned_revision": require_pinned_revision,
            "pro_config": parse_pro_training_config(pro_config),
        },
    )


def _plan_metadata(plan: JobPlan) -> dict[str, str]:
    metadata = {"plan_digest": plan.plan_digest}
    if "effective_settings_digest" in plan.options:
        metadata["effective_settings_digest"] = plan.options["effective_settings_digest"]
    return metadata


def _launch_multimodal_training(
    service: StudioService,
    *,
    bundle_id: str,
    modality: str,
    task: str,
    model_family: str,
    run_prefix: str,
    artifact_suffix: str,
    execution_mode: ExecutionMode | None,
    runtime_spec: str | None,
    async_mode: bool,
    options: Mapping[str, Any],
    allow_unsloth_lgpl: bool = False,
) -> dict[str, Any]:
    from .service import (
        _ACTIVE_RUN_HANDLES,
        _ACTIVE_RUN_LOCK,
        _sanitize_studio_error,
        stage_bundle_over_ssh,
    )

    cfg = service.get_config()
    resolved_mode = execution_mode or cfg.execution_mode
    if resolved_mode == "local_mlx" and modality == "audio_stt":
        raise StudioError("DF618", "Whisper LoRA is CUDA Preview only and unsupported on MLX.")
    if resolved_mode not in VALID_EXECUTION_MODES:
        raise StudioError(
            "DF618",
            "execution_mode must be colab_api, notebook_fallback, local, local_mlx, or ssh_remote",
        )
    service.recipe_registry.resolve(task=task, model_family=model_family, execution_mode=resolved_mode)

    resolved_spec = service._runtime_spec_for_mode(resolved_mode, cfg, runtime_spec)
    for field_name, field_value in (("runtime_spec", resolved_spec), *options.items()):
        if isinstance(field_value, str):
            try:
                field_value.encode("utf-8")
            except UnicodeError as exc:
                raise StudioError("DF618", f"{field_name} must contain valid Unicode") from exc
    is_local_mode = resolved_mode == "local"
    is_ssh_mode = resolved_mode == "ssh_remote"
    capabilities = RecipeCapabilities(
        execution_mode=resolved_mode,
        allow_unsloth_lgpl=allow_unsloth_lgpl is True,
        packages=_probe_installed_training_packages() if is_local_mode else {},
        allow_network=modality == "audio_stt" and resolved_mode in {"colab_api", "notebook_fallback"},
    )
    now = utc_now_iso()
    run_id = f"{run_prefix}-{uuid4().hex}"
    nb_path = service.notebooks_dir / f"{run_id}_{artifact_suffix}.ipynb"
    script_path = service.scripts_dir / f"{run_id}_{artifact_suffix}.py"
    download_dir = service.studio_dir / "adapters" / run_id
    base_options = {
        **options,
        "output_name": options["output_name"] or run_id,
    }

    def _compile(*, notebook_destination: Path | None = None, **overrides: Any) -> JobPlan:
        return service.recipe_registry.compile(
            task=task,
            model_family=model_family,
            bundle=manifest,
            capabilities=capabilities,
            options={**base_options, **overrides},
            notebook_destination=notebook_destination,
        )

    with MultimodalBundleStore.for_workspace(service.workspace) as store:
        manifest = store.load_bundle(bundle_id)
        store.verify_bundle(bundle_id)
        if manifest.modality != modality:
            label = "VLM" if modality == "vlm" else "Whisper"
            raise StudioError("DF618", f"{label} launch requires modality={modality!r}, got {manifest.modality!r}")
        job_plan = _compile(notebook_destination=nb_path, bundle_store=store)
    if "lineage_roots" in job_plan.options:
        base_options["lineage_roots"] = job_plan.options["lineage_roots"]

    _, token = service._resolve_execution(resolved_mode)
    atomic_write_text(script_path, job_plan.script_text)

    artifacts = {"notebook_path": str(nb_path), "script_path": str(script_path)}
    active_plan = job_plan
    summary_keys = (
        "epochs", "lora_r", "lora_alpha", "learning_rate", "batch_size", "max_seq_length",
        "min_pixels", "max_pixels", "load_in_4bit", "load_in_8bit", "language", "max_duration_ms",
        "pro_config", "model_revision", "revision_pinned", "pinning_policy",
    )
    base_cfg_summary = {
        **{key: job_plan.options[key] for key in summary_keys if key in job_plan.options},
        "task": job_plan.task,
        "bundle_id": manifest.bundle_id,
        "bundle_digest": manifest.bundle_digest,
        "sample_count": sum(manifest.split_counts.values()),
        "recipe_id": job_plan.recipe_id,
        "recipe_version": job_plan.recipe_version,
    }
    if modality == "vlm":
        base_cfg_summary["allow_unsloth_lgpl"] = capabilities.allow_unsloth_lgpl
    else:
        base_cfg_summary["whisper_task"] = job_plan.options["task"]

    def _response(run: StudioRunRecord, plan: JobPlan, *, requires_oauth: bool = False) -> dict[str, Any]:
        return {
            "run": run.to_dict(),
            "bundle": manifest.to_dict(),
            **_plan_metadata(plan),
            "requires_oauth_for_live_api": requires_oauth,
        }

    def _make_record(
        cur_status: str,
        *,
        events: tuple[dict[str, Any], ...] = (),
        extra_artifacts: Mapping[str, str] | None = None,
        error: str | None = None,
        actual_runtime_spec: str | None = None,
        gpu_auto_shutdown: bool = False,
        local_compute: bool = False,
        ssh_remote: bool = False,
        verified_output: Mapping[str, Any] | None = None,
    ) -> StudioRunRecord:
        events = tuple(_redact_colab_output(bounded_telemetry_events(events)))
        merged_artifacts = dict(artifacts)
        if extra_artifacts:
            merged_artifacts.update(extra_artifacts)
        merged_summary = dict(base_cfg_summary)
        merged_summary.update(_plan_metadata(active_plan))
        if verified_output is not None:
            merged_summary["verified_output_manifest"] = dict(verified_output)
        final_runtime_spec = resolved_spec
        if local_compute:
            merged_summary["local_compute"] = True
            merged_summary["gpu_auto_shutdown"] = False
            if actual_runtime_spec:
                final_runtime_spec = actual_runtime_spec
        elif ssh_remote:
            merged_summary["ssh_remote"] = True
            merged_summary["gpu_auto_shutdown"] = False
            if actual_runtime_spec:
                final_runtime_spec = actual_runtime_spec
        else:
            if actual_runtime_spec and actual_runtime_spec != resolved_spec:
                final_runtime_spec = actual_runtime_spec
                merged_summary["requested_runtime_spec"] = resolved_spec
            if gpu_auto_shutdown:
                merged_summary["gpu_auto_shutdown"] = True
        completed_ev = next(
            (
                ev
                for ev in reversed(events)
                if isinstance(ev, Mapping) and ev.get("stage") == "training_completed"
            ),
            {},
        )
        if "train_loss" in completed_ev:
            merged_summary["train_loss"] = completed_ev["train_loss"]
        if "train_rows" in completed_ev:
            merged_summary["train_rows"] = completed_ev["train_rows"]
        rec = StudioRunRecord(
            run_id=run_id,
            kind="finetune",
            status=cur_status,
            execution_mode=resolved_mode,
            base_model=str(base_options["base_model"]),
            runtime_spec=final_runtime_spec,
            created_at=now,
            updated_at=utc_now_iso(),
            config_summary=merged_summary,
            artifacts=merged_artifacts,
            events=events,
            error=error,
        )
        service._save_run(rec)
        return rec

    can_execute_live = (
        (resolved_mode == "colab_api" and bool(token))
        or resolved_mode == "local"
        or is_ssh_mode
    )
    if can_execute_live:
        live_lock = threading.Lock()

        def _execute_live(
            on_stage_cb: Callable[[str], None] | None = None,
            on_event_cb: Callable[[dict[str, Any]], None] | None = None,
            cancel_event: threading.Event | None = None,
            on_process_start: Callable[[Any], None] | None = None,
        ) -> dict[str, Any]:
            nonlocal active_plan
            callbacks = {
                "on_stage": on_stage_cb,
                "on_event": on_event_cb,
                "cancel_event": cancel_event,
                "on_process_start": on_process_start,
            }
            if is_ssh_mode:
                if on_stage_cb is not None:
                    on_stage_cb("uploading_dataset")
                with MultimodalBundleStore.for_workspace(service.workspace) as live_store:
                    transfer = stage_bundle_over_ssh(
                        cfg.ssh_host,
                        vault=service.secret_vault,
                        bundle_store=live_store,
                        bundle_id=manifest.bundle_id,
                        cancel_event=cancel_event,
                    )
                active_plan = _compile(bundle_root=transfer.published_location)
                atomic_write_text(script_path, active_plan.script_text)
                return service._launch_compute(
                    mode=resolved_mode,
                    uploads=(),
                    script=_script_with_transport(active_plan.script_text),
                    job_tag=run_id,
                    download_dir=download_dir,
                    allow_network=active_plan.allow_network,
                    **callbacks,
                )

            view_parent = Path(tempfile.mkdtemp(prefix=f"dataforge-{run_prefix}-view-"))
            view_dir = view_parent / manifest.bundle_id
            try:
                with MultimodalBundleStore.for_workspace(service.workspace) as live_store:
                    mounted = live_store.materialize_readonly_view(manifest.bundle_id, view_dir)
                    if is_local_mode:
                        active_plan = _compile(readonly_view_dir=mounted, bundle_store=live_store)
                if is_local_mode:
                    atomic_write_text(script_path, active_plan.script_text)
                    return service._launch_compute(
                        mode=resolved_mode,
                        uploads=(),
                        script=_script_with_transport(active_plan.script_text),
                        job_tag=run_id,
                        download_dir=download_dir,
                        readonly_mount_dirs=active_plan.readonly_mount_dirs,
                        bundle_manifest_path=mounted / "manifest.json",
                        allow_network=active_plan.allow_network,
                        **callbacks,
                    )
                relative_paths = ("manifest.json", *(entry.rel_path for entry in (*manifest.shards, *manifest.assets)))
                script = active_plan.script_text
                if script.rstrip().endswith(_RECIPE_ENTRY_POINT):
                    # Jupyter Contents can upload to its root without precreating bundle subdirectories.
                    archive = view_parent / f"{run_id}-bundle.zip"
                    with zipfile.ZipFile(archive, "x") as bundle_zip:
                        for path in relative_paths:
                            bundle_zip.write(mounted / path, path)
                    uploads = [(archive.name, archive)]
                    script = _script_with_transport(script, bundle_archive=archive.name, bundle_files=relative_paths)
                else:
                    remote_root = f"bundles/{manifest.bundle_id}"
                    uploads = [(f"{remote_root}/{path}", mounted / path) for path in relative_paths]
                return service._launch_compute(
                    mode=resolved_mode,
                    token=token,
                    spec_id=resolved_spec,
                    uploads=uploads,
                    script=script,
                    job_tag=run_id,
                    download_dir=download_dir,
                    allow_gpu_fallback=cfg.allow_gpu_fallback,
                    colab_gpu_fallback_order=cfg.colab_gpu_fallback_order,
                    allow_network=active_plan.allow_network,
                    **callbacks,
                )
            finally:
                cleanup_readonly_view(view_dir)
                shutil.rmtree(view_parent, ignore_errors=True)

        def _complete_run(result: dict[str, Any], events: list[dict[str, Any]]) -> StudioRunRecord:
            downloaded = result.get("downloaded_artifacts")
            artifacts, verified_output = _verify_downloaded_adapter(
                download_dir, active_plan, downloaded if isinstance(downloaded, Mapping) else {},
            )
            return _make_record(
                "completed",
                events=tuple(result.get("events") or events),
                extra_artifacts=artifacts,
                actual_runtime_spec=str(result.get("resolved_runtime_spec") or resolved_spec),
                gpu_auto_shutdown=bool(result.get("gpu_auto_shutdown")),
                local_compute=bool(result.get("local_compute") or is_local_mode),
                ssh_remote=bool(result.get("ssh_remote") or is_ssh_mode),
                verified_output=verified_output,
            )

        if async_mode:
            live_events: list[dict[str, Any]] = []
            initial_stage = "running_training" if (is_local_mode or is_ssh_mode) else "allocating_gpu"
            stage_state = {"status": initial_stage}
            run_key = (str(service.workspace.resolve()), run_id)
            cancel_event = threading.Event()
            handle = ComputeRunHandle(
                run_id=run_id,
                backend_name=resolved_mode,
                cancel_event=cancel_event,
            )
            initial_run = _make_record(
                initial_stage,
                local_compute=is_local_mode,
                ssh_remote=is_ssh_mode,
            )

            def _on_process_start(proc: Any) -> None:
                terminate_now = False
                with _ACTIVE_RUN_LOCK:
                    handle.proc = proc
                    if cancel_event.is_set():
                        terminate_now = True
                if terminate_now:
                    terminate_local_process_tree(proc)

            def _is_cancelled() -> bool:
                if cancel_event.is_set():
                    return True
                with contextlib.suppress(StudioError, OSError, json.JSONDecodeError):
                    if service._load_run(run_id).status == "cancelled":
                        cancel_event.set()
                        return True
                return False

            def _on_stage(stage: str) -> None:
                with live_lock:
                    if _is_cancelled():
                        return
                    stage_state["status"] = stage
                    _make_record(
                        stage,
                        events=tuple(live_events),
                        local_compute=is_local_mode,
                        ssh_remote=is_ssh_mode,
                    )

            def _on_event(ev: dict[str, Any]) -> None:
                with live_lock:
                    if _is_cancelled():
                        return
                    append_telemetry_event(live_events, ev)
                    _make_record(
                        stage_state["status"],
                        events=tuple(live_events),
                        local_compute=is_local_mode,
                        ssh_remote=is_ssh_mode,
                    )

            def _save_cancelled() -> None:
                cancelled_events = list(live_events)
                if not cancelled_events or cancelled_events[-1].get("stage") != "cancelled":
                    append_telemetry_event(cancelled_events, {"stage": "cancelled", "message": "Cancelled by user"})
                _make_record(
                    "cancelled",
                    events=tuple(cancelled_events),
                    local_compute=is_local_mode,
                    ssh_remote=is_ssh_mode,
                )

            def _worker() -> None:
                try:
                    remote_res = _execute_live(
                        on_stage_cb=_on_stage,
                        on_event_cb=_on_event,
                        cancel_event=cancel_event,
                        on_process_start=_on_process_start,
                    )
                    with live_lock:
                        if _is_cancelled():
                            _save_cancelled()
                            return
                        _complete_run(remote_res, live_events)
                except StudioRunCancelled:
                    with live_lock:
                        _save_cancelled()
                except Exception as exc:  # noqa: BLE001 - fail closed into run record.
                    with live_lock:
                        if _is_cancelled():
                            _save_cancelled()
                            return
                        _make_record(
                            "failed",
                            events=tuple(live_events),
                            error=_sanitize_studio_error(redact_colab_sensitive_text(str(exc))),
                            local_compute=is_local_mode,
                            ssh_remote=is_ssh_mode,
                        )
                finally:
                    with _ACTIVE_RUN_LOCK:
                        _ACTIVE_RUN_HANDLES.pop(run_key, None)

            worker = threading.Thread(
                target=_worker,
                name=f"dataforge-studio-{run_id}",
                daemon=False,
            )
            handle.worker = worker
            with _ACTIVE_RUN_LOCK:
                _ACTIVE_RUN_HANDLES[run_key] = handle
                try:
                    worker.start()
                except RuntimeError:
                    _ACTIVE_RUN_HANDLES.pop(run_key, None)
                    _make_record("failed", error="Studio worker could not start")
                    raise StudioError("DF099", "Studio worker could not start") from None
            return _response(initial_run, job_plan)

        sync_events: list[dict[str, Any]] = []

        def _on_sync_event(event: dict[str, Any]) -> None:
            with live_lock:
                append_telemetry_event(sync_events, event)

        try:
            remote_res = _execute_live(on_event_cb=_on_sync_event)
            with live_lock:
                run = _complete_run(remote_res, sync_events)
        except Exception as exc:
            with live_lock:
                _make_record(
                    "failed",
                    events=tuple(sync_events),
                    error=_sanitize_studio_error(redact_colab_sensitive_text(str(exc))),
                    local_compute=is_local_mode,
                    ssh_remote=is_ssh_mode,
                )
            raise
        return _response(run, active_plan)

    requires_oauth = resolved_mode == "colab_api" and not token
    run = _make_record("ready_for_colab_notebook")
    return _response(run, active_plan, requires_oauth=requires_oauth)

