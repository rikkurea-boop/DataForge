"""Studio orchestration for text training, VRAM estimates, and portable presets."""

from __future__ import annotations

import base64
import contextlib
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from dataforge_workbench.desktop.data_pages import DesktopDataError

from .finetune import (
    _SEQ2SEQ_PACKAGES,
    _UNSLOTH_PACKAGES,
    FinetuneJobConfig,
    _notebook_upload_cell,
    build_ipynb_notebook,
    is_seq2seq_translation_model,
    normalize_text_training_settings,
    render_unsloth_training_script,
    safe_export_slug,
    write_unsloth_notebook,
)
from .finetune_templates import _packages_with_text_quantization
from .models import (
    StudioError,
    atomic_write_text,
    normalize_colab_fallback_order,
    require_text,
)
from .pairs import export_unsloth_sft_jsonl
from .preflight import estimate_training_vram
from .recipe_io import (
    dumps_training_preset,
    export_training_preset,
    parse_training_preset_json,
)
from .recipes import JobPlan, OutputManifestSpec, RecipeCapabilities, verify_output_manifest
from .training_config import ProTrainingConfig, parse_pro_training_config

if TYPE_CHECKING:
    from .service import StudioService


def _require_utf8(value: str, label: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeError as exc:
        raise StudioError("DF618", f"{label} must contain valid Unicode") from exc
    return value


def service_estimate_vram(
    service: StudioService, *, pro_config: ProTrainingConfig | Mapping[str, Any] | None = None, **kwargs: Any,
) -> dict[str, Any]:
    return estimate_training_vram(pro_config=parse_pro_training_config(pro_config), **kwargs)


def service_export_training_preset(
    service: StudioService, *, pro_config: ProTrainingConfig | Mapping[str, Any] | None = None, **kwargs: Any,
) -> dict[str, Any]:
    config = parse_pro_training_config(pro_config)
    return {
        "preset": export_training_preset(config, **kwargs),
        "preset_json": dumps_training_preset(config, **kwargs),
    }


def service_import_training_preset(
    service: StudioService, *, preset_json: str | Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(preset_json, Mapping):
        try:
            preset_json = json.dumps(dict(preset_json), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError, RecursionError) as exc:
            raise StudioError("DF618", "Training preset must be valid JSON") from exc
    preset = parse_training_preset_json(preset_json)
    return {**preset, "pro_config": preset["pro_config"].to_canonical_dict()}


def effective_settings_metadata(settings: Mapping[str, Any]) -> dict[str, str]:
    digest = settings.get("effective_settings_digest")
    return {"effective_settings_digest": digest} if digest else {}


def compile_text_training(
    service: StudioService,
    *,
    task: str,
    model_family: str,
    bundle: FinetuneJobConfig,
    capabilities: RecipeCapabilities,
    dataset_digest: str,
    notebook_destination: Path,
) -> JobPlan:
    dataset_source_path = bundle.sft_jsonl_path
    effective = normalize_text_training_settings(
        bundle, execution_mode=capabilities.execution_mode, dataset_source_path=dataset_source_path,
    )
    return service.recipe_registry.compile(
        task=task,
        model_family=model_family,
        bundle=bundle,
        capabilities=capabilities,
        options={
            "dataset_digest": dataset_digest,
            **effective_settings_metadata(effective),
        },
        notebook_destination=notebook_destination,
        script_renderer=partial(render_unsloth_training_script, dataset_source_path=dataset_source_path),
        notebook_writer=partial(write_unsloth_notebook, dataset_source_path=dataset_source_path),
    )


def service_export_colab_notebook(
    service: StudioService,
    *,
    base_model: str,
    manifest_artifact_id: str = "",
    epochs: str = "1",
    lora_r: str = "16",
    learning_rate: str = "0.0002",
    runtime_spec: str = "",
    vaccine_vector_id: str = "",
    lisa_layers: str = "",
    scratchpad_code: str = "",
    training_objective: Literal["sft", "dpo", "orpo"] = "sft",
    beta: float = 0.1,
    preference_source: Literal["pairs", "dataset"] = "pairs",
    pair_trait_filter: str | None = None,
    resume_from_checkpoint: str | None = None,
    colab_gpu_fallback_order: Sequence[str] | None = None,
    pro_config: ProTrainingConfig | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate and save a standalone nbformat 4.5 Colab notebook for Studio fine-tuning."""
    pro = parse_pro_training_config(pro_config)
    clean_model = _require_utf8(require_text(base_model, "base_model", max_chars=256), "base_model")
    for label, value in (
        ("manifest_artifact_id", manifest_artifact_id),
        ("epochs", epochs),
        ("lora_r", lora_r),
        ("learning_rate", learning_rate),
        ("vaccine_vector_id", vaccine_vector_id),
        ("lisa_layers", lisa_layers),
        ("scratchpad_code", scratchpad_code),
        ("training_objective", training_objective),
        ("preference_source", preference_source),
        ("pair_trait_filter", pair_trait_filter),
        ("resume_from_checkpoint", resume_from_checkpoint),
    ):
        if isinstance(value, str):
            _require_utf8(value, label)
    cfg = service.get_config()
    resolved_spec = _require_utf8((runtime_spec or "").strip() or cfg.default_spec, "runtime_spec")
    resolved_order = (
        cfg.colab_gpu_fallback_order if colab_gpu_fallback_order is None
        else normalize_colab_fallback_order(colab_gpu_fallback_order)
    )
    try:
        epochs_i = int((epochs or "1").strip() or "1")
        lora_r_i = int((lora_r or "16").strip() or "16")
        lr_f = float((learning_rate or "0.0002").strip() or "0.0002")
        lisa_i = int((lisa_layers or "0").strip() or "0")
    except ValueError:
        raise StudioError("DF618", "epochs, lora_r, learning_rate, and lisa_layers must be numeric") from None
    if epochs_i < 1 or lora_r_i < 1 or not math.isfinite(lr_f) or lr_f <= 0 or lisa_i < 0:
        raise StudioError("DF618", "Notebook hyperparameters are out of valid range")

    slug = safe_export_slug(clean_model.split("/")[-1], fallback="dataforge_colab")
    is_preference = training_objective in {"dpo", "orpo"}
    dataset_name = "preference_dataset.jsonl" if is_preference else "sft_dataset.jsonl"
    ft_cfg = FinetuneJobConfig(
        base_model=clean_model,
        sft_jsonl_path=dataset_name,
        output_name=slug,
        epochs=epochs_i,
        lora_r=lora_r_i,
        learning_rate=lr_f,
        runtime_spec=resolved_spec,
        lisa_layers=lisa_i,
        training_objective=training_objective,
        beta=beta,
        preference_source=preference_source,
        pair_trait_filter=pair_trait_filter,
        resume_from_checkpoint=resume_from_checkpoint,
        colab_gpu_fallback_order=resolved_order,
        pro_config=pro,
    )
    _require_utf8(ft_cfg.src_lang, "src_lang")
    _require_utf8(ft_cfg.tgt_lang, "tgt_lang")
    dataset_source_path = None
    if not is_preference and manifest_artifact_id.strip():
        with contextlib.suppress(StudioError, DesktopDataError):
            bundle = export_unsloth_sft_jsonl(
                service.workspace,
                manifest_artifact_id=manifest_artifact_id.strip(),
            )
            dataset_source_path = bundle.sft_jsonl_path
            dataset_name = Path(dataset_source_path).name

    vaccine_path: str | None = None
    if vaccine_vector_id.strip():
        vaccine_path = service._load_vector(vaccine_vector_id.strip()).vector_path
        with service._open_finetune_artifact(vaccine_path, "vaccine vector"):
            pass
    is_seq2seq = is_seq2seq_translation_model(clean_model)
    pip_pkgs = " ".join(_packages_with_text_quantization(
        _SEQ2SEQ_PACKAGES if is_seq2seq else (*_UNSLOTH_PACKAGES, "safetensors"),
        pro.to_canonical_dict(),
    ))
    cells: list[tuple[str, str]] = [
        (
            "markdown",
            (
                f"# DataForge Studio: Colab Fine-Tune (`{slug}`)\n\n"
                f"- **Base model:** `{clean_model}`\n"
                f"- **Target runtime:** `{resolved_spec}` | **Epochs:** `{epochs_i}` | **LoRA r:** `{lora_r_i}` | **LR:** `{lr_f}`"
            ),
        ),
        (
            "code",
            f"!nvidia-smi\n%pip install -q {pip_pkgs}\n",
        ),
    ]
    dataset_metadata: dict[str, Any] = {}
    if is_preference:
        report = service._export_finetune_preferences(
            ft_cfg, manifest_artifact_id=manifest_artifact_id, output_name=slug,
        )
        dataset_source_path = report["path"]
        inline_limit = 256 * 1024
        with service._open_finetune_artifact(report["path"], "exported preference dataset") as dataset:
            inline = os.fstat(dataset.fileno()).st_size <= inline_limit
            data = dataset.read(inline_limit + 1) if inline else b""
        inline = inline and len(data) <= inline_limit
        if inline:
            # Base64 keeps JSON escaping from expanding the IPC response beyond its frame limit.
            encoded = base64.b64encode(data).decode("ascii")
            dataset_cell = (
                "from base64 import b64decode\n"
                "from pathlib import Path\n"
                f"Path({dataset_name!r}).write_bytes(b64decode({encoded!r}))\n"
            )
        else:
            dataset_name = Path(report["path"]).name
            dataset_cell = _notebook_upload_cell(dataset_name)
        dataset_metadata = {"dataset_inlined": inline, "preference_dataset_path": report["path"]}
        cells.append(("code", dataset_cell))
    if vaccine_path:
        cells.append(("code", _notebook_upload_cell(Path(vaccine_path).name)))
    ft_cfg = replace(ft_cfg, sft_jsonl_path=dataset_name, vaccine_vector_path=vaccine_path)
    if dataset_source_path is None and pro.to_canonical_dict():
        raise StudioError("DF618", "Pro notebook export requires a readable training dataset")
    effective = normalize_text_training_settings(ft_cfg, dataset_source_path=dataset_source_path)
    script_text = render_unsloth_training_script(
        ft_cfg, remote_dataset_path=dataset_name, dataset_source_path=dataset_source_path,
    )
    cells.append(("code", script_text))
    if scratchpad_code.strip():
        cells.append(("code", scratchpad_code.rstrip() + "\n"))

    filename = _require_utf8(f"{slug}_colab.ipynb", "notebook_name")
    notebook = build_ipynb_notebook(filename, cells)
    notebook_json = _require_utf8(json.dumps(notebook, indent=2, ensure_ascii=False) + "\n", "notebook_json")
    service.notebooks_dir.mkdir(parents=True, exist_ok=True)
    dest = service.notebooks_dir / filename
    atomic_write_text(dest, notebook_json)
    return {
        "filename": filename,
        "relative_path": f"studio/notebooks/{filename}",
        "cell_count": len(cells),
        "notebook_json": notebook_json,
        **dataset_metadata,
        **effective_settings_metadata(effective),
    }


def verify_rslora_training_output(
    output_dir: str | Path,
    *,
    expected_bundle_digest: str | None = None,
    expected_plan_digest: str | None = None,
    adapter_loader: Callable[[Path], Any] | None = None,
    processor_loader: Callable[[Path], Any] | None = None,
    smoke_runner: Callable[[Any, Any], Any] | None = None,
    holdout_evaluator: Callable[[Path], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify an rsLoRA output directory fail-closed without fabricating reload/inference/holdout status."""
    root = Path(output_dir)
    spec = OutputManifestSpec(required_files=("adapter_config.json", "adapter_model.safetensors"))
    summary = verify_output_manifest(
        root,
        spec,
        expected_bundle_digest=expected_bundle_digest,
        expected_plan_digest=expected_plan_digest,
        require_acceptance_reload=True,
        adapter_loader=adapter_loader,
        processor_loader=processor_loader,
        smoke_runner=smoke_runner,
    )
    steps = summary.get("steps_completed")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise StudioError(
            "DF618",
            f"rsLoRA output manifest must record integer steps_completed >= 1, got {steps!r}",
        )
    cfg_path = root / "adapter_config.json"
    try:
        adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise StudioError("DF618", f"Unreadable adapter_config.json: {exc}") from exc
    if not isinstance(adapter_cfg, Mapping) or adapter_cfg.get("use_rslora") is not True:
        raise StudioError("DF618", "rsLoRA adapter_config.json must record use_rslora=true")
    if adapter_cfg.get("use_dora", False) is not False:
        raise StudioError("DF618", "rsLoRA adapter_config.json must not enable use_dora")

    if holdout_evaluator is None:
        holdout_eval: dict[str, Any] = dict(summary.get("holdout_eval") or {"status": "not_checked", "sample_count": 0})
    else:
        raw_holdout = holdout_evaluator(root)
        if not isinstance(raw_holdout, Mapping):
            raise StudioError("DF618", "holdout_evaluator must return a mapping")
        holdout_eval = dict(raw_holdout)
    summary["holdout_eval"] = holdout_eval
    summary["holdout_status"] = str(holdout_eval.get("status") or "not_checked")
    summary["use_rslora"] = True
    return summary
