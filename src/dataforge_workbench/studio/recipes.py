"""Declarative training recipe compiler and verified output-manifest contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from dataforge_workbench.security.paths import (
    contained_destination,
    destination_key,
    external_relative_path,
    open_artifact_file,
)
from dataforge_workbench.state.repository import canonical_json

from .finetune import (
    FinetuneJobConfig,
    render_unsloth_training_script,
    write_unsloth_notebook,
)
from .models import (
    ExecutionMode,
    StudioError,
    _workspace_dir,
)
from .recipes_vlm import TrlVlmSftRecipe

if TYPE_CHECKING:
    from .recipes_whisper import WhisperLoraRecipe

RecipeTask = Literal[
    "text_sft", "text_dpo", "text_orpo", "text_seq2seq", "vlm_sft",
    "audio_stt_sft", "audio_whisper_lora",
    "text_dora_rslora", "text_kto_simpo", "text_cpt", "text_grpo",
    "embedding_contrastive", "audio_tts_style_adapt",
    "image_diffusion_lora", "video_qa_lora", "video_motion_lora",
]
_STREAM_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class RecipeCapabilities:
    """Target runtime capability and policy snapshot consumed during recipe compilation."""

    execution_mode: ExecutionMode
    has_cuda: bool = False
    has_mps: bool = False
    has_mlx: bool = False
    packages: Mapping[str, str | None] = field(default_factory=dict)
    allow_unsloth_lgpl: bool = False
    allow_network: bool = False


@dataclass(frozen=True)
class OutputManifestSpec:
    """Required and optional files verified inside a completed run's output_manifest.json."""

    required_files: tuple[str, ...]
    optional_files: tuple[str, ...] = ()
    manifest_filename: str = "output_manifest.json"


@dataclass(frozen=True)
class JobPlan:
    """Self-contained execution plan produced by a ``TrainingRecipe``."""

    recipe_id: str
    recipe_version: str
    task: RecipeTask
    model_family: str
    bundle_id: str | None
    bundle_digest: str
    model_revision: str
    options: Mapping[str, Any]
    script_text: str
    notebook_dict: dict[str, Any] | None
    uploads: tuple[tuple[str, bytes | Path], ...]
    readonly_mount_dirs: tuple[Path, ...]
    expected_outputs: OutputManifestSpec
    environment_lock: Mapping[str, str | None]
    allow_network: bool
    plan_digest: str


def compute_plan_digest(
    *,
    dataset_digest: str,
    recipe_id: str,
    recipe_version: str,
    model_revision: str,
    options: Mapping[str, Any],
) -> str:
    """Compute a deterministic SHA-256 digest for a compiled recipe invocation."""
    encoded = canonical_json(
        {
            "dataset_digest": str(dataset_digest),
            "recipe_id": str(recipe_id),
            "recipe_version": str(recipe_version),
            "model_revision": str(model_revision),
            "options": dict(options),
        }
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _stream_sha256_file(path: Path) -> tuple[str, int]:
    hasher = hashlib.sha256()
    total = 0
    with open_artifact_file(path) as handle:
        while chunk := handle.read(_STREAM_CHUNK_BYTES):
            hasher.update(chunk)
            total += len(chunk)
    return f"sha256:{hasher.hexdigest()}", total


def verify_output_manifest(
    output_dir: str | Path,
    spec: OutputManifestSpec,
    *,
    expected_bundle_digest: str | None = None,
    expected_plan_digest: str | None = None,
    require_acceptance_reload: bool = False,
    adapter_loader: Callable[[Path], Any] | None = None,
    processor_loader: Callable[[Path], Any] | None = None,
    smoke_runner: Callable[[Any, Any], Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed verification of output_manifest.json against expected files and SHA-256 hashes."""
    root = _workspace_dir(output_dir)
    if not root.is_dir():
        raise StudioError("DF618", f"Output directory does not exist: {root}")
    manifest_path = root / spec.manifest_filename
    try:
        with open_artifact_file(manifest_path) as handle:
            manifest = json.load(handle)
    except FileNotFoundError:
        raise StudioError("DF618", f"Missing required output manifest: {spec.manifest_filename}") from None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise StudioError("DF618", f"Unreadable or invalid output manifest: {exc}") from exc

    if not isinstance(manifest, Mapping):
        raise StudioError("DF618", "Output manifest root must be a JSON object")
    if (
        manifest.get("trained") is False
        or manifest.get("plan_only") is True
        or manifest.get("stage") == "plan_only"
        or manifest.get("verification_status") in {"plan_only", "planned", "not_executed"}
    ):
        raise StudioError(
            "DF618",
            "Output manifest represents a plan-only run with no verified training completion",
        )
    if "steps_completed" in manifest:
        steps = manifest["steps_completed"]
        if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
            raise StudioError(
                "DF618",
                f"Output manifest reports invalid steps_completed={steps!r}; training requires > 0 steps",
            )
    if expected_bundle_digest is not None:
        actual_bundle_digest = str(manifest.get("bundle_digest") or "").strip()
        if actual_bundle_digest != expected_bundle_digest:
            raise StudioError(
                "DF618",
                f"Output manifest bundle_digest mismatch (expected {expected_bundle_digest}, got {actual_bundle_digest!r})",
            )
    if expected_plan_digest is not None:
        actual_plan_digest = str(manifest.get("plan_digest") or "").strip()
        if actual_plan_digest != expected_plan_digest:
            raise StudioError(
                "DF618",
                f"Output manifest plan_digest mismatch (expected {expected_plan_digest}, got {actual_plan_digest!r})",
            )
    raw_files = manifest.get("files")
    if not isinstance(raw_files, Sequence) or isinstance(raw_files, (str, bytes)) or not raw_files:
        raise StudioError("DF618", "Output manifest must contain a non-empty 'files' array")

    verified_by_rel: dict[str, dict[str, Any]] = {}
    seen_keys: set[str] = set()
    for entry in raw_files:
        if not isinstance(entry, Mapping):
            raise StudioError("DF618", "Output manifest file entry must be an object")
        raw_rel = str(entry.get("rel_path") or "")
        try:
            rel = external_relative_path(raw_rel).as_posix()
            norm_key = destination_key(rel)
        except ValueError as exc:
            raise StudioError("DF618", f"Unsafe output manifest path {raw_rel!r}: {exc}") from exc
        if norm_key in seen_keys:
            raise StudioError("DF618", f"Duplicate output manifest path: {rel!r}")
        seen_keys.add(norm_key)

        expected_sha = str(entry.get("sha256") or "").lower()
        if not expected_sha.startswith("sha256:") or len(expected_sha) != 71:
            raise StudioError("DF618", f"Invalid output sha256 digest for {rel!r}")
        expected_size = entry.get("byte_size")
        if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 0:
            raise StudioError("DF618", f"Invalid output byte_size for {rel!r}")

        try:
            target = contained_destination(root, rel)
            actual_sha, actual_size = _stream_sha256_file(target)
        except FileNotFoundError:
            raise StudioError("DF618", f"Output manifest references missing file: {rel}") from None
        except (OSError, ValueError) as exc:
            raise StudioError("DF618", f"Unsafe or unreadable output file {rel}: {exc}") from exc
        if actual_sha != expected_sha or actual_size != expected_size:
            raise StudioError("DF618", f"Output file integrity mismatch for {rel}")
        verified_by_rel[rel] = {"rel_path": rel, "sha256": actual_sha, "byte_size": actual_size}

    for required in spec.required_files:
        norm_req = external_relative_path(required).as_posix()
        if norm_req not in verified_by_rel:
            raise StudioError("DF618", f"Output manifest missing required output file: {norm_req}")

    acceptance_result = None
    if require_acceptance_reload:
        from .training_acceptance import run_training_acceptance_gate

        acceptance_result = run_training_acceptance_gate(
            root,
            require_processor=False,
            adapter_loader=adapter_loader,
            processor_loader=processor_loader,
            smoke_runner=smoke_runner,
        )
        if not acceptance_result.passed:
            raise StudioError(
                "DF618",
                f"Training acceptance reload gate failed: {'; '.join(acceptance_result.errors)}",
            )

    summary: dict[str, Any] = {
        **dict(manifest),
        "verified": True,
        "verified_files": verified_by_rel,
    }
    if acceptance_result is not None:
        summary["acceptance"] = acceptance_result.to_dict()
        summary["structure_status"] = acceptance_result.structure_status
        summary["reload_status"] = acceptance_result.reload_status
        summary["inference_status"] = acceptance_result.inference_status
        summary["reload_verified"] = acceptance_result.reload_status == "verified"
    return summary


@runtime_checkable
class TrainingRecipe(Protocol):
    """Protocol implemented by Studio training recipe compilers."""

    recipe_id: str
    recipe_version: str

    def supports(self, task: str, model_family: str, execution_mode: str) -> bool:
        ...

    def compile(
        self,
        *,
        bundle: Any,
        capabilities: RecipeCapabilities,
        options: Mapping[str, Any],
        notebook_destination: Path | None = None,
        script_renderer: Callable[..., str] | None = None,
        notebook_writer: Callable[..., Path] | None = None,
    ) -> JobPlan:
        ...


class _LegacyTextRecipeBase:
    """Shared compiler wrapper preserving existing CausalLM, Seq2Seq, and MLX text contracts."""

    recipe_id: str
    recipe_version: str = "1.0.0"
    _tasks: frozenset[str]
    _families: frozenset[str]
    _modes: frozenset[str]

    def supports(self, task: str, model_family: str, execution_mode: str) -> bool:
        return (
            task in self._tasks
            and model_family in self._families
            and execution_mode in self._modes
        )

    def compile(
        self,
        *,
        bundle: Any,
        capabilities: RecipeCapabilities,
        options: Mapping[str, Any],
        notebook_destination: Path | None = None,
        script_renderer: Callable[..., str] | None = None,
        notebook_writer: Callable[..., Path] | None = None,
    ) -> JobPlan:
        if not isinstance(bundle, FinetuneJobConfig):
            raise StudioError("DF618", f"{self.recipe_id} requires a FinetuneJobConfig")
        mode = capabilities.execution_mode
        renderer = script_renderer or render_unsloth_training_script
        writer = notebook_writer or write_unsloth_notebook
        script_text = renderer(bundle, execution_mode=mode)
        if notebook_destination is not None:
            writer(bundle, notebook_destination)

        bundle_digest = str(options.get("dataset_digest") or "").strip()
        if not bundle_digest:
            dataset_path_raw = str(bundle.sft_jsonl_path or "").strip()
            if not dataset_path_raw:
                raise StudioError("DF618", "Dataset file path is required to compute dataset digest")
            try:
                bundle_digest, _ = _stream_sha256_file(Path(dataset_path_raw))
            except (OSError, ValueError) as exc:
                raise StudioError(
                    "DF618",
                    f"Dataset file missing or unreadable for digest: {exc}",
                ) from exc
        plan_opts = {
            "base_model": bundle.base_model,
            "epochs": bundle.epochs,
            "lora_r": bundle.lora_r,
            "lora_alpha": bundle.lora_alpha,
            "learning_rate": bundle.learning_rate,
            "training_objective": bundle.training_objective,
            "execution_mode": "cloud_gpu" if mode in {"colab_api", "kaggle_api"} else mode,
        }
        if "effective_settings_digest" in options:
            plan_opts["effective_settings_digest"] = options["effective_settings_digest"]
        return JobPlan(
            recipe_id=self.recipe_id,
            recipe_version=self.recipe_version,
            task=str(options.get("task") or "text_sft"),  # type: ignore[arg-type]
            model_family=str(options.get("model_family") or "causal_lm"),
            bundle_id=str(options["bundle_id"]) if options.get("bundle_id") else None,
            bundle_digest=bundle_digest,
            model_revision=bundle.model_revision,
            options=plan_opts,
            script_text=script_text,
            notebook_dict=None,
            uploads=(),
            readonly_mount_dirs=(),
            expected_outputs=OutputManifestSpec(required_files=("adapter_config.json",)),
            environment_lock=dict(capabilities.packages),
            allow_network=capabilities.allow_network,
            plan_digest=compute_plan_digest(
                dataset_digest=bundle_digest,
                recipe_id=self.recipe_id,
                recipe_version=self.recipe_version,
                model_revision=bundle.model_revision,
                options=plan_opts,
            ),
        )


class TextCausalRecipe(_LegacyTextRecipeBase):
    recipe_id = "text.causal.v1"
    _tasks = frozenset({"text_sft", "text_dpo", "text_orpo"})
    _families = frozenset({"causal_lm"})
    _modes = frozenset({"local", "colab_api", "notebook_fallback", "ssh_remote", "kaggle_api"})


class TextSeq2SeqRecipe(_LegacyTextRecipeBase):
    recipe_id = "text.seq2seq.v1"
    _tasks = frozenset({"text_seq2seq", "text_sft", "text_dpo", "text_orpo"})
    _families = frozenset({"seq2seq"})
    _modes = frozenset({"local", "colab_api", "notebook_fallback", "ssh_remote", "kaggle_api"})


class TextMlxRecipe(_LegacyTextRecipeBase):
    recipe_id = "text.mlx.v1"
    _tasks = frozenset({"text_sft", "text_dpo", "text_orpo", "text_seq2seq"})
    _families = frozenset({"causal_lm", "seq2seq"})
    _modes = frozenset({"local_mlx"})


class RecipeRegistry:
    """Declarative registry mapping (task, model_family, execution_mode) to TrainingRecipe compilers."""

    def __init__(self) -> None:
        self._recipes: list[TrainingRecipe] = []

    def register(self, recipe: TrainingRecipe) -> None:
        recipe_id = str(getattr(recipe, "recipe_id", "") or "").strip()
        if not recipe_id:
            raise StudioError("DF618", "TrainingRecipe must define a non-empty recipe_id")
        self._recipes = [r for r in self._recipes if r.recipe_id != recipe_id]
        self._recipes.append(recipe)

    def resolve(self, task: str, model_family: str, execution_mode: str) -> TrainingRecipe:
        for recipe in self._recipes:
            if recipe.supports(task, model_family, execution_mode):
                return recipe
        if task == "vlm_sft" and execution_mode == "local_mlx":
            raise StudioError(
                "DF618",
                "VLM training on local_mlx is Preview-only; use local (CUDA), ssh_remote, or colab_api with TRL + PEFT.",
            )
        raise StudioError(
            "DF618",
            f"No training recipe supports task={task!r}, model_family={model_family!r}, execution_mode={execution_mode!r}",
        )

    def compile(
        self,
        *,
        task: str,
        model_family: str,
        bundle: Any,
        capabilities: RecipeCapabilities,
        options: Mapping[str, Any] | None = None,
        notebook_destination: Path | None = None,
        script_renderer: Callable[..., str] | None = None,
        notebook_writer: Callable[..., Path] | None = None,
    ) -> JobPlan:
        recipe = self.resolve(task, model_family, capabilities.execution_mode)
        merged_opts = {"task": task, "model_family": model_family, **dict(options or {})}
        return recipe.compile(
            bundle=bundle,
            capabilities=capabilities,
            options=merged_opts,
            notebook_destination=notebook_destination,
            script_renderer=script_renderer,
            notebook_writer=notebook_writer,
        )

    def recipes(self) -> tuple[str, ...]:
        return tuple(recipe.recipe_id for recipe in self._recipes)


def build_default_recipe_registry() -> RecipeRegistry:
    """Construct the default text, vision-language, speech, and v1.4.0 multimodal registry."""
    from .recipes_multimodal import (
        AdvancedTextRecipe,
        EmbeddingContrastiveRecipe,
        ImageDiffusionLoraRecipe,
        TtsStyleAdaptRecipe,
        VideoMotionLoraRecipe,
        VideoVlmLoraRecipe,
    )
    from .recipes_whisper import WhisperLoraRecipe

    registry = RecipeRegistry()
    registry.register(TextCausalRecipe())
    registry.register(TextSeq2SeqRecipe())
    registry.register(TextMlxRecipe())
    registry.register(TrlVlmSftRecipe())
    registry.register(WhisperLoraRecipe())
    registry.register(AdvancedTextRecipe())
    registry.register(EmbeddingContrastiveRecipe())
    registry.register(TtsStyleAdaptRecipe())
    registry.register(ImageDiffusionLoraRecipe())
    registry.register(VideoVlmLoraRecipe())
    registry.register(VideoMotionLoraRecipe())
    return registry


__all__ = [
    "JobPlan",
    "OutputManifestSpec",
    "RecipeCapabilities",
    "RecipeRegistry",
    "RecipeTask",
    "TextCausalRecipe",
    "TextMlxRecipe",
    "TextSeq2SeqRecipe",
    "TrainingRecipe",
    "TrlVlmSftRecipe",
    "WhisperLoraRecipe",
    "build_default_recipe_registry",
    "compute_plan_digest",
    "verify_output_manifest",
]


def __getattr__(name: str) -> Any:
    # The Whisper compiler imports the shared plan and manifest contracts from here.
    if name == "WhisperLoraRecipe":
        from .recipes_whisper import WhisperLoraRecipe

        return WhisperLoraRecipe
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
