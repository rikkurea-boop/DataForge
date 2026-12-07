"""Compile standalone CUDA Preview plans for Whisper LoRA training."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import struct
from collections.abc import Callable, Mapping
from pathlib import Path, PureWindowsPath
from typing import Any

from dataforge_workbench.security.paths import (
    external_relative_path,
    is_link_metadata,
    open_artifact_file,
)
from dataforge_workbench.security.supply_chain import validate_hf_revision
from dataforge_workbench.state.repository import canonical_json

from .bundles import (
    DEFAULT_WHISPER_MAX_DURATION_MS,
    MultimodalBundleManifest,
    _training_wav_frames,
    validate_audio_stt_training_manifest,
)
from .finetune_templates import build_ipynb_notebook
from .models import (
    StudioError,
    _workspace_dir,
    atomic_write_text,
    require_text,
    validate_checkpoint_path,
)
from .recipes import (
    JobPlan,
    OutputManifestSpec,
    RecipeCapabilities,
    compute_plan_digest,
    verify_output_manifest,
)
from .training_config import (
    compute_effective_settings_digest,
    parse_pro_training_config,
    validate_pro_config_for_target,
)

_TASKS = ("audio_stt_sft", "audio_whisper_lora")
_FAMILIES = ("whisper", "audio_stt")
_MODES = ("local", "ssh_remote", "colab_api", "notebook_fallback")
_OUTPUT_SPEC = OutputManifestSpec(
    required_files=("adapter_config.json", "adapter_model.safetensors"),
    optional_files=("tokenizer_config.json", "preprocessor_config.json"),
)
# DataForge permits Apache-2.0 (transformers, peft, accelerate, datasets,
# safetensors), BSD-3-Clause (torch, torchvision), and MIT (bitsandbytes). AGPL/GPL packages are banned.
_REQUIREMENTS = (
    "torch==2.6.0",
    "transformers==4.57.6",
    "peft==0.18.1",
    "accelerate==1.12.0",
    "datasets==4.4.0",
    "safetensors==0.5.3",
)
_TARGET_MODULES = {
    "auto": ["q_proj", "v_proj"],
    "attention_only": ["q_proj", "k_proj", "v_proj", "out_proj"],
    "attention_mlp": ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
    "all_linear": "all-linear",
}


def _integer(value: Any, name: str, low: int, high: int | None = None) -> int:
    if type(value) is not int or value < low or (high is not None and value > high):
        bounds = f"at least {low}" if high is None else f"between {low} and {high}"
        raise StudioError("DF618", f"{name} must be an integer {bounds}")
    return value


def _boolean(options: Mapping[str, Any], name: str) -> bool:
    value = options.get(name, False)
    if not isinstance(value, bool):
        raise StudioError("DF618", f"{name} must be a boolean")
    return value


def _single_component(value: str, name: str) -> str:
    try:
        if external_relative_path(value).parts == (value,):
            return value
    except ValueError:
        pass
    raise StudioError("DF618", f"{name} must be a safe single filename")


def _manifest_files_digest(bundle: MultimodalBundleManifest) -> str:
    files = {
        "shards": [shard.to_dict() for shard in bundle.shards],
        "assets": [asset.to_dict() for asset in bundle.assets],
    }
    return hashlib.sha256(canonical_json(files).encode("utf-8")).hexdigest()


def _format_bundle_root(manifest_path: Path, raw_path: Any, materialized_path: bool) -> str:
    root = manifest_path.parent
    if (
        not materialized_path
        and isinstance(raw_path, str)
        and "\\" not in raw_path
        and not PureWindowsPath(raw_path).drive
    ):
        return root.as_posix()
    return str(root)


def _manifest_location(
    bundle: MultimodalBundleManifest, options: Mapping[str, Any], max_duration_ms: int,
) -> tuple[str, str, tuple[Path, ...]]:
    """Resolve the path options to one manifest and validate it if materialized."""
    sources: dict[str, tuple[Path, Path, bool, Any]] = {}
    mounts: tuple[Path, ...] = ()
    default_root = f"bundles/{_single_component(bundle.bundle_id, 'bundle_id')}"
    path_options = {
        key: options.get(key) for key in ("manifest_path", "readonly_view_dir", "bundle_root")
    }
    if all(value is None or value == "" for value in path_options.values()):
        path_options["bundle_root"] = default_root

    for key, raw_path in path_options.items():
        if raw_path is None or raw_path == "":
            continue
        try:
            path = Path(raw_path)
            absolute = _workspace_dir(path)
            try:
                metadata = absolute.lstat()
            except FileNotFoundError:
                metadata = None
            if metadata is not None and is_link_metadata(metadata):
                raise ValueError("Symlinks and reparse points are forbidden in bundle paths")
            directory = key != "manifest_path" if metadata is None else stat.S_ISDIR(metadata.st_mode)
            if key == "readonly_view_dir":
                if not directory:
                    raise ValueError("readonly_view_dir must be a directory")
                mounts = (absolute,)
            manifest_path = path / "manifest.json" if directory else path
            sources[key] = (manifest_path, _workspace_dir(manifest_path), metadata is not None, raw_path)
        except (OSError, TypeError, ValueError) as exc:
            raise StudioError("DF618", f"Invalid audio STT {key}: {exc}") from exc

    key, (manifest_path, absolute_manifest, materialized_path, raw_path) = next(iter(sources.items()))
    for other_key, (_, other_manifest, other_materialized, _) in sources.items():
        if (other_manifest, other_materialized) != (absolute_manifest, materialized_path):
            raise StudioError("DF618", f"Conflicting audio STT bundle paths: {key} and {other_key}")

    manifest_name = _single_component(manifest_path.name, "manifest_path")
    if materialized_path:
        try:
            with open_artifact_file(absolute_manifest) as stream:
                encoded = stream.read(16 * 1024 * 1024 + 1)
            if len(encoded) > 16 * 1024 * 1024:
                raise ValueError("manifest exceeds 16 MiB")
            raw = json.loads(encoded)
            materialized = MultimodalBundleManifest.from_dict(raw)
            if (
                materialized.bundle_id != bundle.bundle_id
                or materialized.bundle_digest != bundle.bundle_digest
                or materialized.shards != bundle.shards
                or materialized.assets != bundle.assets
            ):
                raise ValueError("materialized manifest does not match the planned bundle")
            samples = validate_audio_stt_training_manifest(
                {**raw, "bundle_root": absolute_manifest.parent},
                require_wav=True,
                max_duration_ms=max_duration_ms,
            )
            if not any(sample.split == "train" for sample in samples):
                raise ValueError("materialized audio_stt bundle has no train samples")
            if max_duration_ms > DEFAULT_WHISPER_MAX_DURATION_MS:
                checked_at_limit = set()
                for sample in samples:
                    duration = sample.duration_ms
                    if sample.clip_end_ms is not None:
                        duration = sample.clip_end_ms - sample.clip_start_ms
                    elif duration == DEFAULT_WHISPER_MAX_DURATION_MS and sample.audio_path not in checked_at_limit:
                        # The validator rounds to milliseconds. Recheck the boundary in frames.
                        with open_artifact_file(sample.audio_path) as stream:
                            timing = _training_wav_frames(
                                stream, os.fstat(stream.fileno()).st_size, require_normalized=True,
                            )
                        if timing is None:
                            raise ValueError(f"Invalid WAV for sample {sample.sample_id!r}")
                        frames, rate = timing
                        duration = frames * 1000 / rate
                        checked_at_limit.add(sample.audio_path)
                    if duration is None or duration > DEFAULT_WHISPER_MAX_DURATION_MS:
                        raise ValueError(f"Whisper requires a clip at most 30 seconds: {sample.sample_id!r}")
        except (AttributeError, KeyError, OSError, RecursionError, TypeError, ValueError, struct.error) as exc:
            raise StudioError("DF618", f"Invalid audio STT {key}: {exc}") from exc

    return _format_bundle_root(manifest_path, raw_path, materialized_path), manifest_name, mounts


class WhisperLoraRecipe:
    """Whisper speech-to-text SFT using PEFT LoRA on CUDA."""

    recipe_id: str = "audio.whisper_lora.v1"
    recipe_version: str = "1.0.0"

    def supports(self, task: str, model_family: str, execution_mode: str) -> bool:
        return task in _TASKS and model_family in _FAMILIES and execution_mode in _MODES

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
        mode = capabilities.execution_mode
        if mode == "local_mlx":
            raise StudioError("DF618", "Whisper LoRA is CUDA Preview only and unsupported on MLX.")

        task = options.get("task", "audio_stt_sft")
        whisper_task = options.get("whisper_task")
        if task in ("transcribe", "translate"):
            if whisper_task is not None and whisper_task != task:
                raise StudioError("DF618", "task and whisper_task specify different Whisper tasks")
            task, whisper_task = "audio_stt_sft", task
        if whisper_task is None:
            whisper_task = "transcribe"
        if whisper_task not in ("transcribe", "translate"):
            raise StudioError("DF618", "Whisper task must be transcribe or translate")
        raw_resume = options.get("resume_from_checkpoint")
        resume_from_checkpoint: str | None = None
        if raw_resume is not None:
            validate_checkpoint_path(raw_resume)
            if raw_resume.strip():
                resume_from_checkpoint = raw_resume.strip()
        family = options.get("model_family", "whisper")
        if not self.supports(task, family, mode):
            raise StudioError("DF618", "Unsupported Whisper LoRA task, model_family, or execution_mode")

        if not isinstance(bundle, MultimodalBundleManifest) or bundle.modality != "audio_stt":
            raise StudioError("DF618", "Whisper LoRA requires an audio_stt MultimodalBundleManifest")
        _integer(bundle.split_counts.get("train", 0), "bundle train sample count", 1)

        base_model = require_text(options.get("base_model"), "base_model", max_chars=256)
        if any(ord(char) < 32 or ord(char) == 127 for char in base_model):
            raise StudioError("DF618", "base_model contains a control character")
        if whisper_task == "translate" and "turbo" in base_model.lower():
            raise StudioError(
                "DF618",
                "Whisper turbo checkpoints do not support translate; use transcribe or a non-turbo Whisper model",
            )
        output_name = _single_component(
            require_text(options.get("output_name"), "output_name", max_chars=128), "output_name",
        )
        raw_revision = options.get("model_revision")
        if raw_revision is not None and not isinstance(raw_revision, str):
            raise StudioError("DF618", "model_revision must be a string")
        model_revision = validate_hf_revision(
            raw_revision, required=_boolean(options, "require_pinned_revision"),
        ) or ""
        epochs = _integer(options.get("epochs", 1), "epochs", 1, 20)
        lora_r = _integer(options.get("lora_r", 16), "lora_r", 4, 128)
        if lora_r not in (4, 8, 16, 32, 64, 128):
            raise StudioError("DF618", "lora_r must be one of 4, 8, 16, 32, 64, 128")
        lora_alpha = _integer(options.get("lora_alpha", lora_r), "lora_alpha", 1)
        learning_rate = options.get("learning_rate", 2e-4)
        if type(learning_rate) not in (int, float) or not 1e-6 <= learning_rate <= 1e-2:
            raise StudioError("DF618", "learning_rate must be between 1e-6 and 1e-2")
        batch_size = _integer(options.get("batch_size", 1), "batch_size", 1, 64)
        max_duration_ms = _integer(
            options.get("max_duration_ms", DEFAULT_WHISPER_MAX_DURATION_MS), "max_duration_ms", 1,
        )
        language = options.get("language")
        if language is not None:
            language = require_text(language, "language", max_chars=64).lower()
            if not re.fullmatch(r"[a-z]+(?:[ -][a-z]+)*", language):
                raise StudioError("DF618", "language must be a Whisper language name or code")

        load_in_4bit = _boolean(options, "load_in_4bit")
        load_in_8bit = _boolean(options, "load_in_8bit")
        if load_in_4bit and load_in_8bit:
            raise StudioError("DF618", "load_in_4bit and load_in_8bit are mutually exclusive")
        pro_config = parse_pro_training_config(options.get("pro_config"))
        overrides, _ = validate_pro_config_for_target(
            pro_config, target_family="whisper", execution_mode=mode, objective="sft", unsloth_active=False,
        )
        if pro_config.quantization_mode is not None:
            load_in_4bit = pro_config.quantization_mode == "4bit"
            load_in_8bit = pro_config.quantization_mode == "8bit"
        modules = overrides.get("target_modules", "auto")
        if isinstance(modules, str):
            modules = _TARGET_MODULES[modules]
        if isinstance(modules, list):
            modules = list(modules)
        requirements = _REQUIREMENTS
        if load_in_4bit or load_in_8bit or pro_config.optim in ("adamw_8bit", "paged_adamw_8bit"):
            requirements += ("bitsandbytes==0.48.2",)

        root, manifest_name, mounts = _manifest_location(bundle, options, max_duration_ms)
        compiled_options = {
            "recipe_id": self.recipe_id,
            "recipe_version": self.recipe_version,
            "recipe_task": task,
            "model_family": family,
            "execution_mode": mode,
            "base_model": base_model,
            "model_revision": model_revision,
            "output_name": output_name,
            "epochs": epochs,
            "lora_r": lora_r,
            "lora_alpha": overrides.get("lora_alpha", lora_alpha),
            "target_modules": modules,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "language": language,
            "task": whisper_task,
            "load_in_4bit": load_in_4bit,
            "load_in_8bit": load_in_8bit,
            "pro_config": overrides,
            "max_duration_ms": max_duration_ms,
            "bundle_id": bundle.bundle_id,
            "bundle_digest": bundle.bundle_digest,
            "bundle_files_digest": _manifest_files_digest(bundle),
            "bundle_root": root,
            "manifest_name": manifest_name,
            "requirements": list(requirements),
            "allow_network": capabilities.allow_network,
            "trust_remote_code": False,
            "use_safetensors": True,
        }
        if resume_from_checkpoint is not None:
            compiled_options["resume_from_checkpoint"] = resume_from_checkpoint
        compiled_options["effective_settings_digest"] = compute_effective_settings_digest(
            {key: value for key, value in compiled_options.items() if key != "bundle_root"},
            pro_config,
            bundle.bundle_digest.encode("utf-8"),
        )
        plan_digest = compute_plan_digest(
            dataset_digest=bundle.bundle_digest,
            recipe_id=self.recipe_id,
            recipe_version=self.recipe_version,
            model_revision=model_revision,
            options=compiled_options,
        )
        script = _render_whisper_script(compiled_options, plan_digest=plan_digest)
        notebook = build_ipynb_notebook(
            f"DataForge Whisper LoRA ({output_name})",
            [
                (
                    "markdown",
                    (
                        "# Whisper LoRA · CUDA Preview\n\n"
                        "Use a GPU runtime. Stage the bundle at the configured path or set "
                        "`DATAFORGE_BUNDLE_ROOT` to its directory before running the training cell."
                    ),
                ),
                (
                    "code",
                    (
                        "import subprocess, sys\nfrom pathlib import Path, PureWindowsPath\n"
                        f"Path('whisper_lora.py').write_text({script!r}, encoding='utf-8')\n"
                        "subprocess.run([sys.executable, 'whisper_lora.py'], check=True)\n"
                    ),
                ),
            ],
        )
        notebook["metadata"]["accelerator"] = "GPU"
        if notebook_destination is not None:
            atomic_write_text(notebook_destination, json.dumps(notebook, indent=2, ensure_ascii=False) + "\n")

        return JobPlan(
            recipe_id=self.recipe_id,
            recipe_version=self.recipe_version,
            task=task,  # type: ignore[arg-type]  # Audio task literals are registered in Wave 3A.
            model_family=family,
            bundle_id=bundle.bundle_id,
            bundle_digest=bundle.bundle_digest,
            model_revision=model_revision,
            options=compiled_options,
            script_text=script,
            notebook_dict=notebook,
            uploads=(),
            readonly_mount_dirs=mounts,
            expected_outputs=_OUTPUT_SPEC,
            environment_lock=dict(capabilities.packages),
            allow_network=capabilities.allow_network,
            plan_digest=plan_digest,
        )


def verify_whisper_output_manifest(
    output_dir: str | Path, *, expected_bundle_digest: str, expected_plan_digest: str,
) -> dict[str, Any]:
    """Verify required adapter files and bind them to the compiled bundle and plan."""
    if not expected_bundle_digest or not expected_plan_digest:
        raise StudioError("DF618", "Expected bundle and plan digests are required")
    return verify_output_manifest(
        output_dir,
        _OUTPUT_SPEC,
        expected_bundle_digest=expected_bundle_digest,
        expected_plan_digest=expected_plan_digest,
    )


def _render_whisper_script(config: Mapping[str, Any], *, plan_digest: str) -> str:
    return (
        '"""DataForge Whisper LoRA CUDA Preview runner."""\n'
        "import json\n"
        f"CONFIG = json.loads({canonical_json(config)!r})\n"
        f"PLAN_DIGEST = {plan_digest!r}\n"
        + _RUNNER
    )


_RUNNER = r'''

import hashlib
import importlib
import math
import os
import random
import stat
import struct
import subprocess
import sys
import tempfile
import unicodedata
from contextlib import ExitStack, contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PureWindowsPath, PureWindowsPath

SAMPLE_RATE = 16_000


def emit(stage, **fields):
    print("DATAFORGE_EVENT:" + json.dumps({"stage": stage, **fields}), flush=True)


def ensure_dependencies():
    requirements = [*CONFIG["requirements"], "torchvision==0.21.0"]
    install = CONFIG["allow_network"] and CONFIG["execution_mode"] in ("colab_api", "notebook_fallback")
    if install:
        colab_requirements = [
            spec + "+cu124" if spec.startswith(("torch==", "torchvision==")) else spec
            for spec in requirements
        ]
        subprocess.run([
            sys.executable, "-m", "pip", "install", "--no-input",
            "--extra-index-url", "https://download.pytorch.org/whl/cu124", *colab_requirements,
        ], check=True)
    from packaging.requirements import Requirement

    installed = {}
    for spec in requirements:
        requirement = Requirement(spec)
        try:
            installed[requirement.name] = version(requirement.name)
        except PackageNotFoundError:
            if requirement.name == "torchvision" and not install:
                continue
            raise RuntimeError(f"Missing Whisper CUDA dependency: {spec}") from None
        if not requirement.specifier.contains(installed[requirement.name]):
            raise RuntimeError(f"Whisper CUDA requires {spec}. Found {installed[requirement.name]}")
    if "torchvision" in installed:
        torch_local = installed["torch"].partition("+")[2]
        tv_local = installed["torchvision"].partition("+")[2]
        if torch_local != tv_local:
            raise RuntimeError(
                f"Incompatible CUDA builds for torch ({installed['torch']}) and torchvision ({installed['torchvision']})"
            )
        try:
            importlib.import_module("torchvision")
        except Exception as exc:
            raise RuntimeError(f"torchvision failed to load alongside torch ({installed['torch']}): {exc}") from exc
    return installed


def windows_bundle_handles():
    import ctypes
    from ctypes import wintypes
    from msvcrt import open_osfhandle

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    info = kernel.GetFileInformationByHandle
    info.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    info.restype = wintypes.BOOL
    file_type = kernel.GetFileType
    file_type.argtypes = [wintypes.HANDLE]
    file_type.restype = wintypes.DWORD
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL

    @contextmanager
    def pin(path, *, directory):
        # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, OPEN_REPARSE_POINT | BACKUP_SEMANTICS.
        handle = create(str(path), 0x80000000, 1, None, 3, 0x02200000, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ValueError(f"Cannot pin Windows bundle path {path}: {ctypes.WinError(ctypes.get_last_error())}")
        try:
            metadata = (wintypes.DWORD * 13)()  # BY_HANDLE_FILE_INFORMATION
            if not info(handle, metadata) or file_type(handle) != 1:  # FILE_TYPE_DISK
                raise ValueError(f"Cannot inspect Windows bundle path: {path}")
            if metadata[0] & 0x400:  # FILE_ATTRIBUTE_REPARSE_POINT
                raise ValueError(f"Symlink or reparse point in bundle path: {path}")
            if bool(metadata[0] & 0x10) != directory:  # FILE_ATTRIBUTE_DIRECTORY
                expected = "directory" if directory else "regular file"
                raise ValueError(f"Expected a bundle {expected}: {path}")
            if directory:
                yield
            else:
                fd = open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
                handle = None  # The descriptor now owns the pinned handle.
                try:
                    with os.fdopen(fd, "rb", closefd=False) as stream:
                        yield stream
                finally:
                    os.close(fd)
        finally:
            if handle is not None:
                close(handle)

    return pin


def open_bundle_component(stack, name, flags, parent=None):
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | flags, dir_fd=parent)
    except OSError as exc:
        raise ValueError(f"Cannot open bundle path component {name!r} without following symlinks: {exc}") from exc
    stack.callback(os.close, fd)
    return fd


@contextmanager
def pin_bundle_root(root):
    if os.path.islink(root):
        raise ValueError(f"Symlinked bundle root: {root}")
    root = Path(root).absolute()
    if ".." in root.parts:
        raise ValueError(f"Parent traversal in bundle root: {root}")
    if os.name == "nt":
        if any(
            part.endswith((" ", ".")) or ":" in part or PureWindowsPath(part).is_reserved()
            for part in root.parts[1:]
        ):
            raise ValueError(f"Invalid Windows bundle root: {root}")
        pin = windows_bundle_handles()
        with ExitStack() as stack:
            for path in (*reversed(root.parents), root):
                stack.enter_context(pin(path, directory=True))
            yield root, pin
        return

    # macOS has system-owned aliases for these paths. Keep user path segments unexpanded.
    if sys.platform == "darwin" and len(root.parts) > 1 and root.parts[1] in {"tmp", "var", "etc"}:
        root = Path("/private").joinpath(*root.parts[1:])
    with ExitStack() as stack:
        fd = open_bundle_component(stack, root.anchor, os.O_DIRECTORY)
        for part in root.parts[1:]:
            fd = open_bundle_component(stack, part, os.O_DIRECTORY, fd)
        yield fd


@contextmanager
def open_bundle_file(root, name):
    parts = name.split("/")
    if (
        any(char in ':<>"|?*\\' or ord(char) < 32 or ord(char) == 127 for char in name)
        or any(part in {"", ".", ".."} or part.endswith((" ", ".")) for part in parts)
    ):
        raise ValueError(f"Invalid bundle path: {name!r}")
    if os.name == "nt":
        if any(PureWindowsPath(part).is_reserved() for part in parts):
            raise ValueError(f"Reserved bundle path: {name!r}")
        path, pin = root
        with ExitStack() as stack:
            for part in parts[:-1]:
                path /= part
                stack.enter_context(pin(path, directory=True))
            yield stack.enter_context(pin(path / parts[-1], directory=False))
        return

    with ExitStack() as stack:
        parent = root
        for part in parts[:-1]:
            parent = open_bundle_component(stack, part, os.O_DIRECTORY, parent)
        fd = open_bundle_component(stack, parts[-1], os.O_NONBLOCK, parent)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Expected a regular file inside the bundle: {name!r}")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            yield stream


def read_pcm(root, asset, row=None):
    path = asset["rel_path"]
    with open_bundle_file(root, path) as stream:
        size = os.fstat(stream.fileno()).st_size
        if size != asset["byte_size"] or "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest() != asset["asset_digest"]:
            raise ValueError(f"Audio asset integrity mismatch: {path}")
        stream.seek(0)
        header = stream.read(12)
        riff_end = int.from_bytes(header[4:8], "little") + 8
        if header[:4] != b"RIFF" or header[8:] != b"WAVE" or not 12 <= riff_end <= size:
            raise ValueError(f"Expected a valid normalized WAV: {path}")

        fmt = None
        while stream.tell() + 8 <= riff_end:
            chunk_id, chunk_size = struct.unpack("<4sI", stream.read(8))
            chunk_end = stream.tell() + chunk_size
            if chunk_end > riff_end:
                break
            if chunk_id == b"fmt ":
                if fmt is not None or chunk_size < 16:
                    break
                fmt = struct.unpack("<HHIIHH", stream.read(16))
            if chunk_id == b"data":
                if fmt == (1, 1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16) and chunk_size > 0 and chunk_size % 2 == 0:
                    frames = chunk_size // 2
                    if frames * 1000 > CONFIG["max_duration_ms"] * SAMPLE_RATE:
                        raise ValueError(f"Audio duration exceeds max_duration_ms={CONFIG['max_duration_ms']}: {path}")
                    if row is None:
                        return frames
                    start, end = frame_range(row, frames)
                    stream.seek(start * 2, os.SEEK_CUR)
                    clip_size = (end - start) * 2
                    pcm = stream.read(clip_size)
                    if len(pcm) == clip_size:
                        return pcm
                break
            stream.seek(chunk_end + (chunk_size & 1))
    raise ValueError(f"Expected 16 kHz mono 16-bit PCM WAV: {path}")


def read_row(row, assets, split_by_identity):
    split = {"eval": "val"}.get(row["split"], row["split"])
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid audio split: {split!r}")
    audio_parts = []
    assistant_text = []
    for message in row["messages"]:
        content = message["content"]
        assistant = message["role"] == "assistant"
        if isinstance(content, str):
            if assistant and content.strip():
                assistant_text.append(content.strip())
            continue
        for part in content:
            if part["type"] == "audio":
                audio_parts.append(part)
            elif part["type"] != "text":
                raise ValueError("Unsupported Whisper message content")
            elif assistant and (part.get("text") or "").strip():
                assistant_text.append(part["text"].strip())
    if len(audio_parts) != 1:
        raise ValueError("A Whisper sample must contain one audio part")
    audio = audio_parts[0]
    asset = assets[path_key(audio["rel_path"])]
    group = row["split_group"]
    if not isinstance(group, str) or not group.strip() or "\x00" in group:
        raise ValueError(f"Invalid split group in sample {row['sample_id']!r}")
    group = group.strip()
    identities = [f"group:{group}", f"id:{asset['artifact_id']}", asset["asset_digest"]]
    if asset.get("parent_digest"):
        identities.append(asset["parent_digest"])
    if (
        asset["split"] != split or audio.get("asset_digest", asset["asset_digest"]) != asset["asset_digest"]
        or any(split_by_identity.setdefault(key, split) != split for key in identities)
    ):
        raise ValueError(f"Audio split leakage or inconsistent asset in sample {row['sample_id']!r}")

    transcript = row.get("target")
    if transcript is None:
        transcript = "\n".join(assistant_text)
    if not isinstance(transcript, str) or not transcript.strip() or "\x00" in transcript:
        raise ValueError(f"Invalid transcript in sample {row['sample_id']!r}")
    return {
        "asset": asset,
        "identities": identities,
        "sample_id": row["sample_id"],
        "transcript": transcript.strip(),
        "clip_start_ms": audio.get("clip_start_ms"),
        "clip_end_ms": audio.get("clip_end_ms"),
    }, split


def path_key(name):
    return unicodedata.normalize("NFC", name.replace("\\", "/")).casefold()


def frame_range(row, frames):
    start, end = row["clip_start_ms"], row["clip_end_ms"]
    if start is None and end is None:
        return 0, frames
    frames_per_ms = SAMPLE_RATE // 1000
    if type(start) is not int or type(end) is not int or not 0 <= start < end or end * frames_per_ms > frames:
        raise ValueError(f"Invalid audio clip bounds in {row['sample_id']!r}")
    return start * frames_per_ms, end * frames_per_ms


def load_bundle_splits(root):
    with open_bundle_file(root, CONFIG["manifest_name"]) as stream:
        raw = stream.read(16 * 1024 * 1024 + 1)
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError("Audio manifest exceeds 16 MiB")
    manifest = json.loads(raw)
    files = {
        "shards": manifest["shards"],
        "assets": [{"parent_digest": None, **entry} for entry in manifest["assets"]],
    }
    encoded = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if (
        manifest["modality"] != "audio_stt" or manifest["bundle_digest"] != CONFIG["bundle_digest"]
        or manifest["bundle_id"] != CONFIG["bundle_id"]
        or hashlib.sha256(encoded).hexdigest() != CONFIG["bundle_files_digest"]
    ):
        raise ValueError("Audio manifest does not match the compiled bundle")

    assets = {path_key(entry["rel_path"]): entry for entry in files["assets"]}
    if len(assets) != len(files["assets"]):
        raise ValueError("Duplicate audio asset paths")
    splits = {"train": [], "val": []}
    sample_ids, split_by_identity, audio_frames = set(), {}, {}
    for shard in files["shards"]:
        with open_bundle_file(root, shard["rel_path"]) as stream:
            if os.fstat(stream.fileno()).st_size != shard["byte_size"]:
                raise ValueError("Audio shard byte_size mismatch")
            digest = hashlib.sha256()
            count = 0
            while line := stream.readline(4 * 1024 * 1024 + 1):
                if len(line) > 4 * 1024 * 1024:
                    raise ValueError("Audio shard row exceeds 4 MiB")
                digest.update(line)
                if not line.strip():
                    continue
                count += 1
                row = json.loads(line)
                sample, split = read_row(row, assets, split_by_identity)
                sample_id = sample["sample_id"]
                if not isinstance(sample_id, str) or not sample_id.strip() or "\x00" in sample_id:
                    raise ValueError(f"Invalid audio sample_id: {sample_id!r}")
                sample_id = sample_id.strip()
                if sample_id in sample_ids:
                    raise ValueError(f"Invalid or duplicate audio sample_id: {sample_id!r}")
                sample_ids.add(sample_id)
                asset = sample["asset"]
                name = asset["rel_path"]
                if name not in audio_frames:
                    audio_frames[name] = read_pcm(root, asset)
                start, end = frame_range(sample, audio_frames[name])
                if end - start > SAMPLE_RATE * 30:
                    raise ValueError(f"Whisper requires a clip at most 30 seconds: {sample_id!r}")
                if split in splits:
                    splits[split].append(sample)
            if count != shard["sample_count"] or "sha256:" + digest.hexdigest() != shard["sha256"]:
                raise ValueError("Audio shard integrity mismatch")
    if not splits["train"]:
        raise ValueError("Audio bundle has no train samples")
    return splits["train"], splits["val"]


def group_holdout(rows, ratio, seed):
    # Keep connected recordings together even when only an asset digest or parent links them.
    parents = {}
    def find(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for row in rows:
        keys = row["identities"]
        for key in keys[1:]:
            parents[find(key)] = find(keys[0])
    by_group = {}
    for row in rows:
        by_group.setdefault(find(row["identities"][0]), []).append(row)
    groups = list(by_group.values())
    if len(groups) < 2:
        raise ValueError("Whisper evaluation needs at least two independent recording groups or a validation split")
    random.Random(seed).shuffle(groups)
    target = len(rows) * ratio
    selected = set()
    size = 0
    for index, group in enumerate(groups):
        candidate = size + len(group)
        if candidate < len(rows) and abs(candidate - target) <= abs(size - target):
            selected.add(index)
            size = candidate
    if not selected:
        selected.add(min(range(len(groups)), key=lambda index: abs(len(groups[index]) - target)))
    return (
        [row for index, group in enumerate(groups) if index not in selected for row in group],
        [row for index, group in enumerate(groups) if index in selected for row in group],
    )


def write_output_manifest(output_dir, environment_lock):
    files = []
    for path in sorted(output_dir.iterdir()):
        if path.is_file():
            with path.open("rb") as stream:
                files.append({
                    "rel_path": path.name,
                    "sha256": "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest(),
                    "byte_size": os.fstat(stream.fileno()).st_size,
                })
    if not {"adapter_config.json", "adapter_model.safetensors"} <= {entry["rel_path"] for entry in files}:
        raise RuntimeError("Whisper training did not produce a complete safetensors adapter")
    manifest = {
        "recipe_id": CONFIG["recipe_id"],
        "recipe_version": CONFIG["recipe_version"],
        "bundle_id": CONFIG["bundle_id"],
        "bundle_digest": CONFIG["bundle_digest"],
        "plan_digest": PLAN_DIGEST,
        "model_revision": CONFIG["model_revision"],
        "files": files,
        "environment_lock": environment_lock,
    }
    (output_dir / "output_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def restore_best_adapter(model, checkpoint_path):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    checkpoint = Path(checkpoint_path)
    weights = checkpoint / "adapter_model.safetensors"
    if not weights.exists() and (checkpoint / "adapter_config.json").is_file():
        weights = checkpoint / "model.safetensors"
    if not checkpoint.is_dir() or not weights.is_file() or not weights.stat().st_size:
        raise RuntimeError(f"Whisper best checkpoint is missing non-empty safetensors adapter weights: {checkpoint}")

    try:
        saved = load_file(str(weights), device="cpu")
        expected = get_peft_model_state_dict(model, save_embedding_layers=False)
        if not expected or expected.keys() - saved.keys():
            raise ValueError("Checkpoint is missing required LoRA tensors")
        result = set_peft_model_state_dict(model, saved)
        if result.unexpected_keys:
            raise ValueError(f"Unexpected checkpoint keys: {result.unexpected_keys}")
    except Exception as exc:
        raise RuntimeError(f"Cannot restore Whisper best checkpoint from {weights}: {exc}") from exc


def _resolve_whisper_resume_checkpoint():
    raw_path = CONFIG.get("resume_from_checkpoint")
    if raw_path is None or (isinstance(raw_path, str) and not raw_path.strip()):
        return None
    if not isinstance(raw_path, str):
        raise ValueError("resume_from_checkpoint must be a string")
    windows = PureWindowsPath(raw_path.lstrip())
    if (
        len(raw_path) > 1024
        or any(ord(char) < 32 or ord(char) == 127 for char in raw_path)
        or raw_path.lstrip().startswith(("~", "\\\\", "//"))
        or (windows.drive and not windows.root)
        or ".." in raw_path.replace("\\", "/").split("/")
        or ".." in windows.parts
        or any(part.casefold() == ".secrets" for part in windows.parts)
    ):
        raise ValueError("resume_from_checkpoint must be a safe bounded path without traversal")
    checkpoint = Path(raw_path).absolute()
    if sys.platform == "darwin" and len(checkpoint.parts) > 1 and checkpoint.parts[1] in {"tmp", "var", "etc"}:
        checkpoint = Path("/private").joinpath(*checkpoint.parts[1:])
    for part in (*reversed(checkpoint.parents), checkpoint):
        if part.name.casefold() == ".secrets":
            raise ValueError("resume_from_checkpoint must not access .secrets")
        try:
            metadata = part.lstat()
        except FileNotFoundError:
            raise ValueError("Whisper resume_from_checkpoint directory does not exist; refusing silent restart") from None
        except OSError:
            raise ValueError("Whisper resume_from_checkpoint could not be checked") from None
        if not stat.S_ISDIR(metadata.st_mode) or getattr(metadata, "st_file_attributes", 0) & 0x400:
            raise ValueError("Whisper resume_from_checkpoint must be a directory with no symlinks or reparse points")
    manifest_file = checkpoint / "checkpoint_manifest.json"
    if manifest_file.exists():
        if manifest_file.is_symlink():
            raise ValueError("checkpoint_manifest.json must not be a symlink")
        manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        if not isinstance(manifest_data, dict):
            raise ValueError("checkpoint_manifest.json must be a JSON object")
        for cfg_key, manifest_key in (
            ("base_model", "base_model"),
            ("bundle_digest", "dataset_digest"),
            ("effective_settings_digest", "effective_settings_digest"),
        ):
            expected_val = str(CONFIG.get(cfg_key) or "").strip()
            actual_val = str(manifest_data.get(manifest_key) or "").strip()
            if expected_val and actual_val and expected_val != actual_val:
                raise ValueError(f"Whisper checkpoint {manifest_key} mismatch")
    return str(checkpoint)


def main():
    root = Path(os.environ.get("DATAFORGE_BUNDLE_ROOT") or CONFIG["bundle_root"])
    with pin_bundle_root(root) as pinned_root:
        train_bundle(pinned_root)


def train_bundle(root):
    train, validation = load_bundle_splits(root)
    pro = CONFIG["pro_config"]
    seed = pro.get("seed", 42)
    if not validation and pro.get("eval_split_ratio"):
        train, validation = group_holdout(train, pro["eval_split_ratio"], seed)

    early_stop = pro.get("early_stopping_patience")
    load_best = pro.get("load_best_model_at_end", early_stop is not None)
    eval_steps = pro.get("eval_steps")
    eval_strategy = ("steps" if eval_steps else "epoch") if validation else "no"
    if (load_best or early_stop) and not validation:
        raise ValueError("Whisper best-model loading and early stopping require a validation split")

    if not CONFIG["allow_network"]:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    environment_lock = ensure_dependencies()
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        BitsAndBytesConfig, EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback,
        WhisperForConditionalGeneration, WhisperProcessor, set_seed,
    )

    class FinalStepEvaluation(TrainerCallback):
        evaluated = False

        def on_evaluate(self, args, state, control, **kwargs):
            self.evaluated = True

        def on_step_end(self, args, state, control, **kwargs):
            if args.eval_strategy == "steps" and state.global_step >= state.max_steps and not self.evaluated:
                control.should_evaluate = True
                if args.load_best_model_at_end:
                    control.should_save = True

    if not torch.cuda.is_available():
        raise RuntimeError("Whisper LoRA is CUDA Preview only and requires a CUDA-enabled PyTorch runtime")
    set_seed(seed)
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    checkpointing = pro.get("gradient_checkpointing") == "standard"
    quantized = CONFIG["load_in_4bit"] or CONFIG["load_in_8bit"]
    kwargs = {
        "revision": CONFIG["model_revision"] or None,
        "local_files_only": not CONFIG["allow_network"],
    }
    quantization = {}
    if quantized:
        quantization = {
            "device_map": {"": torch.cuda.current_device()},
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=CONFIG["load_in_4bit"],
                load_in_8bit=CONFIG["load_in_8bit"],
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
            ),
        }
    emit("loading_model", model=CONFIG["base_model"])
    model = WhisperForConditionalGeneration.from_pretrained(
        CONFIG["base_model"], use_safetensors=True, trust_remote_code=False, **kwargs, **quantization,
    )
    processor = WhisperProcessor.from_pretrained(CONFIG["base_model"], trust_remote_code=False, **kwargs)
    if getattr(model.generation_config, "is_multilingual", False):
        processor.tokenizer.set_prefix_tokens(language=CONFIG["language"], task=CONFIG["task"])
    elif CONFIG["task"] == "translate" or CONFIG["language"] not in (None, "en", "english"):
        raise ValueError("This Whisper checkpoint only supports English transcription")
    if quantized:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    if checkpointing:
        model.config.use_cache = False
    decoder_start = model.config.decoder_start_token_id
    max_target = model.config.max_target_positions
    # PEFT's generic forward preserves Whisper's input_features keyword.
    model = get_peft_model(
        model,
        LoraConfig(
            r=CONFIG["lora_r"], lora_alpha=CONFIG["lora_alpha"],
            target_modules=CONFIG["target_modules"], lora_dropout=pro.get("lora_dropout", 0.0),
        ),
        revision=CONFIG["model_revision"] or None,
    )
    model.accepts_loss_kwargs = False

    def collate(rows):
        features, labels = [], []
        for row in rows:
            pcm = read_pcm(root, row["asset"], row)
            waveform = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float() / 32768.0
            features.append(waveform.numpy())
            tokens = processor.tokenizer(row["transcript"]).input_ids
            if tokens and tokens[0] == decoder_start:
                tokens = tokens[1:]
            if not tokens or len(tokens) > max_target:
                raise ValueError(f"Transcript exceeds Whisper token limits: {row['sample_id']!r}")
            labels.append({"input_ids": tokens})
        encoded = processor.feature_extractor(features, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        padded = processor.tokenizer.pad(labels, return_tensors="pt")
        return {
            "input_features": encoded.input_features,
            "labels": padded.input_ids.masked_fill(padded.attention_mask.ne(1), -100),
        }

    final_eval = FinalStepEvaluation()
    callbacks = [final_eval] if eval_strategy == "steps" or load_best else []
    if early_stop:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=early_stop))
    trainer_overrides = {
        key: pro[key]
        for key in (
            "gradient_accumulation_steps", "lr_scheduler_type", "warmup_ratio", "weight_decay",
            "max_grad_norm", "optim", "neftune_noise_alpha",
        )
        if key in pro
    }
    output_root = Path("dataforge_outputs") / CONFIG["output_name"]
    adapter = output_root / "adapter"
    if adapter.exists():
        raise FileExistsError(f"Whisper adapter output already exists: {adapter}")
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = output_root / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    resolved_resume_ckpt = _resolve_whisper_resume_checkpoint()
    with tempfile.TemporaryDirectory(prefix=".whisper-", dir=output_root) as temporary:
        staging = Path(temporary)
        args = Seq2SeqTrainingArguments(
            output_dir=str(checkpoints_dir),
            num_train_epochs=CONFIG["epochs"],
            per_device_train_batch_size=CONFIG["batch_size"],
            per_device_eval_batch_size=CONFIG["batch_size"],
            learning_rate=CONFIG["learning_rate"],
            gradient_checkpointing=checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False} if checkpointing else None,
            bf16=bf16,
            fp16=not bf16,
            seed=seed,
            label_names=["labels"],
            remove_unused_columns=False,
            logging_steps=1,
            report_to="none",
            eval_strategy=eval_strategy,
            eval_steps=eval_steps,
            save_strategy=eval_strategy if load_best else "no",
            save_steps=eval_steps or 500,
            save_total_limit=1,
            load_best_model_at_end=load_best,
            metric_for_best_model="eval_loss" if load_best else None,
            **trainer_overrides,
        )
        trainer = Seq2SeqTrainer(
            model=model,
            args=args,
            processing_class=processor,
            data_collator=collate,
            train_dataset=Dataset.from_list(train),
            eval_dataset=Dataset.from_list(validation) if validation else None,
            callbacks=callbacks,
        )
        emit("training_started", train_rows=len(train), val_rows=len(validation))
        result = trainer.train(resume_from_checkpoint=resolved_resume_ckpt) if resolved_resume_ckpt else trainer.train()
        if resolved_resume_ckpt:
            emit("checkpoint_resumed", path=resolved_resume_ckpt)
        if load_best:
            metric = trainer.state.best_metric
            checkpoint = trainer.state.best_model_checkpoint
            if not final_eval.evaluated or metric is None or not math.isfinite(metric) or not checkpoint:
                raise RuntimeError(
                    "Whisper best-model loading requires a completed evaluation and best checkpoint with finite eval_loss"
                )
            restore_best_adapter(model, checkpoint)
        staged_adapter = staging / "adapter"
        model.save_pretrained(str(staged_adapter), safe_serialization=True)
        processor.save_pretrained(str(staged_adapter))
        write_output_manifest(staged_adapter, environment_lock)
        staged_adapter.rename(adapter)
    emit("training_completed", adapter_dir=str(adapter), train_rows=len(train), val_rows=len(validation),
         train_loss=result.training_loss)


if __name__ == "__main__":
    main()
'''
