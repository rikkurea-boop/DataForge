"""Pure-stdlib DataForge v1.4.0 multimodal & advanced training recipe compilers.

All compilers enforce:
- Single source of truth via ``CapabilityRegistry`` (hardware/precision/license preflight)
- Fail-closed tensor checks via ``surgery_policy``
- ``trust_remote_code=False`` and ``use_safetensors=True``
- Isolated ``dataforge.runner.v1`` JSONL event emission and ``finally`` GPU cache cleanup
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from dataforge_workbench.state.repository import canonical_json

from .capability_registry import (
    CapabilityRegistry,
    HardwareProfile,
    build_default_capability_registry,
)
from .models import StudioError
from .recipes import (
    JobPlan,
    OutputManifestSpec,
    RecipeCapabilities,
    compute_plan_digest,
)
from .runner_protocol import RUNNER_PROTOCOL_VERSION
from .surgery_policy import check_tensor_surgery_allowed

_DEFAULT_OUTPUT_SPEC = OutputManifestSpec(
    required_files=("adapter_config.json", "adapter_model.safetensors"),
    optional_files=("output_manifest.json", "metrics.json"),
)
_SUPPORTED_MODES = frozenset({"local", "local_mlx", "ssh_remote", "colab_api", "notebook_fallback", "kaggle_api"})


def _bundle_digest(bundle: Any, options: Mapping[str, Any]) -> str:
    explicit = str(options.get("dataset_digest") or "").strip()
    if explicit:
        return explicit
    if isinstance(bundle, Mapping):
        for key in ("bundle_digest", "dataset_digest", "digest"):
            value = str(bundle.get(key) or "").strip()
            if value:
                return value
        return f"sha256:{hashlib.sha256(canonical_json(dict(bundle)).encode('utf-8')).hexdigest()}"
    attr = getattr(bundle, "bundle_digest", None)
    if isinstance(attr, str) and attr.strip():
        return attr.strip()
    return f"sha256:{hashlib.sha256(repr(bundle).encode('utf-8')).hexdigest()}"


def _bundle_id(bundle: Any, options: Mapping[str, Any]) -> str | None:
    explicit = options.get("bundle_id")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    if isinstance(bundle, Mapping):
        val = bundle.get("bundle_id")
        if isinstance(val, str) and val.strip():
            return val.strip()
    attr = getattr(bundle, "bundle_id", None)
    return attr.strip() if isinstance(attr, str) and attr.strip() else None


def _hardware_profile_from_capabilities(
    capabilities: RecipeCapabilities,
    options: Mapping[str, Any],
) -> HardwareProfile:
    explicit = options.get("hardware_profile")
    if isinstance(explicit, HardwareProfile):
        return explicit
    if capabilities.execution_mode == "local_mlx" or capabilities.has_mlx:
        return HardwareProfile(
            backend="mlx",
            vram_mb=0,
            unified_memory_mb=int(options.get("unified_memory_mb", 16384)),
            has_mlx=True,
            has_espeak_ng=bool(options.get("has_espeak_ng", False)),
        )
    if capabilities.has_mps:
        return HardwareProfile(
            backend="mps",
            vram_mb=0,
            unified_memory_mb=int(options.get("unified_memory_mb", 16384)),
            has_mlx=capabilities.has_mlx,
            has_espeak_ng=bool(options.get("has_espeak_ng", False)),
        )
    if capabilities.has_cuda:
        cc_raw = options.get("compute_capability")
        cc = tuple(cc_raw) if isinstance(cc_raw, (list, tuple)) and len(cc_raw) == 2 else None
        return HardwareProfile(
            backend="cuda",
            vram_mb=int(options.get("vram_mb", 8192)),
            compute_capability=cc,  # type: ignore[arg-type]
            has_espeak_ng=bool(options.get("has_espeak_ng", False)),
        )
    return HardwareProfile(
        backend="cpu",
        vram_mb=0,
        has_espeak_ng=bool(options.get("has_espeak_ng", False)),
    )


def _render_runner_script(
    *,
    recipe_id: str,
    model_id: str,
    model_revision: str,
    plan_stage: str,
    required_outputs: tuple[str, ...],
    body_lines: list[str],
    extra_guard_comments: list[str] | None = None,
) -> str:
    lines = [
        f"# DataForge v1.4.0 plan-only runner script for {recipe_id}",
        "# NOTE: This recipe compiles a validated configuration plan only; no training executor is wired.",
        "import gc",
        "import hashlib",
        "import json",
        "import os",
        "import signal",
        "import sys",
        "import tempfile",
        "from pathlib import Path",
        "",
        f"PROTOCOL = {RUNNER_PROTOCOL_VERSION!r}",
        f"RECIPE_ID = {recipe_id!r}",
        f"MODEL_ID = {model_id!r}",
        f"MODEL_REVISION = {model_revision!r}",
        f"PLAN_STAGE = {plan_stage!r}",
        "EXECUTION_SUPPORT = 'plan_only'",
        "PLAN_ONLY = True",
        "VERIFICATION_STATUS = 'plan_only'",
        f"REQUIRED_OUTPUTS = {tuple(required_outputs)!r}",
        "TRUST_REMOTE_CODE = False",
        "USE_SAFETENSORS = True",
        "",
        "def emit(event_type, payload):",
        "    frame = {'protocol': PROTOCOL, 'type': event_type, 'payload': payload}",
        "    sys.stdout.write(json.dumps(frame, separators=(',', ':'), allow_nan=False) + '\\n')",
        "    sys.stdout.flush()",
        "",
        "def _write_plan_manifest(target_dir, config, missing_outputs):",
        "    target_dir = Path(target_dir)",
        "    target_dir.mkdir(parents=True, exist_ok=True)",
        "    manifest_path = target_dir / 'plan_manifest.json'",
        "    if manifest_path.is_symlink():",
        "        raise RuntimeError('Refusing to overwrite symlink plan_manifest.json')",
        "    doc = {",
        "        'recipe_id': RECIPE_ID,",
        "        'model_id': MODEL_ID,",
        "        'model_revision': MODEL_REVISION,",
        "        'stage': 'plan_only',",
        "        'plan_stage': PLAN_STAGE,",
        "        'execution_support': EXECUTION_SUPPORT,",
        "        'plan_only': True,",
        "        'trained': False,",
        "        'steps_completed': 0,",
        "        'verification_status': VERIFICATION_STATUS,",
        "        'required_outputs': list(REQUIRED_OUTPUTS),",
        "        'missing_required_outputs': list(missing_outputs),",
        "        'trust_remote_code': TRUST_REMOTE_CODE,",
        "        'use_safetensors': USE_SAFETENSORS,",
        "        'config': config,",
        "        'message': 'Plan-only compiler output: 0 training steps executed; no trained weights or adapter artifacts were created.',",
        "    }",
        "    raw = (json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\\n').encode('utf-8')",
        "    digest = 'sha256:' + hashlib.sha256(raw).hexdigest()",
        "    fd, tmp_name = tempfile.mkstemp(prefix='.plan_manifest.', suffix='.tmp', dir=str(target_dir))",
        "    tmp_path = Path(tmp_name)",
        "    try:",
        "        with os.fdopen(fd, 'wb') as handle:",
        "            handle.write(raw)",
        "            handle.flush()",
        "            os.fsync(handle.fileno())",
        "        os.replace(tmp_path, manifest_path)",
        "    except BaseException:",
        "        tmp_path.unlink(missing_ok=True)",
        "        raise",
        "    return manifest_path, digest, len(raw)",
        "",
        "def _parse_args(argv):",
        "    execute_requested = os.environ.get('DATAFORGE_EXECUTE_TRAINING') == '1'",
        "    output_dir = Path('.')",
        "    idx = 0",
        "    while idx < len(argv):",
        "        arg = argv[idx]",
        "        if arg == '--execute':",
        "            execute_requested = True",
        "        elif arg == '--plan-only':",
        "            execute_requested = False",
        "        elif arg == '--output-dir' and idx + 1 < len(argv):",
        "            idx += 1",
        "            output_dir = Path(argv[idx])",
        "        idx += 1",
        "    return execute_requested, output_dir",
        "",
    ]
    if extra_guard_comments:
        lines.extend(f"# {note}" for note in extra_guard_comments)
        lines.append("")
    lines.extend([
        "def main(argv=None):",
        "    execute_requested, output_dir = _parse_args(list(sys.argv[1:] if argv is None else argv))",
        "    prev_sigterm = None",
        "    if hasattr(signal, 'SIGTERM'):",
        "        def _handle_sigterm(_signum, _frame):",
        "            raise KeyboardInterrupt()",
        "        try:",
        "            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)",
        "        except (OSError, ValueError):",
        "            prev_sigterm = None",
        "    emit('job.start', {'recipe_id': RECIPE_ID, 'model_id': MODEL_ID, 'execution_support': EXECUTION_SUPPORT, 'plan_only': PLAN_ONLY, 'trust_remote_code': TRUST_REMOTE_CODE, 'use_safetensors': USE_SAFETENSORS})",
        "    try:",
        *[f"        {line}" for line in body_lines],
        "        missing_outputs = [name for name in REQUIRED_OUTPUTS if not (output_dir / name).is_file()]",
        "        if execute_requested:",
        "            emit('job.error', {'code': 'DF618', 'recipe_id': RECIPE_ID, 'stage': 'plan_only', 'status': 'not_executed', 'execution_support': EXECUTION_SUPPORT, 'plan_only': True, 'trained': False, 'steps_completed': 0, 'verification_status': 'not_executed', 'missing_required_outputs': missing_outputs, 'message': f'Recipe {RECIPE_ID} is plan_only and has no verified training executor; 0 training steps ran.'})",
        "            return 2",
        "        manifest_path, digest, byte_size = _write_plan_manifest(output_dir, config, missing_outputs)",
        "        emit('job.metric', {'stage': 'plan_only', 'plan_stage': PLAN_STAGE, 'execution_support': EXECUTION_SUPPORT, 'plan_only': True, 'trained': False, 'steps_completed': 0, 'verification_status': VERIFICATION_STATUS, 'required_outputs_present': not missing_outputs, 'missing_required_outputs': missing_outputs, 'config': config})",
        "        emit('job.artifact', {'kind': 'plan_manifest', 'rel_path': 'plan_manifest.json', 'trained': False, 'verification_status': VERIFICATION_STATUS, 'artifact_pointer': {'uri': manifest_path.resolve().as_uri(), 'sha256': digest, 'byte_size': byte_size}})",
        "        emit('job.log', {'level': 'warning', 'stage': 'plan_only', 'message': f'Plan-only: wrote plan_manifest.json for {RECIPE_ID}; 0 training steps executed; missing required outputs: {missing_outputs}.'})",
        "        return 0",
        "    except KeyboardInterrupt:",
        "        emit('job.cancel', {'recipe_id': RECIPE_ID, 'stage': 'plan_only', 'trained': False, 'steps_completed': 0, 'verification_status': 'cancelled', 'message': 'Cancelled before completion; original files preserved.'})",
        "        return 130",
        "    finally:",
        "        if prev_sigterm is not None:",
        "            try:",
        "                signal.signal(signal.SIGTERM, prev_sigterm)",
        "            except (OSError, ValueError):",
        "                pass",
        "        gc.collect()",
        "        try:",
        "            import torch",
        "            if torch.cuda.is_available():",
        "                torch.cuda.empty_cache()",
        "                if hasattr(torch.cuda, 'ipc_collect'):",
        "                    torch.cuda.ipc_collect()",
        "            elif hasattr(torch, 'mps') and torch.backends.mps.is_available():",
        "                torch.mps.empty_cache()",
        "        except Exception:",
        "            pass",
        "",
        "if __name__ == '__main__':",
        "    sys.exit(main())",
        "",
    ])
    return "\n".join(lines)


def _require_positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise StudioError("DF618", f"{name} must be an integer >= {minimum}")
    return value


def _require_finite_float(value: Any, name: str, *, low: float, high: float, low_inclusive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StudioError("DF618", f"{name} must be a finite number")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise StudioError("DF618", f"{name} must be finite")
    if (parsed < low if low_inclusive else parsed <= low) or parsed > high:
        op = "<=" if low_inclusive else "<"
        raise StudioError("DF618", f"{name} must satisfy {low} {op} {name} <= {high}")
    return parsed


def _render_rslora_runner_script(
    *,
    recipe_id: str,
    capability_id: str,
    model_id: str,
    model_revision: str,
    bundle_digest: str,
    plan_digest: str,
    dtype: str,
    attn_implementation: str,
    lora_r: int,
    lora_alpha: float,
    lora_dropout: float,
    target_modules: tuple[str, ...],
    max_steps: int,
    learning_rate: float,
    max_seq_length: int,
    max_new_tokens: int,
    seed: int,
    allow_network: bool,
    required_outputs: tuple[str, ...],
) -> str:
    effective_scaling = lora_alpha / math.sqrt(lora_r)
    lines = [
        f"# DataForge DF-106 experimental opt-in rsLoRA runner script for {recipe_id} (variant='rslora')",
        "# Capability: llm.sft_rslora.v1 | Requires torch, transformers, peft, safetensors at execution time.",
        "import gc",
        "import hashlib",
        "import inspect",
        "import json",
        "import math",
        "import os",
        "import signal",
        "import struct",
        "import sys",
        "import tempfile",
        "from pathlib import Path",
        "",
        f"PROTOCOL = {RUNNER_PROTOCOL_VERSION!r}",
        f"RECIPE_ID = {recipe_id!r}",
        f"CAPABILITY_ID = {capability_id!r}",
        "VARIANT = 'rslora'",
        f"MODEL_ID = {model_id!r}",
        f"MODEL_REVISION = {model_revision!r}",
        f"BUNDLE_DIGEST = {bundle_digest!r}",
        f"PLAN_DIGEST = {plan_digest!r}",
        "EXECUTION_SUPPORT = 'executable'",
        "PLAN_ONLY = False",
        "RELEASE_TIER = 'experimental_opt_in'",
        f"DTYPE_NAME = {dtype!r}",
        f"ATTN_IMPL = {attn_implementation!r}",
        f"LORA_R = {lora_r!r}",
        f"LORA_ALPHA = {lora_alpha!r}",
        f"LORA_DROPOUT = {lora_dropout!r}",
        f"TARGET_MODULES = {list(target_modules)!r}",
        "USE_RSLORA = True",
        "USE_DORA = False",
        "SCALING_MODE = 'rank_stabilized'",
        f"EFFECTIVE_SCALING = {effective_scaling!r}",
        f"MAX_STEPS = {max_steps!r}",
        f"LEARNING_RATE = {learning_rate!r}",
        f"MAX_SEQ_LENGTH = {max_seq_length!r}",
        f"MAX_NEW_TOKENS = {max_new_tokens!r}",
        f"SEED = {seed!r}",
        f"ALLOW_NETWORK = {bool(allow_network)!r}",
        f"REQUIRED_OUTPUTS = {tuple(required_outputs)!r}",
        "TRUST_REMOTE_CODE = False",
        "USE_SAFETENSORS = True",
        "PROCESSOR_CANDIDATES = ('tokenizer_config.json', 'preprocessor_config.json', 'tokenizer.json', 'vocab.json')",
        "",
        "def emit(event_type, payload):",
        "    frame = {'protocol': PROTOCOL, 'type': event_type, 'payload': payload}",
        "    sys.stdout.write(json.dumps(frame, separators=(',', ':'), allow_nan=False) + '\\n')",
        "    sys.stdout.flush()",
        "",
        "def _sha256_file(path):",
        "    h = hashlib.sha256()",
        "    size = 0",
        "    with path.open('rb') as handle:",
        "        while True:",
        "            chunk = handle.read(1024 * 1024)",
        "            if not chunk:",
        "                break",
        "            h.update(chunk)",
        "            size += len(chunk)",
        "    return 'sha256:' + h.hexdigest(), size",
        "",
        "def _atomic_write_json(target_path, doc):",
        "    target_path = Path(target_path)",
        "    if target_path.is_symlink():",
        "        raise RuntimeError(f'Refusing to overwrite symlink {target_path.name}')",
        "    target_path.parent.mkdir(parents=True, exist_ok=True)",
        "    raw = (json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\\n').encode('utf-8')",
        "    digest = 'sha256:' + hashlib.sha256(raw).hexdigest()",
        "    fd, tmp_name = tempfile.mkstemp(prefix=f'.{target_path.name}.', suffix='.tmp', dir=str(target_path.parent))",
        "    tmp_path = Path(tmp_name)",
        "    try:",
        "        with os.fdopen(fd, 'wb') as handle:",
        "            handle.write(raw)",
        "            handle.flush()",
        "            os.fsync(handle.fileno())",
        "        os.replace(tmp_path, target_path)",
        "    except BaseException:",
        "        tmp_path.unlink(missing_ok=True)",
        "        raise",
        "    return digest, len(raw)",
        "",
        "def _parse_args(argv):",
        "    execute_requested = os.environ.get('DATAFORGE_EXECUTE_TRAINING') == '1'",
        "    output_dir = Path('.')",
        "    train_file = None",
        "    holdout_file = None",
        "    smoke_prompt = 'Summarize rsLoRA in one sentence.'",
        "    idx = 0",
        "    while idx < len(argv):",
        "        arg = argv[idx]",
        "        if arg == '--execute':",
        "            execute_requested = True",
        "        elif arg == '--plan-only':",
        "            execute_requested = False",
        "        elif arg == '--output-dir' and idx + 1 < len(argv):",
        "            idx += 1",
        "            output_dir = Path(argv[idx])",
        "        elif arg == '--train-file' and idx + 1 < len(argv):",
        "            idx += 1",
        "            train_file = Path(argv[idx])",
        "        elif arg == '--holdout-file' and idx + 1 < len(argv):",
        "            idx += 1",
        "            holdout_file = Path(argv[idx])",
        "        elif arg == '--smoke-prompt' and idx + 1 < len(argv):",
        "            idx += 1",
        "            smoke_prompt = argv[idx]",
        "        idx += 1",
        "    return execute_requested, output_dir, train_file, holdout_file, smoke_prompt",
        "",
        "def _build_config():",
        "    return {",
        "        'recipe_id': RECIPE_ID,",
        "        'capability_id': CAPABILITY_ID,",
        "        'variant': VARIANT,",
        "        'use_rslora': USE_RSLORA,",
        "        'use_dora': USE_DORA,",
        "        'scaling_mode': SCALING_MODE,",
        "        'effective_scaling': EFFECTIVE_SCALING,",
        "        'lora_r': LORA_R,",
        "        'lora_alpha': LORA_ALPHA,",
        "        'lora_dropout': LORA_DROPOUT,",
        "        'target_modules': list(TARGET_MODULES),",
        "        'max_steps': MAX_STEPS,",
        "        'learning_rate': LEARNING_RATE,",
        "        'max_seq_length': MAX_SEQ_LENGTH,",
        "        'seed': SEED,",
        "        'dtype': DTYPE_NAME,",
        "        'attn': ATTN_IMPL,",
        "        'trust_remote_code': TRUST_REMOTE_CODE,",
        "        'use_safetensors': USE_SAFETENSORS,",
        "    }",
        "",
        "def _load_rows(path, label):",
        "    if path is None:",
        "        raise RuntimeError(f'Missing required {label}')",
        "    p = Path(path)",
        "    if not p.is_file() or p.is_symlink():",
        "        raise RuntimeError(f'{label} must be an existing regular file: {p.name}')",
        "    text = p.read_text(encoding='utf-8').strip()",
        "    if not text:",
        "        raise RuntimeError(f'{label} is empty: {p.name}')",
        "    if text.startswith('['):",
        "        rows = json.loads(text)",
        "    else:",
        "        rows = [json.loads(line) for line in text.splitlines() if line.strip()]",
        "    if not isinstance(rows, list) or not rows:",
        "        raise RuntimeError(f'{label} must contain at least one JSON object row')",
        "    return rows",
        "",
        "def _row_to_text(row):",
        "    if not isinstance(row, dict):",
        "        raise RuntimeError('Training row must be a JSON object')",
        "    if isinstance(row.get('text'), str) and row['text'].strip():",
        "        return row['text'].strip()",
        "    prompt = str(row.get('prompt') or '').strip()",
        "    completion = str(row.get('completion') or row.get('response') or '').strip()",
        "    if prompt and completion:",
        "        return prompt + '\\n' + completion",
        "    raise RuntimeError('Each training row must define non-empty text or prompt+completion')",
        "",
        "def _check_ml_dependencies():",
        "    missing = []",
        "    loaded = {}",
        "    for mod_name in ('torch', 'transformers', 'peft', 'safetensors'):",
        "        try:",
        "            loaded[mod_name] = __import__(mod_name)",
        "        except ImportError:",
        "            missing.append(mod_name)",
        "    if missing:",
        "        return None, missing",
        "    return loaded, []",
        "",
        "def _resolve_torch_dtype(torch_mod):",
        "    if torch_mod.cuda.is_available():",
        "        if DTYPE_NAME == 'bf16' and torch_mod.cuda.is_bf16_supported():",
        "            return torch_mod.bfloat16",
        "        return torch_mod.float16",
        "    if hasattr(torch_mod, 'backends') and hasattr(torch_mod.backends, 'mps') and torch_mod.backends.mps.is_available():",
        "        return torch_mod.float16",
        "    return torch_mod.float32",
        "",
        "def _select_device(torch_mod):",
        "    if torch_mod.cuda.is_available():",
        "        return 'cuda'",
        "    if hasattr(torch_mod, 'backends') and hasattr(torch_mod.backends, 'mps') and torch_mod.backends.mps.is_available():",
        "        return 'mps'",
        "    return 'cpu'",
        "",
        "def _verify_safetensors_header(path):",
        "    total = path.stat().st_size",
        "    if total <= 8:",
        "        raise RuntimeError(f'Safetensors file too small: {path.name}')",
        "    with path.open('rb') as handle:",
        "        header_len = struct.unpack('<Q', handle.read(8))[0]",
        "        if header_len <= 0 or header_len > total - 8:",
        "            raise RuntimeError(f'Invalid safetensors header length in {path.name}')",
        "        header = json.loads(handle.read(header_len).decode('utf-8'))",
        "    if not isinstance(header, dict) or not header:",
        "        raise RuntimeError(f'Invalid safetensors header JSON in {path.name}')",
        "    data_len = total - 8 - header_len",
        "    for name, meta in header.items():",
        "        if name == '__metadata__':",
        "            continue",
        "        offsets = meta.get('data_offsets')",
        "        if not isinstance(offsets, list) or len(offsets) != 2 or offsets[1] > data_len:",
        "            raise RuntimeError(f'Truncated tensor {name!r} in {path.name}')",
        "",
        "def _run_acceptance(output_dir, adapter_loader, processor_loader, smoke_runner):",
        "    try:",
        "        from dataforge_workbench.studio.training_acceptance import run_training_acceptance_gate",
        "    except ImportError:",
        "        run_training_acceptance_gate = None",
        "    if run_training_acceptance_gate is not None:",
        "        res = run_training_acceptance_gate(",
        "            output_dir,",
        "            require_processor=True,",
        "            adapter_loader=adapter_loader,",
        "            processor_loader=processor_loader,",
        "            smoke_runner=smoke_runner,",
        "            fail_on_smoke_error=True,",
        "        )",
        "        return res.to_dict()",
        "    checked = []",
        "    errors = []",
        "    cfg_path = output_dir / 'adapter_config.json'",
        "    wt_path = output_dir / 'adapter_model.safetensors'",
        "    if not cfg_path.is_file() or cfg_path.is_symlink():",
        "        errors.append('Missing required adapter_config.json')",
        "    else:",
        "        json.loads(cfg_path.read_text(encoding='utf-8'))",
        "        checked.append('adapter_config.json')",
        "    if not wt_path.is_file() or wt_path.is_symlink():",
        "        errors.append('Missing required adapter_model.safetensors')",
        "    else:",
        "        _verify_safetensors_header(wt_path)",
        "        checked.append('adapter_model.safetensors')",
        "    proc_file = next((output_dir / name for name in PROCESSOR_CANDIDATES if (output_dir / name).is_file()), None)",
        "    if proc_file is None:",
        "        errors.append('Missing tokenizer or processor configuration artifact')",
        "    else:",
        "        checked.append(proc_file.name)",
        "    struct_ok = not errors",
        "    loaded_adapter = None",
        "    loaded_proc = None",
        "    adapter_status = 'failed' if not struct_ok else 'not_checked'",
        "    proc_status = 'failed' if not struct_ok else 'not_checked'",
        "    if struct_ok and adapter_loader is not None:",
        "        try:",
        "            loaded_adapter = adapter_loader(output_dir)",
        "            if loaded_adapter is None:",
        "                adapter_status = 'failed'",
        "                errors.append('Adapter reload returned None')",
        "            else:",
        "                adapter_status = 'verified'",
        "        except Exception as exc:",
        "            adapter_status = 'failed'",
        "            errors.append(f'Adapter reload failed: {exc}')",
        "    if struct_ok and processor_loader is not None:",
        "        try:",
        "            loaded_proc = processor_loader(output_dir)",
        "            if loaded_proc is None:",
        "                proc_status = 'failed'",
        "                errors.append('Processor/tokenizer reload returned None')",
        "            else:",
        "                proc_status = 'verified'",
        "        except Exception as exc:",
        "            proc_status = 'failed'",
        "            errors.append(f'Processor/tokenizer reload failed: {exc}')",
        "    if adapter_status == 'failed' or proc_status == 'failed':",
        "        reload_status = 'failed'",
        "    elif adapter_status == 'verified' and proc_status == 'verified':",
        "        reload_status = 'verified'",
        "    else:",
        "        reload_status = 'not_checked'",
        "    passed = struct_ok and reload_status != 'failed' and not errors",
        "    smoke_status = 'skipped'",
        "    inference_status = 'not_checked'",
        "    smoke_warning = None",
        "    if passed and smoke_runner is not None:",
        "        try:",
        "            smoke_runner(loaded_adapter, loaded_proc)",
        "            smoke_status = 'passed'",
        "            inference_status = 'verified'",
        "        except Exception as exc:",
        "            smoke_status = 'failed'",
        "            inference_status = 'failed'",
        "            smoke_warning = f'Smoke inference failed: {exc}'",
        "            passed = False",
        "            errors.append(smoke_warning)",
        "    if not passed:",
        "        level = 'failed'",
        "    elif reload_status == 'verified' and inference_status == 'verified':",
        "        level = 'inference_verified'",
        "    elif reload_status == 'verified':",
        "        level = 'reload_verified'",
        "    else:",
        "        level = 'structure_only'",
        "    return {",
        "        'passed': passed,",
        "        'files_verified': struct_ok,",
        "        'inference_verified': inference_status == 'verified',",
        "        'structure_ok': struct_ok,",
        "        'structure_status': 'verified' if struct_ok else 'failed',",
        "        'adapter_reload_ok': adapter_status == 'verified',",
        "        'adapter_reload_status': adapter_status,",
        "        'processor_reload_ok': proc_status == 'verified',",
        "        'processor_reload_status': proc_status,",
        "        'reload_status': reload_status,",
        "        'smoke_inference_status': smoke_status,",
        "        'inference_status': inference_status,",
        "        'smoke_inference_warning': smoke_warning,",
        "        'verification_level': level,",
        "        'checked_files': checked,",
        "        'errors': errors,",
        "    }",
        "",
        "def _model_accepts_kwarg(model, kwarg_name):",
        "    candidates = []",
        "    seen = set()",
        "    cur = model",
        "    for _ in range(4):",
        "        if cur is None or id(cur) in seen:",
        "            break",
        "        seen.add(id(cur))",
        "        candidates.append(cur)",
        "        if hasattr(cur, 'get_base_model') and callable(cur.get_base_model):",
        "            try:",
        "                cur = cur.get_base_model()",
        "                continue",
        "            except Exception:",
        "                pass",
        "        cur = getattr(cur, 'base_model', getattr(cur, 'model', None))",
        "    checked_any = False",
        "    for obj in candidates:",
        "        for attr in ('forward', 'prepare_inputs_for_generation'):",
        "            fn = getattr(obj, attr, None)",
        "            if fn is None:",
        "                continue",
        "            try:",
        "                sig = inspect.signature(fn)",
        "            except (TypeError, ValueError):",
        "                continue",
        "            checked_any = True",
        "            if kwarg_name in sig.parameters:",
        "                return True",
        "            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):",
        "                return True",
        "    return not checked_any",
        "",
        "def _filter_model_inputs(model, inputs):",
        "    filtered = dict(inputs)",
        "    if 'token_type_ids' in filtered and not _model_accepts_kwarg(model, 'token_type_ids'):",
        "        filtered.pop('token_type_ids', None)",
        "    return filtered",
        "",
        "def _generate_text(model, tokenizer, prompt, device):",
        "    enc = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=MAX_SEQ_LENGTH)",
        "    if isinstance(enc, dict):",
        "        inputs = {k: (v.to(device) if hasattr(v, 'to') else v) for k, v in enc.items()}",
        "    else:",
        "        inputs = {k: (v.to(device) if hasattr(v, 'to') else v) for k, v in dict(enc).items()}",
        "    inputs = _filter_model_inputs(model, inputs)",
        "    gen_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)",
        "    seq = gen_ids[0]",
        "    text = tokenizer.decode(seq, skip_special_tokens=True)",
        "    if not isinstance(text, str) or not text.strip():",
        "        raise RuntimeError('Smoke/holdout generation produced empty output')",
        "    return text.strip()",
        "",
        "def _score_holdout(holdout_file, model, tokenizer, device):",
        "    if holdout_file is None:",
        "        return {'status': 'not_checked', 'sample_count': 0, 'reason': 'no_holdout_file_provided'}",
        "    rows = _load_rows(holdout_file, 'holdout dataset')",
        "    matched = 0",
        "    details = []",
        "    for idx, row in enumerate(rows):",
        "        if not isinstance(row, dict):",
        "            raise RuntimeError(f'Holdout row {idx} must be a JSON object')",
        "        prompt = str(row.get('prompt') or '').strip()",
        "        expected = str(row.get('expected') or row.get('completion') or '').strip()",
        "        if not prompt or not expected:",
        "            raise RuntimeError(f'Holdout row {idx} requires non-empty prompt and expected')",
        "        pred = _generate_text(model, tokenizer, prompt, device)",
        "        ok = pred == expected or expected in pred",
        "        if ok:",
        "            matched += 1",
        "        details.append({'index': idx, 'matched': ok, 'prediction_len': len(pred)})",
        "    return {",
        "        'status': 'scored',",
        "        'metric': 'exact_or_contains_match',",
        "        'sample_count': len(rows),",
        "        'matched_count': matched,",
        "        'match_rate': round(matched / len(rows), 6),",
        "        'details': details,",
        "    }",
        "",
        "def _manifest_file_entry(output_dir, rel_name):",
        "    path = output_dir / rel_name",
        "    if not path.is_file() or path.is_symlink():",
        "        raise RuntimeError(f'Required output file missing or unsafe: {rel_name}')",
        "    digest, size = _sha256_file(path)",
        "    return {'rel_path': rel_name, 'sha256': digest, 'byte_size': size}",
        "",
        "def _fail(stage, status, message, *, steps_completed=0, missing_packages=None, missing_outputs=None):",
        "    payload = {",
        "        'code': 'DF618',",
        "        'recipe_id': RECIPE_ID,",
        "        'capability_id': CAPABILITY_ID,",
        "        'variant': VARIANT,",
        "        'stage': stage,",
        "        'status': status,",
        "        'execution_support': EXECUTION_SUPPORT,",
        "        'plan_only': PLAN_ONLY,",
        "        'trained': False,",
        "        'steps_completed': steps_completed,",
        "        'verification_status': 'not_executed' if steps_completed == 0 else 'failed',",
        "        'message': message,",
        "    }",
        "    if missing_packages is not None:",
        "        payload['missing_packages'] = list(missing_packages)",
        "    if missing_outputs is not None:",
        "        payload['missing_required_outputs'] = list(missing_outputs)",
        "    emit('job.error', payload)",
        "    return 2",
        "",
        "def main(argv=None):",
        "    execute_requested, output_dir, train_file, holdout_file, smoke_prompt = _parse_args(list(sys.argv[1:] if argv is None else argv))",
        "    os.environ['USE_HUB_KERNELS'] = 'NO'",
        "    if not ALLOW_NETWORK:",
        "        os.environ['HF_HUB_OFFLINE'] = '1'",
        "        os.environ['TRANSFORMERS_OFFLINE'] = '1'",
        "        os.environ['HF_DATASETS_OFFLINE'] = '1'",
        "    prev_sigterm = None",
        "    if hasattr(signal, 'SIGTERM'):",
        "        def _handle_sigterm(_signum, _frame):",
        "            raise KeyboardInterrupt()",
        "        try:",
        "            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)",
        "        except (OSError, ValueError):",
        "            prev_sigterm = None",
        "    config = _build_config()",
        "    steps_completed = 0",
        "    emit('job.start', {'recipe_id': RECIPE_ID, 'capability_id': CAPABILITY_ID, 'variant': VARIANT, 'model_id': MODEL_ID, 'execution_support': EXECUTION_SUPPORT, 'plan_only': PLAN_ONLY, 'release_tier': RELEASE_TIER, 'use_rslora': USE_RSLORA, 'scaling_mode': SCALING_MODE, 'trust_remote_code': TRUST_REMOTE_CODE, 'use_safetensors': USE_SAFETENSORS})",
        "    try:",
        "        if output_dir.is_symlink():",
        "            return _fail('preflight', 'unsafe_output_dir', 'Refusing to write to symlink output directory')",
        "        if not execute_requested:",
        "            missing_outputs = [name for name in REQUIRED_OUTPUTS if not (output_dir / name).is_file()]",
        "            doc = {",
        "                'recipe_id': RECIPE_ID,",
        "                'capability_id': CAPABILITY_ID,",
        "                'variant': VARIANT,",
        "                'model_id': MODEL_ID,",
        "                'model_revision': MODEL_REVISION,",
        "                'stage': 'plan_only',",
        "                'plan_stage': 'rslora_plan',",
        "                'execution_support': EXECUTION_SUPPORT,",
        "                'plan_only': True,",
        "                'trained': False,",
        "                'steps_completed': 0,",
        "                'verification_status': 'plan_only',",
        "                'required_outputs': list(REQUIRED_OUTPUTS),",
        "                'missing_required_outputs': missing_outputs,",
        "                'trust_remote_code': TRUST_REMOTE_CODE,",
        "                'use_safetensors': USE_SAFETENSORS,",
        "                'config': config,",
        "                'message': 'Plan-only preview for rsLoRA variant; pass --execute to run real PEFT rsLoRA training.',",
        "            }",
        "            digest, byte_size = _atomic_write_json(output_dir / 'plan_manifest.json', doc)",
        "            emit('job.metric', {'stage': 'plan_only', 'variant': VARIANT, 'execution_support': EXECUTION_SUPPORT, 'plan_only': True, 'trained': False, 'steps_completed': 0, 'verification_status': 'plan_only', 'config': config})",
        "            emit('job.artifact', {'kind': 'plan_manifest', 'rel_path': 'plan_manifest.json', 'trained': False, 'verification_status': 'plan_only', 'artifact_pointer': {'uri': (output_dir / 'plan_manifest.json').resolve().as_uri(), 'sha256': digest, 'byte_size': byte_size}})",
        "            return 0",
        "        deps, missing_pkgs = _check_ml_dependencies()",
        "        if missing_pkgs:",
        "            return _fail(",
        "                'dependency_check',",
        "                'missing_dependencies',",
        "                f'rsLoRA execution requires installed ML dependencies: {missing_pkgs}. Install torch, transformers, peft, and safetensors on a supported runtime and retry with --execute.',",
        "                steps_completed=0,",
        "                missing_packages=missing_pkgs,",
        "            )",
        "        torch = deps['torch']",
        "        from transformers import AutoModelForCausalLM, AutoTokenizer",
        "        from peft import LoraConfig, PeftModel, get_peft_model",
        "        train_rows = _load_rows(train_file, 'training dataset')",
        "        texts = [_row_to_text(row) for row in train_rows]",
        "        torch.manual_seed(SEED)",
        "        device = _select_device(torch)",
        "        torch_dtype = _resolve_torch_dtype(torch)",
        "        offline = not ALLOW_NETWORK",
        "        rev = MODEL_REVISION or None",
        "        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=rev, trust_remote_code=False, local_files_only=offline)",
        "        if getattr(tokenizer, 'pad_token', None) is None and getattr(tokenizer, 'eos_token', None) is not None:",
        "            tokenizer.pad_token = tokenizer.eos_token",
        "        base_model = AutoModelForCausalLM.from_pretrained(",
        "            MODEL_ID,",
        "            revision=rev,",
        "            trust_remote_code=False,",
        "            use_safetensors=True,",
        "            local_files_only=offline,",
        "            torch_dtype=torch_dtype,",
        "            attn_implementation=ATTN_IMPL,",
        "        )",
        "        base_model = base_model.to(device)",
        "        lora_cfg = LoraConfig(",
        "            r=LORA_R,",
        "            lora_alpha=LORA_ALPHA,",
        "            lora_dropout=LORA_DROPOUT,",
        "            target_modules=list(TARGET_MODULES),",
        "            task_type='CAUSAL_LM',",
        "            use_rslora=True,",
        "            use_dora=False,",
        "        )",
        "        if getattr(lora_cfg, 'use_rslora', False) is not True or getattr(lora_cfg, 'use_dora', False) is not False:",
        "            return _fail('config_check', 'rslora_unsupported', 'Installed PEFT LoraConfig did not preserve use_rslora=True and use_dora=False', steps_completed=0)",
        "        model = get_peft_model(base_model, lora_cfg)",
        "        model.train()",
        "        trainable_params = [p for p in model.parameters() if getattr(p, 'requires_grad', False)]",
        "        if not trainable_params:",
        "            return _fail('training', 'no_trainable_params', 'rsLoRA adapter attached 0 trainable parameters', steps_completed=0)",
        "        with torch.no_grad():",
        "            initial_params = [p.detach().cpu().clone() for p in trainable_params]",
        "        optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE)",
        "        steps_completed = 0",
        "        loss_initial = None",
        "        loss_final = None",
        "        for step_idx in range(MAX_STEPS):",
        "            text = texts[step_idx % len(texts)]",
        "            enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=MAX_SEQ_LENGTH)",
        "            inputs = {k: (v.to(device) if hasattr(v, 'to') else v) for k, v in dict(enc).items()}",
        "            inputs = _filter_model_inputs(model, inputs)",
        "            if 'labels' not in inputs:",
        "                inputs['labels'] = inputs['input_ids'].clone() if hasattr(inputs['input_ids'], 'clone') else inputs['input_ids']",
        "            optimizer.zero_grad()",
        "            out = model(**inputs)",
        "            loss = out.loss if hasattr(out, 'loss') else out['loss']",
        "            loss_val = float(loss.item())",
        "            if not math.isfinite(loss_val):",
        "                return _fail('training', 'non_finite_loss', f'Non-finite rsLoRA training loss at step {step_idx + 1}: {loss_val!r}', steps_completed=steps_completed)",
        "            loss.backward()",
        "            if hasattr(torch.nn, 'utils') and hasattr(torch.nn.utils, 'clip_grad_norm_'):",
        "                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)",
        "            optimizer.step()",
        "            steps_completed += 1",
        "            if loss_initial is None:",
        "                loss_initial = loss_val",
        "            loss_final = loss_val",
        "            emit('job.metric', {'stage': 'train_step', 'step': steps_completed, 'loss': round(loss_val, 8), 'use_rslora': True, 'scaling_mode': SCALING_MODE})",
        "        if steps_completed < 1:",
        "            return _fail('training', 'zero_steps', 'rsLoRA training executed 0 steps; refusing to report success', steps_completed=0)",
        "        with torch.no_grad():",
        "            sq_sum = 0.0",
        "            for param, init_cpu in zip(trainable_params, initial_params):",
        "                diff = param.detach().cpu().float() - init_cpu.float()",
        "                sq_sum += float((diff * diff).sum().item())",
        "            param_delta_l2 = math.sqrt(sq_sum)",
        "        if not math.isfinite(param_delta_l2) or param_delta_l2 <= 0.0:",
        "            return _fail('training', 'zero_weight_update', f'rsLoRA parameters did not update after {steps_completed} step(s) (delta_l2={param_delta_l2!r})', steps_completed=steps_completed)",
        "        output_dir.mkdir(parents=True, exist_ok=True)",
        "        for out_name in (*REQUIRED_OUTPUTS, 'tokenizer_config.json', 'output_manifest.json', 'metrics.json'):",
        "            if (output_dir / out_name).is_symlink():",
        "                return _fail('save', 'unsafe_output_file', f'Refusing to overwrite symlink {out_name}', steps_completed=steps_completed)",
        "        model.save_pretrained(str(output_dir), safe_serialization=True)",
        "        tokenizer.save_pretrained(str(output_dir))",
        "        missing_outputs = [name for name in REQUIRED_OUTPUTS if not (output_dir / name).is_file()]",
        "        if missing_outputs:",
        "            return _fail('save', 'missing_outputs', f'rsLoRA save did not create required outputs: {missing_outputs}', steps_completed=steps_completed, missing_outputs=missing_outputs)",
        "        saved_cfg = json.loads((output_dir / 'adapter_config.json').read_text(encoding='utf-8'))",
        "        if not isinstance(saved_cfg, dict) or saved_cfg.get('use_rslora') is not True or saved_cfg.get('use_dora', False) is not False:",
        "            return _fail('save', 'invalid_adapter_config', 'Saved adapter_config.json must record use_rslora=true and use_dora=false', steps_completed=steps_completed)",
        "        if saved_cfg.get('r') != LORA_R or saved_cfg.get('lora_alpha') != LORA_ALPHA:",
        "            return _fail('save', 'invalid_adapter_config', 'Saved adapter_config.json hyperparameters do not match compiled rsLoRA plan', steps_completed=steps_completed)",
        "        state = {'reloaded_model': None, 'reloaded_tokenizer': None}",
        "        def _adapter_loader(adapter_dir):",
        "            fresh_base = AutoModelForCausalLM.from_pretrained(",
        "                MODEL_ID,",
        "                revision=rev,",
        "                trust_remote_code=False,",
        "                use_safetensors=True,",
        "                local_files_only=offline,",
        "                torch_dtype=torch_dtype,",
        "                attn_implementation=ATTN_IMPL,",
        "            )",
        "            fresh_base = fresh_base.to(device)",
        "            reloaded = PeftModel.from_pretrained(fresh_base, str(adapter_dir))",
        "            if hasattr(reloaded, 'eval'):",
        "                reloaded.eval()",
        "            state['reloaded_model'] = reloaded",
        "            return reloaded",
        "        def _processor_loader(adapter_dir):",
        "            tok = AutoTokenizer.from_pretrained(str(adapter_dir), trust_remote_code=False, local_files_only=True)",
        "            state['reloaded_tokenizer'] = tok",
        "            return tok",
        "        def _smoke_runner(loaded_adapter, loaded_tok):",
        "            return _generate_text(loaded_adapter, loaded_tok, smoke_prompt, device)",
        "        acceptance = _run_acceptance(output_dir, _adapter_loader, _processor_loader, _smoke_runner)",
        "        if not acceptance['passed'] or acceptance['reload_status'] != 'verified' or acceptance['inference_status'] != 'verified':",
        "            err_detail = acceptance.get('errors') or acceptance",
        "            if steps_completed > 0 and acceptance.get('inference_status') == 'failed':",
        "                msg = f'Training finished ({steps_completed} step(s)), but the inference check failed: {err_detail}'",
        "            else:",
        "                msg = f'rsLoRA acceptance gate failed: {err_detail}'",
        "            return _fail('acceptance', 'acceptance_failed', msg, steps_completed=steps_completed)",
        "        holdout_eval = _score_holdout(holdout_file, state['reloaded_model'], state['reloaded_tokenizer'], device)",
        "        metrics_doc = {",
        "            'recipe_id': RECIPE_ID,",
        "            'capability_id': CAPABILITY_ID,",
        "            'variant': VARIANT,",
        "            'use_rslora': True,",
        "            'use_dora': False,",
        "            'scaling_mode': SCALING_MODE,",
        "            'effective_scaling': EFFECTIVE_SCALING,",
        "            'device': device,",
        "            'dtype': str(torch_dtype),",
        "            'steps_completed': steps_completed,",
        "            'loss_initial': loss_initial,",
        "            'loss_final': loss_final,",
        "            'param_delta_l2': param_delta_l2,",
        "            'acceptance': acceptance,",
        "            'holdout_eval': holdout_eval,",
        "        }",
        "        _atomic_write_json(output_dir / 'metrics.json', metrics_doc)",
        "        files = [_manifest_file_entry(output_dir, name) for name in REQUIRED_OUTPUTS]",
        "        proc_name = next((name for name in PROCESSOR_CANDIDATES if (output_dir / name).is_file()), None)",
        "        if proc_name is not None:",
        "            files.append(_manifest_file_entry(output_dir, proc_name))",
        "        files.append(_manifest_file_entry(output_dir, 'metrics.json'))",
        "        manifest_doc = {",
        "            'recipe_id': RECIPE_ID,",
        "            'capability_id': CAPABILITY_ID,",
        "            'variant': VARIANT,",
        "            'model_id': MODEL_ID,",
        "            'model_revision': MODEL_REVISION,",
        "            'bundle_digest': BUNDLE_DIGEST,",
        "            'plan_digest': PLAN_DIGEST,",
        "            'stage': 'training_completed',",
        "            'execution_support': EXECUTION_SUPPORT,",
        "            'plan_only': False,",
        "            'trained': True,",
        "            'steps_completed': steps_completed,",
        "            'use_rslora': True,",
        "            'use_dora': False,",
        "            'scaling_mode': SCALING_MODE,",
        "            'effective_scaling': EFFECTIVE_SCALING,",
        "            'loss_initial': loss_initial,",
        "            'loss_final': loss_final,",
        "            'param_delta_l2': param_delta_l2,",
        "            'verification_status': acceptance['verification_level'],",
        "            'acceptance': acceptance,",
        "            'holdout_eval': holdout_eval,",
        "            'config': config,",
        "            'files': files,",
        "        }",
        "        manifest_digest, manifest_size = _atomic_write_json(output_dir / 'output_manifest.json', manifest_doc)",
        "        for entry in files:",
        "            emit('job.artifact', {'kind': 'adapter_output', 'rel_path': entry['rel_path'], 'trained': True, 'verification_status': acceptance['verification_level'], 'artifact_pointer': {'uri': (output_dir / entry['rel_path']).resolve().as_uri(), 'sha256': entry['sha256'], 'byte_size': entry['byte_size']}})",
        "        emit('job.artifact', {'kind': 'output_manifest', 'rel_path': 'output_manifest.json', 'trained': True, 'verification_status': acceptance['verification_level'], 'artifact_pointer': {'uri': (output_dir / 'output_manifest.json').resolve().as_uri(), 'sha256': manifest_digest, 'byte_size': manifest_size}})",
        "        emit('job.metric', {'stage': 'rslora_verified', 'variant': VARIANT, 'use_rslora': True, 'scaling_mode': SCALING_MODE, 'effective_scaling': EFFECTIVE_SCALING, 'steps_completed': steps_completed, 'loss_initial': loss_initial, 'loss_final': loss_final, 'param_delta_l2': param_delta_l2, 'verification_status': acceptance['verification_level'], 'reload_status': acceptance['reload_status'], 'inference_status': acceptance['inference_status'], 'holdout_status': holdout_eval['status']})",
        "        emit('job.done', {'status': 'ok', 'recipe_id': RECIPE_ID, 'capability_id': CAPABILITY_ID, 'variant': VARIANT, 'trained': True, 'steps_completed': steps_completed, 'use_rslora': True, 'verification_status': acceptance['verification_level'], 'holdout_status': holdout_eval['status']})",
        "        return 0",
        "    except KeyboardInterrupt:",
        "        emit('job.cancel', {'recipe_id': RECIPE_ID, 'variant': VARIANT, 'stage': 'training', 'trained': False, 'verification_status': 'cancelled', 'message': 'Cancelled before completion; original files preserved.'})",
        "        return 130",
        "    except Exception as exc:",
        "        return _fail('execution', 'runtime_error', str(exc), steps_completed=steps_completed)",
        "    finally:",
        "        if prev_sigterm is not None:",
        "            try:",
        "                signal.signal(signal.SIGTERM, prev_sigterm)",
        "            except (OSError, ValueError):",
        "                pass",
        "        gc.collect()",
        "        try:",
        "            import torch as _torch_cleanup",
        "            if _torch_cleanup.cuda.is_available():",
        "                _torch_cleanup.cuda.empty_cache()",
        "                if hasattr(_torch_cleanup.cuda, 'ipc_collect'):",
        "                    _torch_cleanup.cuda.ipc_collect()",
        "            elif hasattr(_torch_cleanup, 'mps') and _torch_cleanup.backends.mps.is_available():",
        "                _torch_cleanup.mps.empty_cache()",
        "        except Exception:",
        "            pass",
        "",
        "if __name__ == '__main__':",
        "    sys.exit(main())",
        "",
    ]
    return "\n".join(lines)


class _MultimodalRecipeBase:
    """Shared preflight, digest, and JobPlan compilation helper for v1.4.0 recipes."""

    recipe_id: str = ""
    recipe_version: str = "1.4.0"
    execution_support: str = "plan_only"
    plan_only: bool = True
    _tasks: frozenset[str] = frozenset()
    _families: frozenset[str] = frozenset()
    _modes: frozenset[str] = _SUPPORTED_MODES
    _output_spec: OutputManifestSpec = _DEFAULT_OUTPUT_SPEC

    def __init__(self, registry: CapabilityRegistry | None = None) -> None:
        self._capability_registry = registry or build_default_capability_registry()

    def supports(self, task: str, model_family: str, execution_mode: str) -> bool:
        return (
            task in self._tasks
            and model_family in self._families
            and execution_mode in self._modes
        )

    def _run_preflight(
        self,
        recipe_id: str,
        capabilities: RecipeCapabilities,
        options: Mapping[str, Any],
        *,
        allow_execute: bool = False,
    ) -> dict[str, Any]:
        if not allow_execute and (bool(options.get("execute_training", False)) or options.get("plan_only") is False):
            raise StudioError(
                "DF618",
                f"Recipe '{recipe_id}' is plan_only and has no verified training executor yet; "
                "compile a plan for inspection or use a supported SFT/DPO/ORPO, VLM, or Whisper recipe.",
            )
        profile = _hardware_profile_from_capabilities(capabilities, options)
        res = self._capability_registry.evaluate_preflight(
            recipe_id,
            profile,
            requested_dtype=options.get("dtype"),
            requested_attn=options.get("attn_implementation"),
            estimated_memory_mb=options.get("estimated_memory_mb"),
            spdx_license=str(options.get("spdx_license", "Apache-2.0")),
            commercial_safe=bool(options.get("commercial_safe", True)),
            allow_experimental=bool(options.get("allow_experimental", False)),
            trust_remote_code=bool(options.get("trust_remote_code", False)),
            use_safetensors=bool(options.get("use_safetensors", True)),
        )
        if not res.allowed:
            raise StudioError("DF618", f"Preflight rejected {recipe_id}: {'; '.join(res.reasons)}")
        return res.to_dict()

    def _build_plan(
        self,
        *,
        recipe_id: str,
        task: str,
        model_family: str,
        bundle: Any,
        capabilities: RecipeCapabilities,
        options: Mapping[str, Any],
        plan_opts: dict[str, Any],
        script_text: str,
        execution_support: str | None = None,
        plan_only: bool | None = None,
        verification_status: str = "planned",
    ) -> JobPlan:
        digest = _bundle_digest(bundle, options)
        model_revision = str(options.get("model_revision") or "")
        effective_opts = {
            **plan_opts,
            "execution_support": self.execution_support if execution_support is None else execution_support,
            "plan_only": self.plan_only if plan_only is None else plan_only,
            "verification_status": verification_status,
        }
        return JobPlan(
            recipe_id=recipe_id,
            recipe_version=self.recipe_version,
            task=task,  # type: ignore[arg-type]
            model_family=model_family,
            bundle_id=_bundle_id(bundle, options),
            bundle_digest=digest,
            model_revision=model_revision,
            options=effective_opts,
            script_text=script_text,
            notebook_dict=None,
            uploads=(),
            readonly_mount_dirs=(),
            expected_outputs=self._output_spec,
            environment_lock=dict(capabilities.packages),
            allow_network=capabilities.allow_network,
            plan_digest=compute_plan_digest(
                dataset_digest=digest,
                recipe_id=recipe_id,
                recipe_version=self.recipe_version,
                model_revision=model_revision,
                options=effective_opts,
            ),
        )


class AdvancedTextRecipe(_MultimodalRecipeBase):
    """Compiler for DoRA/rsLoRA, KTO/SimPO, CPT, and GRPO Preview (0.5B-1B recommended)."""

    recipe_id = "llm.advanced.v1"
    _TASK_TO_RECIPE = {
        "text_dora_rslora": "llm.sft_dora_rslora.v1",
        "text_kto_simpo": "llm.pref_kto_simpo.v1",
        "text_cpt": "llm.cpt.v1",
        "text_grpo": "llm.rl_grpo.v1",
    }
    _tasks = frozenset(_TASK_TO_RECIPE.keys())
    _families = frozenset({"text_llm", "causal_lm"})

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
        task = str(options.get("task") or "text_dora_rslora")
        target_recipe_id = self._TASK_TO_RECIPE.get(task)
        if target_recipe_id is None:
            raise StudioError("DF618", f"Unsupported advanced text task: {task!r}")
        variant = str(options.get("variant") or options.get("adapter_method") or "").strip().lower()
        if task == "text_dora_rslora" and variant == "rslora":
            return self._compile_rslora(
                target_recipe_id=target_recipe_id,
                task=task,
                bundle=bundle,
                capabilities=capabilities,
                options=options,
            )
        if task == "text_dora_rslora" and variant not in {"", "dora", "lora"}:
            raise StudioError(
                "DF618",
                f"Unsupported text_dora_rslora variant {variant!r}; expected 'rslora', 'dora', 'lora', or empty.",
            )
        preflight = self._run_preflight(target_recipe_id, capabilities, options)
        base_model = str(options.get("base_model") or options.get("model_id") or "Qwen/Qwen2.5-0.5B-Instruct")
        model_revision = str(options.get("model_revision") or "")
        guards: list[str] = [
            f"trust_remote_code=False, use_safetensors=True, effective_backend={preflight['effective_backend']}",
        ]
        plan_opts: dict[str, Any] = {
            "base_model": base_model,
            "task": task,
            "preflight": preflight,
            "dtype": options.get("dtype") or preflight["recommended_dtype"],
            "attn_implementation": options.get("attn_implementation") or preflight["recommended_attn"],
        }
        body = [
            f"config = {{'recipe_id': {target_recipe_id!r}, 'dtype': {plan_opts['dtype']!r}, 'attn': {plan_opts['attn_implementation']!r}, 'trust_remote_code': TRUST_REMOTE_CODE, 'use_safetensors': USE_SAFETENSORS}}",
        ]
        if task == "text_grpo":
            plan_opts.update(
                {
                    "recommended_scale": "0.5B-1B",
                    "separate_rollout_backward": True,
                    "fp32_logprob_ratio_guard": True,
                    "nan_fail_fast_rollback": True,
                }
            )
            guards.append("GRPO Preview: prioritize 0.5B-1B before 1.5B on 8 GB; fp32 log-prob ratio + NaN/Inf fail-fast")
            body.append("config.update({'separate_rollout_backward': True, 'fp32_logprob_ratio_guard': True, 'nan_fail_fast_rollback': True})")
        script = _render_runner_script(
            recipe_id=target_recipe_id,
            model_id=base_model,
            model_revision=model_revision,
            plan_stage="compiled",
            required_outputs=self._output_spec.required_files,
            body_lines=body,
            extra_guard_comments=guards,
        )
        return self._build_plan(
            recipe_id=target_recipe_id,
            task=task,
            model_family="text_llm",
            bundle=bundle,
            capabilities=capabilities,
            options=options,
            plan_opts=plan_opts,
            script_text=script,
        )

    def _compile_rslora(
        self,
        *,
        target_recipe_id: str,
        task: str,
        bundle: Any,
        capabilities: RecipeCapabilities,
        options: Mapping[str, Any],
    ) -> JobPlan:
        capability_id = "llm.sft_rslora.v1"
        preflight = self._run_preflight(
            capability_id,
            capabilities,
            options,
            allow_execute=True,
        )
        base_model = str(options.get("base_model") or options.get("model_id") or "Qwen/Qwen2.5-0.5B-Instruct")
        model_revision = str(options.get("model_revision") or "")
        lora_r = _require_positive_int(options.get("lora_r", 8), "lora_r", minimum=1)
        lora_alpha = _require_finite_float(options.get("lora_alpha", 16), "lora_alpha", low=0.0, high=1024.0)
        lora_dropout = _require_finite_float(
            options.get("lora_dropout", 0.0), "lora_dropout", low=0.0, high=0.99, low_inclusive=True,
        )
        max_steps = _require_positive_int(options.get("max_steps", 1), "max_steps", minimum=1)
        learning_rate = _require_finite_float(options.get("learning_rate", 2e-4), "learning_rate", low=0.0, high=0.1)
        max_seq_length = _require_positive_int(options.get("max_seq_length", 256), "max_seq_length", minimum=8)
        max_new_tokens = _require_positive_int(options.get("max_new_tokens", 32), "max_new_tokens", minimum=1)
        seed = _require_positive_int(options.get("seed", 42), "seed", minimum=0)
        raw_targets = options.get("target_modules", ("q_proj", "v_proj"))
        if isinstance(raw_targets, str) or not raw_targets:
            raise StudioError("DF618", "target_modules must be a non-empty sequence of module names")
        target_modules = tuple(str(mod).strip() for mod in raw_targets if str(mod).strip())
        if not target_modules:
            raise StudioError("DF618", "target_modules must contain at least one non-empty module name")
        for mod in target_modules:
            check = check_tensor_surgery_allowed(mod, model_family="text_llm", operation="lora")
            if not check.allowed:
                raise StudioError("DF618", check.reason)

        dtype = str(options.get("dtype") or preflight["recommended_dtype"])
        attn_impl = str(options.get("attn_implementation") or preflight["recommended_attn"])
        effective_scaling = lora_alpha / math.sqrt(lora_r)
        digest = _bundle_digest(bundle, options)
        plan_opts: dict[str, Any] = {
            "base_model": base_model,
            "task": task,
            "variant": "rslora",
            "capability_id": capability_id,
            "preflight": preflight,
            "dtype": dtype,
            "attn_implementation": attn_impl,
            "use_rslora": True,
            "use_dora": False,
            "scaling_mode": "rank_stabilized",
            "effective_scaling": effective_scaling,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "target_modules": list(target_modules),
            "max_steps": max_steps,
            "learning_rate": learning_rate,
            "max_seq_length": max_seq_length,
            "max_new_tokens": max_new_tokens,
            "seed": seed,
            "release_tier": "experimental_opt_in",
            "hardware_verified": False,
        }
        effective_opts = {
            **plan_opts,
            "execution_support": "executable",
            "plan_only": False,
            "verification_status": "synthetic_verified",
        }
        plan_digest = compute_plan_digest(
            dataset_digest=digest,
            recipe_id=target_recipe_id,
            recipe_version=self.recipe_version,
            model_revision=model_revision,
            options=effective_opts,
        )
        script = _render_rslora_runner_script(
            recipe_id=target_recipe_id,
            capability_id=capability_id,
            model_id=base_model,
            model_revision=model_revision,
            bundle_digest=digest,
            plan_digest=plan_digest,
            dtype=dtype,
            attn_implementation=attn_impl,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            max_steps=max_steps,
            learning_rate=learning_rate,
            max_seq_length=max_seq_length,
            max_new_tokens=max_new_tokens,
            seed=seed,
            allow_network=capabilities.allow_network,
            required_outputs=self._output_spec.required_files,
        )
        return self._build_plan(
            recipe_id=target_recipe_id,
            task=task,
            model_family="text_llm",
            bundle=bundle,
            capabilities=capabilities,
            options=options,
            plan_opts=plan_opts,
            script_text=script,
            execution_support="executable",
            plan_only=False,
            verification_status="synthetic_verified",
        )


class EmbeddingContrastiveRecipe(_MultimodalRecipeBase):
    """DF-060 GA bi-encoder contrastive LoRA compiler (GradCache + hard-negative filter)."""

    recipe_id = "embedding.contrastive.v1"
    _tasks = frozenset({"embedding_contrastive"})
    _families = frozenset({"embedding"})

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
        preflight = self._run_preflight(self.recipe_id, capabilities, options)
        grad_cache = bool(options.get("grad_cache", True))
        if not grad_cache:
            raise StudioError(
                "DF618",
                "DF-060 embedding.contrastive.v1 requires grad_cache=True to prevent small-batch InfoNCE collapse",
            )
        fn_threshold = float(options.get("false_negative_cosine_threshold", 0.92))
        if not 0.5 <= fn_threshold <= 1.0:
            raise StudioError("DF618", "false_negative_cosine_threshold must be between 0.5 and 1.0")
        base_model = str(options.get("base_model") or options.get("model_id") or "BAAI/bge-small-en-v1.5")
        matryoshka_dims = list(options.get("matryoshka_dims") or [])
        plan_opts = {
            "base_model": base_model,
            "grad_cache": grad_cache,
            "false_negative_cosine_threshold": fn_threshold,
            "matryoshka_dims": matryoshka_dims,
            "preflight": preflight,
        }
        script = _render_runner_script(
            recipe_id=self.recipe_id,
            model_id=base_model,
            model_revision=str(options.get("model_revision") or ""),
            plan_stage="embedding_plan",
            required_outputs=self._output_spec.required_files,
            body_lines=[
                f"config = {{'grad_cache': True, 'false_negative_cosine_threshold': {fn_threshold!r}, 'matryoshka_dims': {matryoshka_dims!r}}}",
            ],
            extra_guard_comments=["GradCache enabled; hard-negative false-negative filtering active"],
        )
        return self._build_plan(
            recipe_id=self.recipe_id,
            task="embedding_contrastive",
            model_family="embedding",
            bundle=bundle,
            capabilities=capabilities,
            options=options,
            plan_opts=plan_opts,
            script_text=script,
        )


class TtsStyleAdaptRecipe(_MultimodalRecipeBase):
    """DF-062 Preview TTS voice/style adaptation (Kokoro-82M Apache-2.0)."""

    recipe_id = "audio.tts_style_adapt.v1"
    _tasks = frozenset({"audio_tts_style_adapt"})
    _families = frozenset({"tts"})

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
        preflight = self._run_preflight(self.recipe_id, capabilities, options)
        asr_sha = str(options.get("asr_evaluator_sha") or "").strip()
        if not asr_sha:
            raise StudioError(
                "DF618",
                "audio.tts_style_adapt.v1 requires pinned asr_evaluator_sha for roundtrip WER/CER verification",
            )
        base_model = str(options.get("base_model") or options.get("model_id") or "hexgrad/Kokoro-82M")
        plan_opts = {
            "base_model": base_model,
            "adaptation_mode": str(options.get("adaptation_mode") or "style_voicepack"),
            "asr_evaluator_sha": asr_sha,
            "sample_rate": int(options.get("sample_rate", 24000)),
            "preflight": preflight,
        }
        script = _render_runner_script(
            recipe_id=self.recipe_id,
            model_id=base_model,
            model_revision=str(options.get("model_revision") or ""),
            plan_stage="tts_style_adapt_plan",
            required_outputs=self._output_spec.required_files,
            body_lines=[
                f"config = {{'adaptation_mode': {plan_opts['adaptation_mode']!r}, 'asr_evaluator_sha': {asr_sha!r}, 'sample_rate': {plan_opts['sample_rate']}}}",
            ],
            extra_guard_comments=["Kokoro-82M (StyleTTS2+iSTFTNet, Apache-2.0) style/voice adaptation — not generic PEFT Linear LoRA"],
        )
        return self._build_plan(
            recipe_id=self.recipe_id,
            task="audio_tts_style_adapt",
            model_family="tts",
            bundle=bundle,
            capabilities=capabilities,
            options=options,
            plan_opts=plan_opts,
            script_text=script,
        )


class ImageDiffusionLoraRecipe(_MultimodalRecipeBase):
    """DF-061 Opt-In Experimental SD 1.5 512x512 LoRA compiler."""

    recipe_id = "image.diffusers_lora.v1"
    _tasks = frozenset({"image_diffusion_lora"})
    _families = frozenset({"image_diffusion"})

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
        base_model = str(options.get("base_model") or options.get("model_id") or "runwayml/stable-diffusion-v1-5")
        if "flux" in base_model.lower():
            raise StudioError("DF618", "Flux-schnell 12B training is blocked on 8 GB / 16 GB targets")
        preflight = self._run_preflight(self.recipe_id, capabilities, options)
        target_modules = tuple(options.get("target_modules") or ("to_q", "to_k", "to_v", "to_out.0"))
        for mod in target_modules:
            check = check_tensor_surgery_allowed(mod, model_family="image_diffusion", operation="lora")
            if not check.allowed:
                raise StudioError("DF618", check.reason)
        resolution = int(options.get("resolution", 512))
        plan_opts = {
            "base_model": base_model,
            "resolution": resolution,
            "target_modules": list(target_modules),
            "preflight": preflight,
        }
        script = _render_runner_script(
            recipe_id=self.recipe_id,
            model_id=base_model,
            model_revision=str(options.get("model_revision") or ""),
            plan_stage="image_diffusion_plan",
            required_outputs=self._output_spec.required_files,
            body_lines=[
                f"config = {{'resolution': {resolution}, 'target_modules': {list(target_modules)!r}}}",
            ],
            extra_guard_comments=["Opt-in experimental SD 1.5 LoRA; VAE/norm/adaLN/time_embed/cross_attn protected"],
        )
        return self._build_plan(
            recipe_id=self.recipe_id,
            task="image_diffusion_lora",
            model_family="image_diffusion",
            bundle=bundle,
            capabilities=capabilities,
            options=options,
            plan_opts=plan_opts,
            script_text=script,
        )


class VideoVlmLoraRecipe(_MultimodalRecipeBase):
    """DF-063 Opt-In Experimental Video QA VLM LoRA compiler (4-8 frames, <=30s)."""

    recipe_id = "video.vlm_sft_lora.v1"
    _tasks = frozenset({"video_qa_lora"})
    _families = frozenset({"video_vlm"})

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
        preflight = self._run_preflight(self.recipe_id, capabilities, options)
        num_frames = int(options.get("num_frames", 4))
        max_duration_sec = int(options.get("max_duration_sec", options.get("duration_seconds", 15)))
        if not 1 <= num_frames <= 8:
            raise StudioError("DF618", "video.vlm_sft_lora.v1 requires num_frames between 1 and 8")
        if not 1 <= max_duration_sec <= 30:
            raise StudioError("DF618", "video.vlm_sft_lora.v1 requires max_duration_sec between 1 and 30")
        base_model = str(options.get("base_model") or options.get("model_id") or "HuggingFaceTB/SmolVLM2-256M-Video-Instruct")
        do_image_splitting = bool(options.get("do_image_splitting", False))
        gradient_checkpointing = bool(options.get("gradient_checkpointing", True))
        plan_opts = {
            "base_model": base_model,
            "num_frames": num_frames,
            "max_duration_sec": max_duration_sec,
            "do_image_splitting": do_image_splitting,
            "gradient_checkpointing": gradient_checkpointing,
            "preflight": preflight,
        }
        script = _render_runner_script(
            recipe_id=self.recipe_id,
            model_id=base_model,
            model_revision=str(options.get("model_revision") or ""),
            plan_stage="video_qa_plan",
            required_outputs=self._output_spec.required_files,
            body_lines=[
                f"config = {{'num_frames': {num_frames}, 'max_duration_sec': {max_duration_sec}, 'do_image_splitting': {do_image_splitting!r}, 'gradient_checkpointing': {gradient_checkpointing!r}}}",
            ],
            extra_guard_comments=[
                "Opt-in experimental Video QA LoRA; temporal checks require motion threshold",
                "Default do_image_splitting=False + gradient_checkpointing=True prevents 20+ GiB OOM on 8 GB / 16 GB targets",
            ],
        )
        return self._build_plan(
            recipe_id=self.recipe_id,
            task="video_qa_lora",
            model_family="video_vlm",
            bundle=bundle,
            capabilities=capabilities,
            options=options,
            plan_opts=plan_opts,
            script_text=script,
        )


class VideoMotionLoraRecipe(_MultimodalRecipeBase):
    """DF-061/DF-063 Opt-In Experimental AnimateDiff + SD 1.5 motion LoRA compiler."""

    recipe_id = "video.diffusers_motion_lora.v1"
    _tasks = frozenset({"video_motion_lora"})
    _families = frozenset({"video_diffusion"})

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
        base_model = str(options.get("base_model") or options.get("model_id") or "guoyww/animatediff-motion-adapter-v1-5-2")
        lowered = base_model.lower()
        if "cogvideo" in lowered or "wan" in lowered:
            raise StudioError("DF618", "CogVideoX/Wan fine-tuning is blocked on 8 GB / 16 GB targets")
        preflight = self._run_preflight(self.recipe_id, capabilities, options)
        num_frames = int(options.get("num_frames", 8))
        resolution = int(options.get("resolution", 256))
        if not 1 <= num_frames <= 8:
            raise StudioError("DF618", "video.diffusers_motion_lora.v1 requires num_frames between 1 and 8")
        if resolution <= 0:
            raise StudioError("DF618", "video.diffusers_motion_lora.v1 requires positive resolution")
        plan_opts = {
            "base_model": base_model,
            "num_frames": num_frames,
            "resolution": resolution,
            "preflight": preflight,
        }
        script = _render_runner_script(
            recipe_id=self.recipe_id,
            model_id=base_model,
            model_revision=str(options.get("model_revision") or ""),
            plan_stage="video_motion_plan",
            required_outputs=self._output_spec.required_files,
            body_lines=[
                f"config = {{'num_frames': {num_frames}, 'resolution': {resolution}}}",
            ],
            extra_guard_comments=["Opt-in experimental AnimateDiff + SD 1.5 256x256 8-frame motion LoRA"],
        )
        return self._build_plan(
            recipe_id=self.recipe_id,
            task="video_motion_lora",
            model_family="video_diffusion",
            bundle=bundle,
            capabilities=capabilities,
            options=options,
            plan_opts=plan_opts,
            script_text=script,
        )
