from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

from dataforge_workbench.security.secrets import is_allowed_secret_slot

from .errors import ProtocolFault

PROTOCOL_VERSION = "dataforge.desktop.v1"
MAX_PAYLOAD_BYTES = 1024 * 1024
_REQUEST_METHODS = frozenset(
    {
        "health.ping",
        "workspace.check",
        "workspace.init",
        "source.ingest_file",
        "source.url.inspect",
        "source.url.ingest",
        "profile.list",
        "job.submit",
        "job.list_recent",
        "job.status",
        "job.cancel",
        "job.resume",
        "job.retry",
        "dataset.list",
        "dataset.search_names",
        "dataset.get",
        "dataset.rename",
        "dataset.page",
        "review.list",
        "review.get",
        "review.accept",
        "review.reject",
        "review.edit",
        "search.query",
        "export.prepare",
        "export.run",
        "diagnostics.status",
        "diagnostics.doctor",
        "diagnostics.verify",
        "diagnostics.fix_safe",
        "plugin.list",
        "plugin.developer_mode.set",
        "plugin.invoke",
        "plugin.repository.inspect",
        "plugin.repository.install",
        "plugin.capability.install",
        "plugin.install.status",
        "capability.path.set",
        "plugin.trust_revision",
        "plugin.set_enabled",
        "plugin.remove",
        "studio.overview",
        "studio.colab.status",
        "studio.colab.configure",
        "studio.colab.login",
        "studio.colab.specs",
        "studio.local.probe",
        "studio.dataset.import_pairs",
        "studio.pairs.list",
        "studio.pairs.add",
        "studio.pairs.delete",
        "studio.pairs.from_dataset",
        "studio.pairs.export_preference",
        "studio.eval.diff_runs",
        "studio.eval.run_rubric",
        "studio.eval.results.list",
        "studio.recipes.list",
        "studio.estimate_vram",
        "studio.export_training_preset",
        "studio.import_training_preset",
        "studio.bundles.list",
        "studio.bundles.get",
        "studio.bundles.register_asset",
        "studio.bundles.build",
        "studio.vlm.finetune.launch",
        "studio.whisper.finetune.launch",
        "studio.finetune.launch",
        "studio.steering.extract",
        "studio.steering.compare",
        "studio.adapter.compare",
        "studio.model.export",
        "studio.weights.inspect",
        "studio.weights.edit",
        "studio.weights.stream_bake",
        "studio.vector.inspect",
        "studio.vector.edit",
        "studio.colab.exec_cell",
        "studio.colab.download_file",
        "studio.colab.disconnect",
        "studio.notebook.export",
        "studio.runs.list",
        "studio.runs.cancel",
        "studio.hf.status",
        "studio.hf.auth",
        "studio.hf.search",
        "studio.hf.pull",
        "studio.hf.push",
        "studio.ssh.configure",
        "studio.ssh.probe",
        "studio.kaggle.configure",
        "studio.kaggle.probe",
        "studio.kaggle.poll_run",
        "studio.kaggle.reattach_run",
        "secrets.status",
        "secrets.set",
        "secrets.delete",
        "labs.list",
        "labs.invoke",
        "pro.multiworker.status",
        "pro.sandbox.policy_get",
        "pro.sandbox.audit_list",
        "pro.sandbox.exec",
        "benchmark.settings_finder",
        "benchmark.quant_plan",
        "benchmark.mlx_eval",
        "benchmark.moe_cache_eval",
        "benchmark.pareto_eval",
        "benchmark.lora_merge",
        "shutdown",
    }
)
_PAYLOAD_KEYS = {
    "health.ping": frozenset(),
    "workspace.check": frozenset({"workspace"}),
    "workspace.init": frozenset({"workspace"}),
    "source.ingest_file": frozenset({"workspace", "source"}),
    "source.url.inspect": frozenset({"workspace", "url"}),
    "source.url.ingest": frozenset({"workspace", "url"}),
    "profile.list": frozenset({"suffix"}),
    "job.submit": frozenset({"workspace", "materialization_id", "profile"}),
    "job.list_recent": frozenset({"workspace"}),
    "job.status": frozenset({"workspace", "job_id"}),
    "job.cancel": frozenset({"workspace", "job_id"}),
    "job.resume": frozenset({"workspace", "job_id"}),
    "job.retry": frozenset({"workspace", "job_id"}),
    "dataset.list": frozenset({"workspace", "limit", "cursor"}),
    "dataset.search_names": frozenset({"workspace", "query", "limit", "cursor"}),
    "dataset.get": frozenset({"workspace", "manifest_artifact_id"}),
    "dataset.rename": frozenset({"workspace", "manifest_artifact_id", "display_name"}),
    "dataset.page": frozenset({"workspace", "manifest_artifact_id", "split", "limit", "cursor"}),
    "review.list": frozenset({"workspace", "state", "limit", "cursor"}),
    "review.get": frozenset({"workspace", "review_id"}),
    "review.accept": frozenset({"workspace", "review_id", "expected_version"}),
    "review.reject": frozenset({"workspace", "review_id", "expected_version", "reason_code"}),
    "review.edit": frozenset({"workspace", "review_id", "expected_version", "input"}),
    "search.query": frozenset({"workspace", "manifest_artifact_id", "manifest_content_hash", "query", "limit", "cursor"}),
    "export.prepare": frozenset({"workspace", "manifest_artifact_id", "manifest_content_hash"}),
    "export.run": frozenset({"workspace", "manifest_artifact_id", "manifest_content_hash", "destination_root"}),
    "diagnostics.status": frozenset({"workspace"}),
    "diagnostics.doctor": frozenset({"workspace"}),
    "diagnostics.verify": frozenset({"workspace", "kind", "identifier"}),
    "diagnostics.fix_safe": frozenset({"workspace", "confirmation", "expected_count"}),
    "plugin.list": frozenset(),
    "plugin.developer_mode.set": frozenset({"enabled", "confirmation"}),
    "plugin.invoke": frozenset({"plugin_id", "payload"}),
    "plugin.repository.inspect": frozenset({"repository_url"}),
    "plugin.repository.install": frozenset({"repository_url", "revision", "manifest_sha256", "tree_sha256", "confirmation"}),
    "plugin.capability.install": frozenset({"capability", "network_consent", "confirmation"}),
    "plugin.install.status": frozenset({"install_id"}),
    "capability.path.set": frozenset({"key", "path"}),
    "plugin.trust_revision": frozenset({"plugin_id", "repository_url", "revision", "confirmation"}),
    "plugin.set_enabled": frozenset({"plugin_id", "enabled"}),
    "plugin.remove": frozenset({"plugin_id", "confirmation"}),
    "studio.overview": frozenset({"workspace"}),
    "studio.colab.status": frozenset({"workspace"}),
    "studio.colab.configure": frozenset({"workspace"}),
    "studio.colab.login": frozenset({"workspace", "client_id", "client_id_file"}),
    "studio.colab.specs": frozenset({"workspace"}),
    "studio.local.probe": frozenset({"workspace"}),
    "studio.dataset.import_pairs": frozenset({"workspace", "source", "display_name"}),
    "studio.pairs.list": frozenset({"workspace", "trait"}),
    "studio.pairs.add": frozenset({"workspace", "trait", "prompt", "positive_response", "negative_response"}),
    "studio.pairs.delete": frozenset({"workspace", "pair_id"}),
    "studio.pairs.from_dataset": frozenset({"workspace", "manifest_artifact_id", "trait"}),
    "studio.pairs.export_preference": frozenset({"workspace"}),
    "studio.eval.diff_runs": frozenset({"workspace", "run_ids"}),
    "studio.eval.run_rubric": frozenset({"workspace", "rubric"}),
    "studio.eval.results.list": frozenset({"workspace"}),
    "studio.recipes.list": frozenset({"workspace"}),
    "studio.estimate_vram": frozenset({"base_model"}),
    "studio.export_training_preset": frozenset(),
    "studio.import_training_preset": frozenset({"preset_json"}),
    "studio.bundles.list": frozenset({"workspace"}),
    "studio.bundles.get": frozenset({"workspace", "bundle_id"}),
    "studio.bundles.register_asset": frozenset({"workspace", "source_path", "media_type"}),
    "studio.bundles.build": frozenset({"workspace", "modality", "samples"}),
    "studio.vlm.finetune.launch": frozenset({"workspace", "bundle_id", "base_model"}),
    "studio.whisper.finetune.launch": frozenset({"workspace", "bundle_id", "base_model"}),
    "studio.finetune.launch": frozenset(
        {
            "workspace",
            "base_model",
            "manifest_artifact_id",
            "epochs",
            "lora_r",
            "learning_rate",
            "runtime_spec",
            "execution_mode",
            "vaccine_vector_id",
        }
    ),
    "studio.steering.extract": frozenset(
        {"workspace", "base_model", "trait", "layer_fraction", "runtime_spec", "execution_mode"}
    ),
    "studio.steering.compare": frozenset(
        {"workspace", "vector_id", "prompt", "alpha", "bake_mode", "execution_mode"}
    ),
    "studio.adapter.compare": frozenset(
        {"workspace", "run_id", "prompt", "runtime_spec", "execution_mode"}
    ),
    "studio.model.export": frozenset(
        {"workspace", "export_format", "bake_mode", "alpha", "runtime_spec", "execution_mode"}
    ),
    "studio.weights.inspect": frozenset({"workspace"}),
    "studio.weights.edit": frozenset({"workspace", "output_name", "global_scale"}),
    "studio.weights.stream_bake": frozenset({"workspace", "source_path", "mode"}),
    "studio.vector.inspect": frozenset({"workspace", "vector_id"}),
    "studio.vector.edit": frozenset({"workspace", "vector_id", "scale", "normalize"}),
    "studio.colab.exec_cell": frozenset({"workspace", "code"}),
    "studio.colab.download_file": frozenset({"workspace", "remote_path", "destination"}),
    "studio.colab.disconnect": frozenset({"workspace"}),
    "studio.notebook.export": frozenset({"workspace", "base_model"}),
    "studio.runs.list": frozenset({"workspace"}),
    "studio.runs.cancel": frozenset({"workspace", "run_id"}),
    "studio.hf.status": frozenset({"workspace"}),
    "studio.hf.auth": frozenset({"workspace", "action"}),
    "studio.hf.search": frozenset({"workspace", "query"}),
    "studio.hf.pull": frozenset({"workspace", "repo_id", "revision"}),
    "studio.hf.push": frozenset({"workspace", "repo_id", "artifact_kind", "confirmation"}),
    "studio.ssh.configure": frozenset({"workspace"}),
    "studio.ssh.probe": frozenset({"workspace"}),
    "studio.kaggle.configure": frozenset({"workspace"}),
    "studio.kaggle.probe": frozenset({"workspace"}),
    "studio.kaggle.poll_run": frozenset({"workspace", "run_id"}),
    "studio.kaggle.reattach_run": frozenset({"workspace", "run_id"}),
    "secrets.status": frozenset({"workspace"}),
    "secrets.set": frozenset({"workspace", "slot", "value"}),
    "secrets.delete": frozenset({"workspace", "slot"}),
    "labs.list": frozenset(),
    "labs.invoke": frozenset({"module"}),
    "pro.multiworker.status": frozenset({"workspace"}),
    "pro.sandbox.policy_get": frozenset(),
    "pro.sandbox.audit_list": frozenset(),
    "pro.sandbox.exec": frozenset({"workspace", "command"}),
    "benchmark.settings_finder": frozenset(),
    "benchmark.quant_plan": frozenset(),
    "benchmark.mlx_eval": frozenset(),
    "benchmark.moe_cache_eval": frozenset(),
    "benchmark.pareto_eval": frozenset(),
    "benchmark.lora_merge": frozenset(),
    "shutdown": frozenset(),
}
_FINETUNE_PHASE_ONE_KEYS = frozenset({
    "training_objective", "beta", "preference_source", "pair_trait_filter",
    "resume_from_checkpoint", "colab_gpu_fallback_order",
})
_OPTIONAL_PAYLOAD_KEYS: dict[str, frozenset[str]] = {
    "studio.colab.configure": frozenset(
        {
            "client_id",
            "default_spec",
            "execution_mode",
            "allow_gpu_fallback",
            "local_python",
            "local_device",
            "idle_timeout_minutes",
            "colab_gpu_fallback_order",
        }
    ),
    "studio.colab.exec_cell": frozenset({"execution_mode", "runtime_spec", "timeout_s", "reset_runtime", "allow_create"}),
    "studio.colab.download_file": frozenset({"expected_sha256", "expected_size_bytes", "timeout_s"}),
    "studio.colab.disconnect": frozenset({"suppress_errors"}),
    "studio.notebook.export": frozenset(
        {
            "manifest_artifact_id",
            "epochs",
            "lora_r",
            "learning_rate",
            "runtime_spec",
            "vaccine_vector_id",
            "lisa_layers",
            "scratchpad_code",
            "pro_config",
        }
    ) | _FINETUNE_PHASE_ONE_KEYS,
    "studio.local.probe": frozenset({"python_executable"}),
    "studio.finetune.launch": frozenset({"lisa_layers", "pro_config", "model_revision"}) | _FINETUNE_PHASE_ONE_KEYS,
    "studio.pairs.export_preference": frozenset({"trait", "output_name"}),
    "studio.eval.diff_runs": frozenset({"metrics"}),
    "studio.eval.run_rubric": frozenset({
        "suite_name", "run_id", "adapter_path", "samples", "execution_mode", "runtime_spec",
    }),
    "studio.eval.results.list": frozenset({"limit", "run_id"}),
    "studio.recipes.list": frozenset(),
    "studio.estimate_vram": frozenset({
        "objective", "target_family", "batch_size", "max_seq_length", "lora_r", "quantization_mode",
        "gradient_checkpointing", "available_vram_gb", "pro_config", "max_pixels", "known_model_params_b",
    }),
    "studio.export_training_preset": frozenset({
        "pro_config", "name", "target_family", "notes", "hyperparameters",
    }),
    "studio.bundles.list": frozenset({"modality", "limit"}),
    "studio.bundles.get": frozenset({
        "verify", "preview_asset_digest", "preview_max_bytes", "include_waveform",
        "waveform_bins", "include_held_out_samples",
    }),
    "studio.bundles.register_asset": frozenset({"metadata", "rights", "parent_digest", "transform_fingerprint"}),
    "studio.bundles.build": frozenset({"shard_size"}),
    "studio.vlm.finetune.launch": frozenset(
        {
            "output_name",
            "epochs",
            "lora_r",
            "lora_alpha",
            "learning_rate",
            "batch_size",
            "max_seq_length",
            "min_pixels",
            "max_pixels",
            "load_in_4bit",
            "model_revision",
            "execution_mode",
            "runtime_spec",
            "allow_unsloth_lgpl",
            "async_mode",
            "pro_config",
        }
    ),
    "studio.whisper.finetune.launch": frozenset({
        "output_name", "epochs", "lora_r", "lora_alpha", "learning_rate", "batch_size",
        "language", "task", "max_duration_ms", "load_in_4bit", "model_revision",
        "execution_mode", "runtime_spec", "async_mode", "pro_config",
    }),
    "studio.steering.compare": frozenset({"prompts"}),
    "studio.adapter.compare": frozenset({"prompts"}),
    "studio.model.export": frozenset({"run_id", "vector_id", "output_name"}),
    "studio.weights.inspect": frozenset({"run_id", "path"}),
    "studio.weights.edit": frozenset({"run_id", "path", "layer_scales", "zero_modules"}),
    "studio.weights.stream_bake": frozenset(
        {
            "vector_id", "output_name", "alpha", "layer_indices", "target_submodules",
            "layer_scale", "preserve_norm", "head_surgery", "subspace_directions",
        }
    ),
    "studio.vector.edit": frozenset(
        {"new_trait_name", "clamp_abs", "zero_neuron_indices", "keep_top_k"}
    ),
    "studio.hf.status": frozenset({"verify"}),
    "studio.hf.auth": frozenset({"token"}),
    "studio.hf.search": frozenset({"kind", "limit", "safetensors_only"}),
    "studio.hf.pull": frozenset({"kind", "files"}),
    "studio.hf.push": frozenset(
        {
            "run_id",
            "vector_id",
            "source_path",
            "private",
            "license",
            "commit_message",
            "branch",
        }
    ),
    "studio.ssh.configure": frozenset(
        {
            "host_id",
            "hostname",
            "port",
            "username",
            "remote_work_dir",
            "remote_python",
            "host_key_policy",
            "known_hosts_path",
            "connect_timeout_s",
            "set_as_default_mode",
        }
    ),
    "studio.ssh.probe": frozenset({"host_id"}),
    "studio.kaggle.configure": frozenset(
        {
            "username",
            "default_spec",
            "dataset_slug",
            "kernel_slug",
            "enable_internet",
            "max_wall_clock_seconds",
            "poll_interval_seconds",
            "set_as_default_mode",
        }
    ),
    "secrets.status": frozenset({"slot"}),
    "labs.list": frozenset({"category", "workspace"}),
    "labs.invoke": frozenset({"workspace", "action", "params"}),
    "pro.sandbox.policy_get": frozenset({"workspace"}),
    "pro.sandbox.audit_list": frozenset({"workspace", "limit"}),
    "pro.sandbox.exec": frozenset({"dry_run", "network_policy"}),
    "benchmark.settings_finder": frozenset({"workspace", "available_vram_gb", "model_params_b", "objective"}),
    "benchmark.quant_plan": frozenset({"workspace", "base_model", "available_vram_gb", "target_format", "model_params_b"}),
    "benchmark.mlx_eval": frozenset({"workspace", "model", "kv_cache", "dry_run"}),
    "benchmark.moe_cache_eval": frozenset({"workspace", "model", "dry_run", "trace_expert_ids", "expert_size_bytes", "fast_tier_slots", "ram_tier_slots"}),
    "benchmark.pareto_eval": frozenset({"workspace", "candidates", "dry_run"}),
    "benchmark.lora_merge": frozenset({"workspace", "method", "adapters", "weights", "dry_run", "steps", "matrices", "task_deltas"}),
}
_PATH_FIELDS = frozenset({"workspace", "source", "destination_root", "destination", "path", "source_path"})
_IDENTIFIER_FIELDS = frozenset({"materialization_id", "job_id"})
_CANONICAL_UUID = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
_CONFIRMATIONS = {
    "diagnostics.fix_safe": "REVALIDATE_STALE_CACHE_MAPPINGS",
    "plugin.developer_mode.set": "OWNER_CONFIRMED_DEVELOPER_MODE",
    "plugin.repository.install": "INSTALL_PINNED_PLUGIN_REVISION",
    "plugin.capability.install": "INSTALL_FIRST_PARTY_CAPABILITY",
    "plugin.trust_revision": "TRUST_EXACT_PLUGIN_REVISION",
    "plugin.remove": "REMOVE_PLUGIN_RUNTIME_ONLY",
    "studio.hf.push": "PUSH_HUGGINGFACE_HUB",
}


@dataclass(frozen=True)
class DesktopRequest:
    request_id: str
    method: str
    payload: dict[str, object]


def encode_frame(payload: bytes) -> bytes:
    size = len(payload)
    if size == 0:
        raise ProtocolFault("DF615")
    if size > MAX_PAYLOAD_BYTES:
        raise ProtocolFault("DF616")
    return size.to_bytes(4, "big", signed=False) + payload


def _read_exact(stream: BinaryIO, size: int, *, boundary: bool) -> bytes | None:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            if boundary and not chunks:
                return None
            raise ProtocolFault("DF615")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(stream: BinaryIO) -> bytes | None:
    prefix = _read_exact(stream, 4, boundary=True)
    if prefix is None:
        return None
    size = int.from_bytes(prefix, "big", signed=False)
    if size == 0:
        raise ProtocolFault("DF615")
    if size > MAX_PAYLOAD_BYTES:
        raise ProtocolFault("DF616")
    payload = _read_exact(stream, size, boundary=False)
    assert payload is not None
    return payload


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ValueError("non-finite number")


def decode_payload(payload: bytes) -> dict[str, object]:
    if not payload or len(payload) > MAX_PAYLOAD_BYTES:
        raise ProtocolFault("DF615" if not payload else "DF616")
    try:
        decoded = payload.decode("utf-8", errors="strict")
        value = json.loads(
            decoded,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError):
        raise ProtocolFault("DF617") from None
    if not isinstance(value, dict):
        raise ProtocolFault("DF618")
    return value


def _decimal_int(value: str, max_digits: int) -> int:
    if len(value) > max_digits or not (value.isascii() and value.isdigit()):
        raise ProtocolFault("DF618")
    try:
        return int(value)
    except (ValueError, OverflowError):
        raise ProtocolFault("DF618") from None


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number")
    return number


def parse_studio_json(value: object) -> object:
    if not isinstance(value, str):
        raise ProtocolFault("DF618")
    try:
        return json.loads(
            value, object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant, parse_float=_finite_float,
        )
    except (ValueError, RecursionError):
        raise ProtocolFault("DF618") from None


def parse_studio_fallback_order(value: object) -> tuple[str, ...]:
    from dataforge_workbench.studio.models import (
        StudioError,
        normalize_colab_fallback_order,
    )

    order = parse_studio_json(value)
    if not isinstance(order, list):
        raise ProtocolFault("DF618")
    try:
        return normalize_colab_fallback_order(order)
    except StudioError:
        raise ProtocolFault("DF618") from None


def parse_studio_beta(value: str) -> float:
    try:
        beta = _finite_float(value)
    except (ValueError, TypeError, OverflowError):
        raise ProtocolFault("DF618") from None
    if not 0.01 <= beta <= 5.0:
        raise ProtocolFault("DF618")
    return beta


def _validate_studio_phase_one(method: str, payload: dict[str, object]) -> None:
    from dataforge_workbench.studio.eval_lab import validate_eval_adapter_path
    from dataforge_workbench.studio.models import (
        StudioError,
        require_text,
        validate_checkpoint_path,
    )

    try:
        if payload.get("training_objective", "") not in ("", "sft", "dpo", "orpo"):
            raise ProtocolFault("DF618")
        if payload.get("preference_source", "") not in ("", "pairs", "dataset"):
            raise ProtocolFault("DF618")
        if beta := payload.get("beta"):
            parse_studio_beta(str(beta))
        if order := payload.get("colab_gpu_fallback_order"):
            parse_studio_fallback_order(order)
        if checkpoint := payload.get("resume_from_checkpoint"):
            validate_checkpoint_path(str(checkpoint))
        if str(payload.get("pair_trait_filter") or "").strip():
            require_text(payload["pair_trait_filter"], "pair_trait_filter", max_chars=128)

        if method == "studio.eval.diff_runs":
            run_ids = parse_studio_json(payload["run_ids"])
            metrics = parse_studio_json(payload["metrics"]) if payload.get("metrics") else []
            if not isinstance(run_ids, list) or len(run_ids) < 2 or not isinstance(metrics, list):
                raise ProtocolFault("DF618")
            for item in (*run_ids, *metrics):
                require_text(item, "run_id or metric", max_chars=128)
        elif method == "studio.eval.run_rubric":
            rubric = parse_studio_json(payload["rubric"])
            if not isinstance(rubric, dict) or not (
                (isinstance(rubric.get("rules"), list) and rubric["rules"])
                or (isinstance(rubric.get("rubric_id"), str) and rubric["rubric_id"].strip())
            ):
                raise ProtocolFault("DF618")
            samples = parse_studio_json(payload["samples"]) if payload.get("samples") else []
            if not isinstance(samples, list) or not all(isinstance(sample, dict) for sample in samples):
                raise ProtocolFault("DF618")
            adapter_path = str(payload.get("adapter_path") or "")
            if adapter_path:
                validate_eval_adapter_path(adapter_path)
            if not (samples or adapter_path or str(payload.get("run_id") or "").strip()):
                raise ProtocolFault("DF618")
    except StudioError:
        raise ProtocolFault("DF618") from None


def _validate_studio_multimodal(method: str, payload: dict[str, object]) -> None:
    from dataforge_workbench.security.supply_chain import validate_hf_revision
    from dataforge_workbench.studio.models import StudioError, has_parent_traversal

    try:
        if method == "studio.bundles.register_asset":
            source_path = str(payload.get("source_path") or "")
            if has_parent_traversal(source_path):
                raise ProtocolFault("DF618")
            for json_key in ("metadata", "rights"):
                raw_json = str(payload.get(json_key) or "").strip()
                if raw_json:
                    parsed = parse_studio_json(raw_json)
                    if not isinstance(parsed, dict):
                        raise ProtocolFault("DF618")
        elif method == "studio.bundles.build":
            modality = str(payload.get("modality") or "")
            if modality not in {"text", "vlm", "audio_stt"}:
                raise ProtocolFault("DF618")
            samples = parse_studio_json(payload["samples"])
            if not isinstance(samples, list) or not samples or not all(isinstance(s, dict) for s in samples):
                raise ProtocolFault("DF618")
            if (raw_shard := str(payload.get("shard_size") or "").strip()) and not 1 <= _decimal_int(raw_shard, 7):
                raise ProtocolFault("DF618")
        elif method == "studio.bundles.list":
            modality = str(payload.get("modality") or "").strip()
            if modality and modality not in {"text", "vlm", "audio_stt"}:
                raise ProtocolFault("DF618")
        elif method == "studio.bundles.get":
            verify = str(payload.get("verify") or "")
            if verify and verify not in {"true", "false"}:
                raise ProtocolFault("DF618")
            if "preview_asset_digest" in payload and not re.fullmatch(
                r"sha256:[0-9a-fA-F]{64}", str(payload["preview_asset_digest"])
            ):
                raise ProtocolFault("DF618")
            for key in ("include_waveform", "include_held_out_samples"):
                if key in payload and payload[key] not in ("true", "false"):
                    raise ProtocolFault("DF618")
            for key, minimum, maximum in (
                ("preview_max_bytes", 1, 262_144),
                ("waveform_bins", 8, 512),
            ):
                if key in payload and not minimum <= _decimal_int(str(payload[key]), len(str(maximum))) <= maximum:
                    raise ProtocolFault("DF618")
        elif method == "studio.vlm.finetune.launch":
            if (output_name := str(payload.get("output_name") or "").strip()) and (
                len(output_name) > 128 or has_parent_traversal(output_name) or "/" in output_name or "\\" in output_name
            ):
                raise ProtocolFault("DF618")
            if raw_rev := str(payload.get("model_revision") or "").strip():
                validate_hf_revision(raw_rev, required=False)
            for flag_key in ("load_in_4bit", "allow_unsloth_lgpl", "async_mode"):
                flag_val = str(payload.get(flag_key) or "")
                if flag_val and flag_val not in {"true", "false"}:
                    raise ProtocolFault("DF618")
            int_bounds = {
                "lora_alpha": (1, 1024),
                "batch_size": (1, 128),
                "max_seq_length": (128, 131_072),
                "min_pixels": (256, 16_777_216),
                "max_pixels": (256, 16_777_216),
            }
            for int_key, (low, high) in int_bounds.items():
                if (raw_val := str(payload.get(int_key) or "").strip()) and not (
                    low <= _decimal_int(raw_val, 8) <= high
                ):
                    raise ProtocolFault("DF618")
    except StudioError:
        raise ProtocolFault("DF618") from None


def parse_stream_bake_options(
    payload: dict[str, object],
) -> tuple[bool, dict[str, object] | None, list[list[float]] | None]:
    preserve = payload.get("preserve_norm", "")
    if preserve not in ("", "true", "false"):
        raise ProtocolFault("DF618")

    heads = None
    raw_heads = payload.get("head_surgery", "")
    if raw_heads != "":
        heads = parse_studio_json(raw_heads)
        if not isinstance(heads, dict) or heads.keys() != {"num_heads", "protected_heads"}:
            raise ProtocolFault("DF618")
        count, protected = heads["num_heads"], heads["protected_heads"]
        if (
            type(count) is not int or count < 2
            or not isinstance(protected, list)
            or any(type(h) is not int or not 0 <= h < count for h in protected)
            or len(set(protected)) >= count
        ):
            raise ProtocolFault("DF618")

    directions = None
    raw_directions = payload.get("subspace_directions", "")
    if raw_directions != "":
        directions = parse_studio_json(raw_directions)
        if not isinstance(directions, list) or len(directions) < 2:
            raise ProtocolFault("DF618")
        for row in directions:
            if (
                not isinstance(row, list) or not row or len(row) != len(directions[0])
                or any(type(x) not in (int, float) for x in row)
                or not any(row)
            ):
                raise ProtocolFault("DF618")
    return preserve == "true", heads, directions


def _is_optional_empty_field(
    method: str,
    key: str,
    request_payload: dict[str, object],
    optional_keys: frozenset[str],
) -> bool:
    return (
        key in {"cursor", "state"}
        or (key == "display_name" and method == "dataset.rename")
        or (
            method == "studio.colab.configure"
            and key in {"client_id", "local_python", "local_device", "idle_timeout_minutes"}
        )
        or (
            method == "studio.colab.exec_cell"
            and key in {"execution_mode", "runtime_spec", "timeout_s", "reset_runtime", "allow_create"}
        )
        or (
            method == "studio.colab.download_file"
            and key in {"expected_sha256", "expected_size_bytes", "timeout_s"}
        )
        or (method == "studio.colab.disconnect" and key == "suppress_errors")
        or (
            method == "studio.notebook.export"
            and key
            in {
                "manifest_artifact_id",
                "epochs",
                "lora_r",
                "learning_rate",
                "lisa_layers",
                "scratchpad_code",
            }
        )
        or (method == "studio.local.probe" and key == "python_executable")
        or (method == "studio.finetune.launch" and key == "lisa_layers")
        or (method == "studio.export_training_preset" and key in {"name", "notes"})
        or (
            method == "studio.whisper.finetune.launch"
            and key in {"output_name", "language", "model_revision"}
        )
        or key in _FINETUNE_PHASE_ONE_KEYS
        or (
            method == "studio.finetune.launch"
            and key == "manifest_artifact_id"
            and request_payload.get("training_objective") in ("dpo", "orpo")
            and request_payload.get("preference_source", "") in ("", "pairs")
        )
        or (
            method in {
                "studio.pairs.export_preference", "studio.eval.diff_runs",
                "studio.eval.run_rubric", "studio.eval.results.list",
                "studio.bundles.list", "studio.bundles.get",
                "studio.bundles.register_asset", "studio.bundles.build",
                "studio.vlm.finetune.launch",
            }
            and key in optional_keys and key != "limit"
        )
        or (method == "studio.colab.login" and key in {"client_id", "client_id_file"})
        or (method == "studio.dataset.import_pairs" and key == "display_name")
        or (method == "studio.pairs.list" and key == "trait")
        or (
            method in {"studio.weights.inspect", "studio.weights.edit"}
            and key in {"run_id", "path", "layer_scales", "zero_modules"}
        )
        or (
            method == "studio.weights.stream_bake"
            and key in optional_keys
        )
        or (
            method == "studio.vector.edit"
            and key in {"new_trait_name", "clamp_abs", "zero_neuron_indices", "keep_top_k"}
        )
        or (
            method in {"studio.steering.compare", "studio.adapter.compare"}
            and (
                key == "prompts"
                or (key == "prompt" and bool(request_payload.get("prompts")))
            )
        )
        or (
            method == "studio.model.export"
            and key in {"run_id", "vector_id", "output_name"}
        )
        or (method == "studio.hf.status" and key == "verify")
        or (method == "studio.hf.auth" and key == "token")
        or (method == "studio.hf.search" and key in {"kind", "safetensors_only"})
        or (method == "studio.hf.pull" and key in {"kind", "files"})
        or (
            method == "studio.hf.push"
            and key
            in {"run_id", "vector_id", "source_path", "private", "license", "commit_message", "branch"}
        )
        or (
            method.startswith("studio.")
            and key in {"vaccine_vector_id", "runtime_spec", "execution_mode"}
        )
        or (
            method == "studio.ssh.configure"
            and key
            in {
                "host_id",
                "hostname",
                "port",
                "username",
                "remote_work_dir",
                "remote_python",
                "host_key_policy",
                "known_hosts_path",
                "connect_timeout_s",
                "set_as_default_mode",
            }
        )
        or (method == "studio.ssh.probe" and key == "host_id")
        or (method == "secrets.status" and key == "slot")
    )


def _validate_studio_field(method: str, key: str, item: str) -> None:
    if method == "studio.finetune.launch" and key == "model_revision" and not re.fullmatch("[0-9a-f]{40}", item):
        raise ProtocolFault("DF618")
    if key == "execution_mode" and item and item not in {"colab_api", "notebook_fallback", "local", "local_mlx", "ssh_remote", "kaggle_api"}:
        raise ProtocolFault("DF618")
    if key == "local_device" and item and item not in {"auto", "cuda", "mps", "cpu"}:
        raise ProtocolFault("DF618")
    if key == "lisa_layers" and item and (not item.isdecimal() or not 0 <= _decimal_int(item, 2) <= 64):
        raise ProtocolFault("DF618")
    if key == "idle_timeout_minutes" and item and (not item.isdecimal() or not 0 <= _decimal_int(item, 3) <= 240):
        raise ProtocolFault("DF618")
    if key == "timeout_s" and item and (not item.isdecimal() or not 5 <= _decimal_int(item, 3) <= 600):
        raise ProtocolFault("DF618")
    if key in {"reset_runtime", "suppress_errors"} and item and item not in {"true", "false"}:
        raise ProtocolFault("DF618")
    if key == "bake_mode" and item not in {"none", "orthogonalize", "bias_shift"}:
        raise ProtocolFault("DF618")
    if method == "studio.weights.stream_bake" and key == "mode" and item not in {"orthogonalize", "bias_shift", "layer_scale"}:
        raise ProtocolFault("DF618")
    if key == "epochs" and (item or method not in {"studio.notebook.export", "studio.vlm.finetune.launch"}) and (not item.isdecimal() or not 1 <= _decimal_int(item, 2) <= 20):
        raise ProtocolFault("DF618")
    if key == "lora_r" and method != "studio.estimate_vram" and (item or method not in {"studio.notebook.export", "studio.vlm.finetune.launch"}) and (not item.isdecimal() or _decimal_int(item, 3) not in {4, 8, 16, 32, 64, 128}):
        raise ProtocolFault("DF618")
    if key in {"learning_rate", "layer_fraction", "alpha", "global_scale", "scale", "layer_scale"} and item:
        try:
            if not math.isfinite(float(item)):
                raise ProtocolFault("DF618")
        except ValueError:
            raise ProtocolFault("DF618") from None
    if key == "layer_indices" and item:
        try:
            loaded_layers = json.loads(item)
        except (json.JSONDecodeError, TypeError, ValueError):
            raise ProtocolFault("DF618") from None
        if not isinstance(loaded_layers, list) or not all(
            isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in loaded_layers
        ):
            raise ProtocolFault("DF618")
    if key == "target_submodules" and item:
        try:
            loaded_subs = json.loads(item)
        except (json.JSONDecodeError, TypeError, ValueError):
            raise ProtocolFault("DF618") from None
        if not isinstance(loaded_subs, list) or not loaded_subs or not all(
            isinstance(s, str) and bool(s.strip()) for s in loaded_subs
        ):
            raise ProtocolFault("DF618")
    if key == "normalize" and item not in {"true", "false"}:
        raise ProtocolFault("DF618")
    if key == "clamp_abs" and item:
        try:
            if float(item) <= 0:
                raise ProtocolFault("DF618")
        except ValueError:
            raise ProtocolFault("DF618") from None
    if key == "keep_top_k" and item and (not item.isdecimal() or _decimal_int(item, 10) < 1):
        raise ProtocolFault("DF618")
    if method == "studio.hf.status" and key == "verify" and item and item not in {"true", "false"}:
        raise ProtocolFault("DF618")
    if method == "studio.hf.auth" and key == "action" and item not in {"set", "clear", "verify"}:
        raise ProtocolFault("DF618")
    if method == "studio.hf.search" and key == "safetensors_only" and item and item not in {"true", "false"}:
        raise ProtocolFault("DF618")
    if method == "studio.hf.push":
        if key == "artifact_kind" and item not in {"lora_adapter", "steering_vector", "gguf", "hf_merged"}:
            raise ProtocolFault("DF618")
        if key == "private" and item and item not in {"true", "false"}:
            raise ProtocolFault("DF618")
    if method == "studio.ssh.configure":
        if key == "host_key_policy" and item and item not in {"strict", "accept_new"}:
            raise ProtocolFault("DF618")
        if key == "port" and item and (not item.isdecimal() or not 1 <= _decimal_int(item, 5) <= 65535):
            raise ProtocolFault("DF618")
        if key == "connect_timeout_s" and item and (not item.isdecimal() or not 3 <= _decimal_int(item, 3) <= 120):
            raise ProtocolFault("DF618")
        if key == "set_as_default_mode" and item and item not in {"true", "false"}:
            raise ProtocolFault("DF618")
        if key == "known_hosts_path" and item and not Path(item).is_absolute():
            raise ProtocolFault("DF618")
        if key in {"hostname", "username"} and item and item.startswith("-"):
            raise ProtocolFault("DF618")


def _validate_request_field(method: str, key: str, item: str) -> None:
    if ((key in _PATH_FIELDS and item) or (key == "client_id_file" and item)) and not Path(item).is_absolute():
        raise ProtocolFault("DF618")
    if key in _IDENTIFIER_FIELDS and len(item) > 256:
        raise ProtocolFault("DF618")
    if key == "profile" and item not in {"text", "subtitle", "document", "media"}:
        raise ProtocolFault("DF618")
    if key == "suffix" and (len(item) > 12 or not item.startswith(".")):
        raise ProtocolFault("DF618")
    if key == "limit":
        if method in {"studio.eval.results.list", "studio.bundles.list", "pro.sandbox.audit_list"}:
            if not 1 <= _decimal_int(item, 3) <= 200:
                raise ProtocolFault("DF618")
        elif _decimal_int(item, 2) > (50 if method in {"dataset.page", "studio.hf.search"} else 20):
            raise ProtocolFault("DF618")
    if key == "cursor" and len(item) > (2048 if method == "search.query" else 512):
        raise ProtocolFault("DF618")
    if key == "state" and item not in {"", "OPEN", "CLAIMED", "DECIDED", "CANCELLED", "INVALID"}:
        raise ProtocolFault("DF618")
    if key == "split" and item not in {"train", "validation", "test"}:
        raise ProtocolFault("DF618")
    if key == "expected_version" and (not item.isdecimal() or len(item) > 10):
        raise ProtocolFault("DF618")
    if key == "reason_code" and len(item) > 128:
        raise ProtocolFault("DF618")
    if key == "input" and len(item.encode("utf-8")) > 65536:
        raise ProtocolFault("DF618")
    if (
        method == "studio.colab.configure"
        and key == "allow_gpu_fallback"
        and item not in {"true", "false"}
    ):
        raise ProtocolFault("DF618")
    if key == "query" and len(item) > 512:
        raise ProtocolFault("DF618")
    if key == "kind":
        if method in {"studio.hf.search", "studio.hf.pull"}:
            if item and item not in {"model", "dataset"}:
                raise ProtocolFault("DF618")
        elif item not in {"run", "artifact"}:
            raise ProtocolFault("DF618")
    if key == "identifier" and len(item) > 256:
        raise ProtocolFault("DF618")
    if key == "install_id" and _CANONICAL_UUID.fullmatch(item) is None:
        raise ProtocolFault("DF618")
    if key == "capability" and item not in {"documents", "asr"}:
        raise ProtocolFault("DF618")
    if key == "key" and item not in {"docling_artifacts", "asr_model"}:
        raise ProtocolFault("DF618")
    if key == "confirmation" and item != _CONFIRMATIONS.get(method):
        raise ProtocolFault("DF618")
    if key == "expected_count" and (not item.isdecimal() or len(item) > 2 or not 1 <= _decimal_int(item, 2) <= 10):
        raise ProtocolFault("DF618")
    if key == "manifest_artifact_id" and len(item) > 256:
        raise ProtocolFault("DF618")
    if key == "display_name" and len(item) > 120:
        raise ProtocolFault("DF618")
    if key == "manifest_content_hash" and len(item) > 128:
        raise ProtocolFault("DF618")
    if key == "repository_url" and (len(item) > 2048 or not item.startswith("https://")):
        raise ProtocolFault("DF618")
    if key == "plugin_id" and not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", item):
        raise ProtocolFault("DF618")
    if key == "revision":
        if method == "studio.hf.pull":
            if not re.fullmatch(r"[0-9a-f]{40}", item):
                raise ProtocolFault("DF618")
        elif not re.fullmatch(r"[0-9a-f]{40,64}", item):
            raise ProtocolFault("DF618")
    if key in {"manifest_sha256", "tree_sha256"} and not re.fullmatch(r"[0-9a-f]{64}", item):
        raise ProtocolFault("DF618")
    if key == "enabled" and item not in {"true", "false"}:
        raise ProtocolFault("DF618")
    if key == "network_consent" and item not in {"true", "false"}:
        raise ProtocolFault("DF618")
    if key == "confirmation" and method == "plugin.developer_mode.set" and item != "OWNER_CONFIRMED_DEVELOPER_MODE":
        raise ProtocolFault("DF618")
    if key == "confirmation" and method == "plugin.repository.install" and item != "INSTALL_PINNED_PLUGIN_REVISION":
        raise ProtocolFault("DF618")
    if key == "confirmation" and method == "plugin.trust_revision" and item != "TRUST_EXACT_PLUGIN_REVISION":
        raise ProtocolFault("DF618")
    if key == "confirmation" and method == "plugin.remove" and item != "REMOVE_PLUGIN_RUNTIME_ONLY":
        raise ProtocolFault("DF618")
    if method == "studio.estimate_vram" and key == "objective" and item not in ("sft", "dpo", "orpo"):
        raise ProtocolFault("DF618")
    if method.startswith("studio."):
        _validate_studio_field(method, key, item)
    if method.startswith("secrets."):
        if key == "slot" and item and not is_allowed_secret_slot(item):
            raise ProtocolFault("DF618")
        if method == "secrets.set" and key == "value" and not item.strip():
            raise ProtocolFault("DF618")


def parse_request(payload: bytes) -> DesktopRequest:
    value = decode_payload(payload)
    if value.get("protocol") != PROTOCOL_VERSION:
        raise ProtocolFault("DF614")
    if set(value) != {"protocol", "type", "id", "method", "payload"}:
        raise ProtocolFault("DF618")
    if value.get("type") != "request":
        raise ProtocolFault("DF618")
    request_id = value.get("id")
    if (
        not isinstance(request_id, str)
        or _CANONICAL_UUID.fullmatch(request_id) is None
    ):
        raise ProtocolFault("DF618")
    try:
        if str(UUID(request_id)) != request_id:
            raise ValueError("noncanonical uuid")
    except ValueError:
        raise ProtocolFault("DF618") from None
    method = value.get("method")
    if not isinstance(method, str):
        raise ProtocolFault("DF618")
    if method not in _REQUEST_METHODS:
        raise ProtocolFault("DF619")
    request_payload = value.get("payload")
    if not isinstance(request_payload, dict):
        raise ProtocolFault("DF618")
    expected_keys = _PAYLOAD_KEYS[method]
    optional_keys = _OPTIONAL_PAYLOAD_KEYS.get(method, frozenset())
    actual_keys = set(request_payload)
    if not (expected_keys <= actual_keys <= (expected_keys | optional_keys)):
        raise ProtocolFault("DF618")
    for key, item in request_payload.items():
        if method == "studio.bundles.get":
            if key in {"verify", "include_waveform", "include_held_out_samples"} and type(item) is bool:
                request_payload[key] = item = "true" if item else "false"
            if key in {"preview_max_bytes", "waveform_bins"} and type(item) is int:
                request_payload[key] = item = str(item)
        if key == "pro_config" and (isinstance(item, dict) or item is None):
            continue
        if method == "studio.export_training_preset" and key == "hyperparameters" and isinstance(item, dict):
            continue
        if method == "studio.import_training_preset" and key == "preset_json" and isinstance(item, dict):
            continue
        if method == "plugin.invoke" and key == "payload":
            if not isinstance(item, dict):
                raise ProtocolFault("DF618")
            continue
        if method == "labs.invoke" and key == "params" and (isinstance(item, dict) or item is None):
            continue
        if method.startswith(("labs.", "pro.", "benchmark.")):
            if key in optional_keys and item in ("", None):
                continue
            if key in {"candidates", "adapters", "weights", "steps", "matrices", "task_deltas", "trace_expert_ids"} and isinstance(item, (list, dict)):
                continue
            if type(item) is bool:
                request_payload[key] = item = "true" if item else "false"
            elif isinstance(item, (int, float)):
                if not math.isfinite(float(item)):
                    raise ProtocolFault("DF618")
                request_payload[key] = item = str(item)
        if key == "workspace" and method == "workspace.check" and item is None:
            continue
        optional_empty = _is_optional_empty_field(method, key, request_payload, optional_keys)
        if key == "samples":
            max_item_len = 524_288
        else:
            max_item_len = 65_536 if key in {
                "code", "scratchpad_code", "rubric", "preset_json", "pro_config", "hyperparameters",
            } else 16_384
        if (
            not isinstance(item, str)
            or (not item and not optional_empty)
            or len(item) > max_item_len
            or "\x00" in item
        ):
            raise ProtocolFault("DF618")
        _validate_request_field(method, key, item)
    if actual_keys & _FINETUNE_PHASE_ONE_KEYS or method in {
        "studio.eval.diff_runs", "studio.eval.run_rubric",
    }:
        _validate_studio_phase_one(method, request_payload)
    if method in {
        "studio.bundles.list",
        "studio.bundles.get",
        "studio.bundles.register_asset",
        "studio.bundles.build",
        "studio.vlm.finetune.launch",
    }:
        _validate_studio_multimodal(method, request_payload)
    if method == "studio.weights.stream_bake":
        parse_stream_bake_options(request_payload)
    return DesktopRequest(request_id, method, request_payload)


def request_id_hint(payload: bytes) -> str | None:
    try:
        request_id = decode_payload(payload).get("id")
        if not isinstance(request_id, str) or _CANONICAL_UUID.fullmatch(request_id) is None:
            return None
        return request_id if str(UUID(request_id)) == request_id else None
    except (ProtocolFault, ValueError):
        return None
