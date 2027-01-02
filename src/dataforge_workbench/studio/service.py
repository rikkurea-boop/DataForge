"""Unified Data-Forge v2 All-in-One Studio orchestration service."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shlex
import shutil
import stat
import sys
import tempfile
import threading
import time
import zipfile
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from dataforge_workbench.desktop.data_pages import (
    DatasetReviewService,
    DesktopDataError,
)
from dataforge_workbench.security.paths import (
    artifact_tree_entries,
    atomic_write_bytes,
    contained_destination,
    is_link_metadata,
    open_artifact_file,
    reject_link_ancestors,
    snapshot_artifact,
    validate_local_destination,
)
from dataforge_workbench.security.secrets import (
    SECRET_GOOGLE_OAUTH_CLIENT,
    SECRET_HF_TOKEN,
    FileFallbackSecretBackend,
    WorkspaceSecretVault,
    redact_secret_text,
    secure_wipe_file,
    ssh_key_slot,
)
from dataforge_workbench.security.supply_chain import (
    MAX_ARCHIVE_EXPANDED_BYTES,
    UNSAFE_WEIGHT_EXTENSIONS,
    assert_model_artifact_safe,
    safe_zip_members,
    scan_chat_template_ssti,
    validate_hf_revision,
)

from . import (
    model_store,
    service_eval,
    service_multimodal,
    service_training,
    service_weights,
)
from .bundles import (
    DEFAULT_WHISPER_MAX_DURATION_MS,
    MultimodalBundleStore,
    MultimodalSample,
)
from .checkpoint_manifest import verify_checkpoint_manifest
from .checkpoint_store import CheckpointStore
from .colab import (
    DEFAULT_COLAB_SPECS,
    ColabApiClient,
    ColabExecutionNotStartedError,
    ColabTokenStore,
    _redact_colab_output,
    build_colab_fallback_candidates,
    load_google_desktop_client_json,
    parse_dataforge_events,
    redact_colab_sensitive_text,
    run_loopback_oauth_login,
    to_colab_runtime_key,
)
from .compute import (
    ColabComputeBackend,
    ComputeBackend,
    ComputeBackendRegistry,
    ComputeLaunchRequest,
    ComputeRunHandle,
    LocalComputeBackend,
    LocalMlxComputeBackend,
)
from .finetune import (
    FinetuneJobConfig,
    default_local_run_hint,
    is_seq2seq_translation_model,
    render_adapter_compare_script,
    render_model_export_script,
    render_unsloth_training_script,
    safe_export_slug,
    write_adapter_compare_notebook,
    write_model_export_notebook,
    write_unsloth_notebook,
)
from .huggingface import (
    HF_ARTIFACT_KINDS,
    HF_BLOCKED_CODE_EXTENSIONS,
    HuggingFaceHubClient,
    generate_hf_model_card,
    mask_hf_token,
    validate_hf_repo_id,
)
from .kaggle import KaggleComputeBackend, safe_extract_kaggle_zip
from .local import (
    StudioRunCancelled,
    resolve_local_python,
    run_local_script,
    terminate_local_process_tree,
)
from .models import (
    DEFAULT_BASE_MODELS,
    FROZEN_TRACK_B_MODULES,
    LOCAL_EXECUTION_MODES,
    STUDIO_PILLARS,
    VALID_EXECUTION_MODES,
    AdapterComparisonResult,
    BakeMode,
    ColabConfig,
    ExecutionMode,
    ExportFormat,
    KaggleAcceleratorSpec,
    KaggleConfig,
    LocalDevicePreference,
    SshHostConfig,
    SshHostKeyPolicy,
    SteeringComparisonResult,
    SteeringVectorArtifact,
    StudioError,
    StudioRunRecord,
    _run_record_io,
    _workspace_dir,
    atomic_write_text,
    normalize_colab_fallback_order,
    normalize_prompt_batch,
    require_text,
    stable_digest,
    utc_now_iso,
    validate_checkpoint_path,
)
from .pairs import (
    StudioPairStore,
    export_preference_from_dataset_rows,
    export_preference_jsonl,
    export_unsloth_sft_jsonl,
    import_pairs_from_dataset,
    import_sft_pairs_file,
    read_dataset_export_rows,
)
from .recipes import (
    RecipeCapabilities,
    RecipeRegistry,
    TrainingRecipe,
    build_default_recipe_registry,
)
from .runtime_telemetry import EffectiveRuntime, MemoryTelemetry, RequestedRuntime
from .ssh import (
    SshComputeBackend,
    exec_ssh_cell,
    probe_ssh_remote,
    run_ssh_script,
    secrets_delete_payload,
    secrets_set_payload,
    secrets_status_payload,
    stage_bundle_over_ssh,  # noqa: F401 - Used by service_multimodal for SSH dispatch.
)
from .steering import (
    render_steering_compare_script,
    render_steering_extract_script,
    write_steering_notebook,
)
from .telemetry import (
    EXPORT_DIRECT_DOWNLOAD_CAP_BYTES,
    EXPORT_STREAM_DOWNLOAD_CAP_BYTES,
    append_telemetry_event,
    bounded_telemetry_events,
    to_jupyter_contents_path,
)
from .training_config import ProTrainingConfig
from .weights import inspect_steering_vector

ColabClientFactory = Callable[[str], ColabApiClient]
LocalRunner = Callable[..., dict[str, Any]]

_ACTIVE_RUN_LOCK = threading.Lock()
_ACTIVE_RUN_HANDLES: dict[tuple[str, str], ComputeRunHandle] = {}
_TERMINAL_RUN_STATUSES = frozenset({"completed", "failed", "cancelled", "interrupted"})
_RUN_SUMMARY_LOCK = threading.Lock()
_RUN_SUMMARIES: OrderedDict[str, tuple[tuple[int, ...], str]] = OrderedDict()
# ASCII payloads cap retained summary data at 8 MiB, excluding small entry overhead.
_MAX_RUN_SUMMARIES = 128
_MAX_RUN_SUMMARY_CHARS = 64 * 1024


def resolve_model_revision(
    model_revision: str | None, *, require_pinned_revision: bool = False,
) -> tuple[str, Literal["strict", "advisory"]]:
    """Validate an optional immutable revision and record the active pinning policy."""
    if type(require_pinned_revision) is not bool:
        raise StudioError("DF618", "require_pinned_revision must be a boolean")
    strict = require_pinned_revision or os.environ.get("DATAFORGE_REQUIRE_PINNED_REVISION") == "1"
    revision = model_revision if model_revision is not None else ""
    if not isinstance(revision, str) or (revision and not re.fullmatch(r"[a-fA-F0-9]{40}", revision)):
        raise StudioError("DF618", "model_revision must be a 40-character hexadecimal Hugging Face Commit-SHA")
    return validate_hf_revision(revision.lower(), required=strict) or "", "strict" if strict else "advisory"


def _run_list_summary(path: Path) -> dict[str, Any]:
    """Reuse compact poll responses across short-lived Desktop service instances."""
    # Windows st_ctime_ns tracks creation time, so in-place rewrites with preserved size/mtime are undetectable.
    cacheable = sys.platform != "win32"
    payload: str | None = None
    if cacheable:
        key = os.path.abspath(path)
        before = path.stat()
        identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        with _RUN_SUMMARY_LOCK:
            cached = _RUN_SUMMARIES.get(key)
            if cached is not None and cached[0] == identity:
                _RUN_SUMMARIES.move_to_end(key)
                payload = cached[1]
            else:
                _RUN_SUMMARIES.pop(key, None)
    if payload is not None:
        # Decode a fresh result so callers cannot mutate shared cache contents.
        return json.loads(payload)
    with _run_record_io():
        encoded = path.read_text(encoding="utf-8")
    raw = json.loads(encoded)
    run = StudioRunRecord.from_dict(raw).to_dict()
    events = run["events"]
    run["event_count"] = len(events)
    run["events"] = [event for event in events if event.get("stage") != "train_step"]
    if cacheable:
        after = path.stat()
        # Missing timestamps are generated on read and must not be frozen by caching.
        if (
            identity == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
            and raw.get("created_at") and raw.get("updated_at")
        ):
            payload = json.dumps(run, ensure_ascii=True, separators=(",", ":"))
            if len(payload) <= _MAX_RUN_SUMMARY_CHARS:
                with _RUN_SUMMARY_LOCK:
                    _RUN_SUMMARIES[key] = (identity, payload)
                    _RUN_SUMMARIES.move_to_end(key)
                    while len(_RUN_SUMMARIES) > _MAX_RUN_SUMMARIES:
                        _RUN_SUMMARIES.popitem(last=False)
    return run


def wait_for_active_runs(*, workspace: Path | None = None, timeout_s: float | None = None) -> bool:
    """Wait for tracked Studio workers to persist their terminal state before shutdown."""
    root = str(workspace.resolve()) if workspace is not None else None
    deadline = time.monotonic() + max(0.0, timeout_s) if timeout_s is not None else None
    with _ACTIVE_RUN_LOCK:
        workers = tuple(
            handle.worker
            for key, handle in _ACTIVE_RUN_HANDLES.items()
            if (root is None or key[0] == root) and handle.worker is not None
        )
    for worker in workers:
        if worker is threading.current_thread():
            continue
        worker.join(None if deadline is None else max(0.0, deadline - time.monotonic()))
    return all(not worker.is_alive() for worker in workers)


_TOKEN_SECRET_RE = re.compile(r"(ya29\.|1//)[A-Za-z0-9\-._~+/]+=*")
_AUTH_HEADER_RE = re.compile(r"(?i)(bearer\s+|client_secret\s*[:=]\s*)\S+")
_USER_HOME_RE = re.compile(r"/(Users|home)/[^/\s'\"]+")


_TRACEBACK_NOISE_RE = re.compile(
    r'(?:Traceback \(most recent call last\):\s*)?(?:(?:[^\s:]*\.?py",\s*line\s+\d+(?:,\s*in\s+\S+)?|File\s+"[^"]+",\s*line\s+\d+(?:,\s*in\s+\S+)?)\s+.*?)(?=[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception):\s)'
)


def _sanitize_studio_error(message: str) -> str:
    """Strip traceback noise, local user paths, and any OAuth/proxy/HF token patterns from run errors."""
    cleaned = " ".join(str(message or "Studio execution failed").split())
    cleaned = redact_secret_text(cleaned)
    cleaned = _USER_HOME_RE.sub(r"/\1/[USER]", cleaned)
    cleaned = _TRACEBACK_NOISE_RE.sub("", cleaned).strip()
    if len(cleaned) > 320:
        return cleaned[:317] + "..."
    return cleaned


_to_jupyter_contents_path = to_jupyter_contents_path
_EXPORT_DIRECT_DOWNLOAD_CAP_BYTES = EXPORT_DIRECT_DOWNLOAD_CAP_BYTES
_EXPORT_STREAM_DOWNLOAD_CAP_BYTES = EXPORT_STREAM_DOWNLOAD_CAP_BYTES


def _model_export_ready(
    result: Mapping[str, Any], *, directory: Path, export_format: ExportFormat, mode: ExecutionMode,
) -> bool:
    """Validate a published output. False means a preserved Colab handoff, not success."""
    if not isinstance(result, Mapping):
        raise StudioError("DF618", "Model export returned no result")
    downloads = result.get("downloaded_artifacts")
    raw = downloads.get("exported_model_path") if isinstance(downloads, Mapping) else None
    if not isinstance(raw, str) or not raw.strip():
        remote = result.get("remote_artifact_path")
        if (
            mode == "colab_api"
            and result.get("runtime_preserved") is True
            and isinstance(remote, str) and remote.strip()
            and result.get("download_skipped_reason") in (
                "artifact_exceeds_512mib_direct_download_cap",
                "artifact_exceeds_stream_download_cap",
                "streaming_endpoint_unavailable_for_large_artifact",
            )
            and any(
                isinstance(event, Mapping) and event.get("stage") == "model_exported"
                and event.get("artifact_path") == remote
                and type(event.get("size_bytes")) is int and event["size_bytes"] > 0
                for event in result.get("events") or ()
            )
        ):
            return False
        raise StudioError("DF618", "Model export did not publish a local model")

    # Check the actual output, not a success event, notebook, or Modelfile.
    # No model load or full checkpoint read is needed for this presence check.
    def weight_file(name: str) -> bool:
        # Match model weights, not adapter_model, training_args.bin or tokenizer files.
        shard = r"(?:-[0-9]+-of-[0-9]+)?"
        if re.fullmatch(rf"model{shard}\.safetensors", name):
            return True
        return export_format == "hf_merged" and bool(re.fullmatch(rf"pytorch_model{shard}\.bin", name))

    try:
        path = _workspace_dir(raw)
        if path.parent != _workspace_dir(directory):
            raise ValueError("Unexpected output directory")
        reject_link_ancestors(path)
        metadata = path.lstat()
        if stat.S_ISREG(metadata.st_mode) and metadata.st_size > 0:
            with open_artifact_file(path) as stream:
                if export_format.startswith("gguf_") and path.suffix.lower() == ".gguf":
                    if stream.read(4) == b"GGUF":
                        return True
                elif export_format == "hf_merged" and path.suffix.lower() == ".zip":
                    with zipfile.ZipFile(stream) as archive:
                        if any(
                            not member.is_dir() and member.file_size > 0
                            and weight_file(Path(member.filename).name)
                            for member in safe_zip_members(archive)
                        ):
                            return True
        elif stat.S_ISDIR(metadata.st_mode) and export_format in {"hf_merged", "mlx_4bit", "mlx_8bit"}:
            for entry in artifact_tree_entries(path):
                info = entry.lstat()
                if is_link_metadata(info):
                    raise ValueError("Unexpected link in model export")
                if stat.S_ISREG(info.st_mode) and info.st_size > 0 and weight_file(entry.name):
                    with open_artifact_file(entry) as stream:
                        if stream.read(1):
                            return True
    except (OSError, ValueError, zipfile.BadZipFile):
        pass
    raise StudioError("DF618", "Model export output is missing, empty or invalid")


def _extract_bake_warning(events: Sequence[Mapping[str, Any]]) -> str:
    baked_ev = next(
        (ev for ev in reversed(events) if isinstance(ev, Mapping) and ev.get("stage") == "weights_baked"),
        {},
    )
    return str(baked_ev.get("warning") or "").strip()


def _build_eval_batch(
    comp_ev: Mapping[str, Any],
    fallback_rows: Sequence[Mapping[str, Any]],
    *,
    is_steering: bool,
) -> tuple[tuple[dict[str, Any], ...], dict[str, Any]]:
    raw_batch = comp_ev.get("batch_results")
    rows: list[dict[str, Any]] = []
    if isinstance(raw_batch, list) and raw_batch:
        for idx, item in enumerate(raw_batch):
            if not isinstance(item, Mapping):
                continue
            row = dict(item)
            row.setdefault("index", idx)
            rows.append(row)
    if not rows:
        rows = [dict(r) for r in fallback_rows]

    n = len(rows)
    changed_count = sum(1 for r in rows if bool(r.get("changed")))
    changed_pct = round(100.0 * changed_count / max(1, n), 1)
    summary: dict[str, Any] = {
        "prompt_count": n,
        "evaluated_count": n,
        "changed_count": changed_count,
        "changed_vs_base_pct": changed_pct,
    }
    if is_steering:
        mean_base = round(sum(float(r.get("trait_score_base", 0.0)) for r in rows) / max(1, n), 4)
        mean_steered = round(
            sum(float(r.get("trait_score_steered", 0.0)) for r in rows) / max(1, n), 4
        )
        summary.update(
            {
                "mean_trait_score_base": mean_base,
                "mean_trait_score_steered": mean_steered,
                "mean_trait_score_delta": round(mean_steered - mean_base, 4),
            }
        )
    else:
        summary.update(
            {
                "mean_base_chars": round(
                    sum(len(str(r.get("base_output") or "")) for r in rows) / max(1, n), 1
                ),
                "mean_finetuned_chars": round(
                    sum(len(str(r.get("finetuned_output") or "")) for r in rows) / max(1, n), 1
                ),
            }
        )
    return tuple(rows), summary


def _parse_multimodal_sample(raw: Mapping[str, Any]) -> MultimodalSample:
    """Validate and convert a JSON-decoded dict into a ``MultimodalSample``."""
    if not isinstance(raw, Mapping):
        raise StudioError("DF618", "Each multimodal sample must be an object")
    raw_messages = raw.get("messages")
    if (
        not isinstance(raw_messages, Sequence)
        or isinstance(raw_messages, (str, bytes, bytearray))
        or not raw_messages
    ):
        raise StudioError("DF618", "MultimodalSample.messages must be a non-empty list")

    raw_refs = raw.get("asset_refs") or ()
    if not isinstance(raw_refs, Sequence) or isinstance(raw_refs, (str, bytes, bytearray)):
        raise StudioError("DF618", "asset_refs must be a list when provided")
    parsed_refs: list[tuple[str, str]] = []
    for ref in raw_refs:
        if isinstance(ref, Mapping):
            digest = ref.get("asset_digest")
            rel = ref.get("rel_path")
        elif isinstance(ref, Sequence) and not isinstance(ref, (str, bytes, bytearray)) and len(ref) == 2:
            digest, rel = ref[0], ref[1]
        else:
            raise StudioError("DF618", "Each asset_ref must be {asset_digest, rel_path} or a 2-item pair")
        if not isinstance(digest, str) or not isinstance(rel, str):
            raise StudioError("DF618", "asset_ref digest and rel_path must be strings")
        parsed_refs.append((digest, rel))

    raw_target = raw.get("target")
    return MultimodalSample(
        sample_id=raw.get("sample_id"),  # type: ignore[arg-type]
        split=raw.get("split"),  # type: ignore[arg-type]
        split_group=raw.get("split_group"),  # type: ignore[arg-type]
        messages=tuple(raw_messages),
        target=str(raw_target) if raw_target is not None else None,
        asset_refs=tuple(parsed_refs),
    )


class StudioService:
    """Coordinates Ingest -> Workbench -> Colab Fine-tune + Steering -> Eval Lab."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        colab_client_factory: ColabClientFactory | None = None,
        local_runner: LocalRunner | None = None,
        hf_client_factory: Callable[[str | None], HuggingFaceHubClient] | None = None,
        ssh_runner: Callable[..., dict[str, Any]] | None = None,
        ssh_prober: Callable[..., dict[str, Any]] | None = None,
        stale_run_seconds: float = 300,
    ) -> None:
        if not math.isfinite(stale_run_seconds) or stale_run_seconds < 0:
            raise ValueError("stale_run_seconds must be finite and nonnegative")
        self.stale_run_seconds = stale_run_seconds
        self.workspace = Path(workspace)
        self.studio_dir = self.workspace / "studio"
        self.runs_dir = self.studio_dir / "runs"
        self.vectors_dir = self.studio_dir / "vectors"
        self.notebooks_dir = self.studio_dir / "notebooks"
        self.scripts_dir = self.studio_dir / "scripts"
        self.exports_dir = self.studio_dir / "exports"
        self.hf_dir = self.studio_dir / "hf"
        self.config_path = self.studio_dir / "config.json"
        self.secret_vault = WorkspaceSecretVault(self.workspace)
        self._runtime_store = FileFallbackSecretBackend(self.workspace)
        self.active_runtime_path = self._runtime_store.slot_path("active_colab_runtime")
        legacy_runtime = self.studio_dir / "active_colab_runtime.json"
        if legacy_runtime.is_file() and not legacy_runtime.is_symlink():
            if not self.secret_vault.has_secret("active_colab_runtime"):
                self.secret_vault.set_text("active_colab_runtime", legacy_runtime.read_text(encoding="utf-8"))
            secure_wipe_file(legacy_runtime)
        self.scratchpad_dir = self.studio_dir / "scratchpad"
        self.secret_vault.migrate_legacy_file("active_colab_runtime", self.active_runtime_path)
        self.token_store = ColabTokenStore(self.workspace, vault=self.secret_vault)
        self.pair_store = StudioPairStore(self.workspace)
        self._colab_client_factory = colab_client_factory or (
            lambda token: ColabApiClient(token)
        )
        self._hf_client_factory = hf_client_factory or (
            lambda token: HuggingFaceHubClient(token)
        )
        self._local_runner = local_runner or run_local_script
        self._local_backend = LocalComputeBackend(
            workspace=self.workspace,
            studio_dir=self.studio_dir,
            get_config=self.get_config,
            runner_getter=lambda: self._local_runner,
        )
        self._local_mlx_backend = LocalMlxComputeBackend(
            workspace=self.workspace,
            studio_dir=self.studio_dir,
            get_config=self.get_config,
            runner_getter=lambda: self._local_runner,
        )
        self._colab_backend = ColabComputeBackend(
            get_config=self.get_config,
            token_store=self.token_store,
            client_factory_getter=lambda: self._colab_client_factory,
            save_runtime=self._save_active_runtime,
        )
        self._ssh_runner = ssh_runner or run_ssh_script
        self._ssh_prober = ssh_prober or probe_ssh_remote
        self._ssh_backend = SshComputeBackend(
            get_host_config=lambda: self.get_config().ssh_host,
            secret_vault=self.secret_vault,
            runner_getter=lambda: self._ssh_runner,
            probe_getter=lambda: self._ssh_prober,
        )
        self._kaggle_backend = KaggleComputeBackend(
            get_kaggle_config=lambda: self.get_config().kaggle,
            secret_vault=self.secret_vault,
        )
        self._compute_backends = ComputeBackendRegistry()
        self._compute_backends.register(self._local_backend)
        self._compute_backends.register(self._local_mlx_backend)
        self._compute_backends.register(self._colab_backend)
        self._compute_backends.register(self._ssh_backend)
        self._compute_backends.register(self._kaggle_backend)
        self._recipe_registry = build_default_recipe_registry()

    @property
    def compute_backends(self) -> ComputeBackendRegistry:
        """Return the active ComputeBackendRegistry for Studio execution."""
        return self._compute_backends

    def register_compute_backend(self, backend: ComputeBackend) -> None:
        """Register an additional or replacement ComputeBackend implementation."""
        self._compute_backends.register(backend)

    @property
    def recipe_registry(self) -> RecipeRegistry:
        """Return the active RecipeRegistry for Studio job compilation."""
        return self._recipe_registry

    def register_recipe(self, recipe: TrainingRecipe) -> None:
        """Register an additional or replacement TrainingRecipe compiler."""
        self._recipe_registry.register(recipe)

    def get_config(self) -> ColabConfig:
        if not self.config_path.is_file():
            return ColabConfig()
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return ColabConfig()
        return ColabConfig.from_dict(raw)

    def _save_config(self, config: ColabConfig) -> None:
        atomic_write_text(
            self.config_path,
            json.dumps(config.to_dict(), indent=2, ensure_ascii=False) + "\n",
        )

    def _save_run(self, run: StudioRunRecord) -> None:
        path = self.runs_dir / f"{run.run_id}.json"
        encoded = json.dumps(run.to_dict(), indent=2, ensure_ascii=False) + "\n"
        with _run_record_io():
            atomic_write_text(path, encoded)

    def _save_vector(self, vector: SteeringVectorArtifact) -> None:
        atomic_write_text(
            self.vectors_dir / f"{vector.vector_id}.json",
            json.dumps(vector.to_dict(), indent=2, ensure_ascii=False) + "\n",
        )

    def _load_vector(self, vector_id: str) -> SteeringVectorArtifact:
        clean_id = require_text(vector_id, "vector_id", max_chars=128)
        if Path(clean_id).name != clean_id or "/" in clean_id or "\\" in clean_id or clean_id in {".", ".."}:
            raise StudioError("DF618", "Invalid vector_id")
        path = self.vectors_dir / f"{clean_id}.json"
        try:
            path = _workspace_dir(path)
            path.lstat()
            source = open_artifact_file(path)
        except FileNotFoundError:
            raise StudioError("DF475", f"Unknown steering vector: {clean_id}") from None
        except (OSError, ValueError):
            raise StudioError("DF618", "Invalid vector path") from None
        with source:
            return SteeringVectorArtifact.from_dict(json.load(source))

    def _load_run(self, run_id: str) -> StudioRunRecord:
        return self._reconcile_stale_run(self._read_run_record(run_id))

    def _read_run_record(self, run_id: str) -> StudioRunRecord:
        clean_id = require_text(run_id, "run_id", max_chars=128)
        if Path(clean_id).name != clean_id or "/" in clean_id or "\\" in clean_id or ".." in clean_id:
            raise StudioError("DF618", f"Invalid run_id: {clean_id}")
        path = self.runs_dir / f"{clean_id}.json"
        with _run_record_io():
            if not path.is_file():
                raise StudioError("DF102", f"Unknown studio run: {clean_id}")
            encoded = path.read_text(encoding="utf-8")
        rec = StudioRunRecord.from_dict(json.loads(encoded))
        if rec.run_id != clean_id:
            raise StudioError("DF618", "Run ID does not match its record path")
        return rec

    def _is_stale_run(self, status: str, updated_at: str) -> bool:
        if status in _TERMINAL_RUN_STATUSES or status == "ready_for_colab_notebook":
            return False
        try:
            age = datetime.now(UTC) - datetime.fromisoformat(updated_at)
        except (TypeError, ValueError):
            return False  # Missing timezone or invalid date cannot establish age.
        return age.total_seconds() > getattr(self, "stale_run_seconds", math.inf)

    def _reconcile_stale_run(self, rec: StudioRunRecord) -> StudioRunRecord:
        if not self._is_stale_run(rec.status, rec.updated_at):
            return rec
        key = (str(self.workspace.resolve()), rec.run_id)
        with _ACTIVE_RUN_LOCK:
            if key in _ACTIVE_RUN_HANDLES:
                return rec
        if rec.execution_mode == "colab_api":
            cached = self._load_active_runtime() or {}
            name = str(cached.get("runtime_name") or "").strip()
            expected = rec.config_summary.get("runtime_name")
            if (
                name and cached.get("active", True) and not cached.get("expired")
                and (not cached.get("run_id") or cached["run_id"] == rec.run_id)
                and (not expected or expected == name)
            ):
                return rec

        events = bounded_telemetry_events(rec.events)
        append_telemetry_event(events, {
            "stage": "interrupted", "message": "Process no longer active; reconciled stale run",
        })
        updated = replace(
            rec, status="interrupted", updated_at=utc_now_iso(),
            config_summary={**rec.config_summary, "gpu_auto_shutdown": True},
            events=tuple(events),
        )
        # A worker may have published progress while we checked the runtime cache.
        with _ACTIVE_RUN_LOCK:
            latest = self._read_run_record(rec.run_id)
            if latest != rec or key in _ACTIVE_RUN_HANDLES:
                return latest
            self._save_run(updated)
        return updated

    def _load_active_runtime(self) -> dict[str, Any] | None:
        return self.secret_vault.get_json("active_colab_runtime")

    def _save_active_runtime(self, payload: Mapping[str, Any] | None) -> None:
        if payload is None:
            self.secret_vault.delete("active_colab_runtime")
            return
        self.secret_vault.set_json("active_colab_runtime", dict(payload))

    def _redacted_active_runtime(self, cfg: ColabConfig | None = None) -> dict[str, Any]:
        resolved_cfg = cfg or self.get_config()
        timeout_min = resolved_cfg.idle_timeout_minutes
        raw = self._load_active_runtime()
        if not raw or not str(raw.get("runtime_name") or "").strip():
            return {
                "active": False,
                "runtime_name": "",
                "spec_id": "",
                "started_at": None,
                "last_used_at": None,
                "idle_timeout_minutes": timeout_min,
                "idle_seconds": 0,
                "expires_in_seconds": timeout_min * 60 if timeout_min > 0 else None,
                "expired": False,
            }
        started_at = str(raw.get("started_at") or "").strip() or None
        last_used_at = str(raw.get("last_used_at") or started_at or "").strip() or None
        idle_seconds = 0
        if last_used_at:
            try:
                parsed = datetime.fromisoformat(last_used_at)
                idle_seconds = max(0, int((datetime.now(UTC) - parsed).total_seconds()))
            except ValueError:
                idle_seconds = 0
        timeout_secs = timeout_min * 60
        expires_in = max(0, timeout_secs - idle_seconds) if timeout_min > 0 else None
        expired = timeout_min > 0 and idle_seconds >= timeout_secs
        short_name = str(raw.get("runtime_name") or "").strip().rsplit("/", 1)[-1]
        return {
            "active": True,
            "runtime_name": short_name,
            "spec_id": str(raw.get("spec_id") or resolved_cfg.default_spec),
            "started_at": started_at,
            "last_used_at": last_used_at,
            "idle_timeout_minutes": timeout_min,
            "idle_seconds": idle_seconds,
            "expires_in_seconds": expires_in,
            "expired": expired,
        }

    def _oauth_checklist(
        self,
        cfg: ColabConfig,
        token_status: Mapping[str, Any],
        active_runtime: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        has_client_id = bool(cfg.client_id)
        is_connected = bool(token_status.get("connected"))
        is_local = cfg.execution_mode in LOCAL_EXECUTION_MODES
        is_ssh = cfg.execution_mode == "ssh_remote"
        ssh_ready = (
            cfg.ssh_host.is_configured()
            and self.secret_vault.has_secret(ssh_key_slot(cfg.ssh_host.host_id))
        )
        runtime_ready = is_local or (ssh_ready if is_ssh else (has_client_id and is_connected))
        client_suffix = cfg.client_id[-12:] if len(cfg.client_id) > 12 else cfg.client_id
        local_detail = (
            "Apple Silicon MLX"
            if cfg.execution_mode == "local_mlx"
            else f"Local mode ({cfg.local_device})"
        )
        return [
            {
                "id": "client_id",
                "ok": has_client_id,
                "detail": f"Configured (*{client_suffix})" if has_client_id else "Add Google Desktop OAuth Client ID",
            },
            {
                "id": "sign_in",
                "ok": is_connected,
                "detail": (
                    f"Active until {token_status.get('expires_at')}"
                    if is_connected and token_status.get("expires_at")
                    else ("Authenticated" if is_connected else "Sign in with Google BYO account")
                ),
            },
            {
                "id": "runtime_ready",
                "ok": runtime_ready,
                "detail": (
                    f"Warm session: {active_runtime.get('spec_id') or cfg.default_spec}"
                    if active_runtime.get("active")
                    else (
                        local_detail
                        if is_local
                        else (
                            (
                                f"SSH Remote ({cfg.ssh_host.display_target()})"
                                if ssh_ready
                                else "Configure SSH host & Keychain key"
                            )
                            if is_ssh
                            else (f"Ready ({cfg.default_spec})" if runtime_ready else "Complete OAuth setup")
                        )
                    )
                ),
            },
        ]

    def colab_status(self) -> dict[str, Any]:
        cfg = self.get_config()
        token_status = self.token_store.redacted_status()
        active_runtime = self._redacted_active_runtime(cfg)
        return {
            **cfg.to_dict(),
            **token_status,
            "oauth_ready": bool(cfg.client_id),
            "specs_count": len(DEFAULT_COLAB_SPECS),
            "active_runtime": active_runtime,
            "oauth_checklist": self._oauth_checklist(cfg, token_status, active_runtime),
            "ssh": {
                "configured": cfg.ssh_host.is_configured(),
                "host_id": cfg.ssh_host.host_id,
                "target": cfg.ssh_host.display_target(),
                "host_key_policy": cfg.ssh_host.host_key_policy,
                "has_key": self.secret_vault.has_secret(ssh_key_slot(cfg.ssh_host.host_id)),
            },
            "kaggle": {
                **cfg.kaggle.to_dict(),
                "configured": cfg.kaggle.is_configured(),
                "has_credentials": self.secret_vault.has_secret("kaggle_credentials"),
            },
        }

    def colab_configure(
        self,
        *,
        client_id: str | None = None,
        default_spec: str | None = None,
        execution_mode: ExecutionMode | None = None,
        allow_gpu_fallback: bool | None = None,
        local_python: str | None = None,
        local_device: LocalDevicePreference | None = None,
        idle_timeout_minutes: int | None = None,
        colab_gpu_fallback_order: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        prev = self.get_config()
        resolved_client_id = prev.client_id if client_id is None else client_id.strip()
        resolved_spec = (
            prev.default_spec
            if default_spec is None
            else require_text(default_spec, "default_spec", max_chars=64)
        )
        resolved_mode: ExecutionMode = (
            prev.execution_mode if execution_mode is None else execution_mode
        )
        resolved_local_py = prev.local_python if local_python is None else str(local_python).strip()
        resolved_local_dev = (
            prev.local_device
            if local_device is None
            else (str(local_device).strip().lower() or "auto")
        )
        resolved_idle_timeout = (
            prev.idle_timeout_minutes if idle_timeout_minutes is None else idle_timeout_minutes
        )
        cfg = ColabConfig(
            client_id=resolved_client_id,
            default_spec=resolved_spec,
            execution_mode=resolved_mode,
            byo_account_only=True,
            keep_alive=False,
            allow_gpu_fallback=(
                prev.allow_gpu_fallback
                if allow_gpu_fallback is None
                else bool(allow_gpu_fallback)
            ),
            local_python=resolved_local_py,
            local_device=resolved_local_dev,  # type: ignore[arg-type]
            idle_timeout_minutes=resolved_idle_timeout,
            ssh_host=prev.ssh_host,
            colab_gpu_fallback_order=(
                prev.colab_gpu_fallback_order if colab_gpu_fallback_order is None
                else normalize_colab_fallback_order(colab_gpu_fallback_order)
            ),
        )
        self._save_config(cfg)
        return self.colab_status()

    def local_probe(self, *, python_executable: str = "") -> dict[str, Any]:
        return self._local_backend.probe(python_executable=python_executable)

    def ssh_configure(
        self,
        *,
        host_id: str | None = None,
        hostname: str | None = None,
        port: int | None = None,
        username: str | None = None,
        remote_work_dir: str | None = None,
        remote_python: str | None = None,
        host_key_policy: SshHostKeyPolicy | None = None,
        known_hosts_path: str | None = None,
        connect_timeout_s: int | None = None,
        set_as_default_mode: bool = False,
    ) -> dict[str, Any]:
        """Validate and persist SSH remote GPU host config without storing secrets in JSON."""
        prev = self.get_config()
        prev_ssh = prev.ssh_host
        updated_ssh = SshHostConfig(
            host_id=prev_ssh.host_id if host_id is None else host_id,
            hostname=prev_ssh.hostname if hostname is None else hostname,
            port=prev_ssh.port if port is None else port,
            username=prev_ssh.username if username is None else username,
            remote_work_dir=prev_ssh.remote_work_dir if remote_work_dir is None else remote_work_dir,
            remote_python=prev_ssh.remote_python if remote_python is None else remote_python,
            host_key_policy=prev_ssh.host_key_policy if host_key_policy is None else host_key_policy,
            known_hosts_path=prev_ssh.known_hosts_path if known_hosts_path is None else known_hosts_path,
            connect_timeout_s=(
                prev_ssh.connect_timeout_s if connect_timeout_s is None else connect_timeout_s
            ),
        )
        cfg = ColabConfig(
            client_id=prev.client_id,
            default_spec=prev.default_spec,
            execution_mode="ssh_remote" if set_as_default_mode else prev.execution_mode,
            byo_account_only=prev.byo_account_only,
            keep_alive=prev.keep_alive,
            allow_gpu_fallback=prev.allow_gpu_fallback,
            local_python=prev.local_python,
            local_device=prev.local_device,
            idle_timeout_minutes=prev.idle_timeout_minutes,
            ssh_host=updated_ssh,
            kaggle=prev.kaggle,
            colab_gpu_fallback_order=prev.colab_gpu_fallback_order,
        )
        self._save_config(cfg)
        return self.colab_status()

    def kaggle_configure(
        self,
        *,
        username: str | None = None,
        default_spec: KaggleAcceleratorSpec | None = None,
        dataset_slug: str | None = None,
        kernel_slug: str | None = None,
        enable_internet: bool | None = None,
        max_wall_clock_seconds: int | None = None,
        poll_interval_seconds: int | None = None,
        set_as_default_mode: bool = False,
    ) -> dict[str, Any]:
        """Persist non-secret Kaggle Cloud GPU batch configuration."""
        prev = self.get_config()
        kprev = prev.kaggle
        updated_kaggle = KaggleConfig(
            username=kprev.username if username is None else str(username).strip(),
            default_spec=kprev.default_spec if default_spec is None else default_spec,
            dataset_slug=kprev.dataset_slug if dataset_slug is None else str(dataset_slug).strip(),
            kernel_slug=kprev.kernel_slug if kernel_slug is None else str(kernel_slug).strip(),
            enable_internet=kprev.enable_internet if enable_internet is None else bool(enable_internet),
            max_wall_clock_seconds=(
                kprev.max_wall_clock_seconds
                if max_wall_clock_seconds is None
                else int(max_wall_clock_seconds)
            ),
            poll_interval_seconds=(
                kprev.poll_interval_seconds
                if poll_interval_seconds is None
                else int(poll_interval_seconds)
            ),
        )
        cfg = ColabConfig(
            client_id=prev.client_id,
            default_spec=prev.default_spec,
            execution_mode="kaggle_api" if set_as_default_mode else prev.execution_mode,
            byo_account_only=prev.byo_account_only,
            keep_alive=prev.keep_alive,
            allow_gpu_fallback=prev.allow_gpu_fallback,
            local_python=prev.local_python,
            local_device=prev.local_device,
            idle_timeout_minutes=prev.idle_timeout_minutes,
            ssh_host=prev.ssh_host,
            kaggle=updated_kaggle,
            colab_gpu_fallback_order=prev.colab_gpu_fallback_order,
        )
        self._save_config(cfg)
        return self.colab_status()

    def kaggle_probe(self) -> dict[str, Any]:
        """Verify Kaggle OS Keyring credentials and return available GPU specs."""
        return self._kaggle_backend.probe()

    def _kaggle_run_target(self, run_id: str) -> tuple[StudioRunRecord, str, str]:
        run = self._load_run(run_id)
        if run.execution_mode != "kaggle_api":
            raise StudioError("DF618", "The run did not use Kaggle Cloud GPU compute")
        kmeta = run.config_summary.get("kaggle") if isinstance(run.config_summary, Mapping) else None
        if isinstance(kmeta, Mapping):
            owner = str(kmeta.get("username") or "").strip()
            slug = str(kmeta.get("kernel_slug") or "").strip()
            if owner and slug:
                return run, owner, slug
        cfg = self.get_config().kaggle
        if not cfg.username or not cfg.kernel_slug:
            raise StudioError("DF618", "Kaggle run is missing kernel_ref metadata")
        return run, cfg.username, cfg.kernel_slug

    def kaggle_poll_remote_run(self, *, run_id: str) -> dict[str, Any]:
        run, owner, slug = self._kaggle_run_target(run_id)
        polled = self._kaggle_backend.poll_remote_run(owner=owner, slug=slug)
        return {"run_id": run.run_id, **polled}

    def kaggle_reattach_remote_run(self, *, run_id: str) -> dict[str, Any]:
        run, owner, slug = self._kaggle_run_target(run_id)
        download_dir = self.studio_dir / "runs" / run.run_id
        kmeta = run.config_summary.get("kaggle") if isinstance(run.config_summary, Mapping) else None
        res = self._kaggle_backend.reattach_remote_run(
            owner=owner,
            slug=slug,
            download_dir=download_dir,
            kaggle_meta=dict(kmeta) if isinstance(kmeta, Mapping) else None,
        )
        return {"run_id": run.run_id, **res}

    def _ingest_downloaded_checkpoint(
        self,
        *,
        run_id: str,
        checkpoint_zip_path: Path,
        events: Sequence[Mapping[str, Any]] = (),
        expected_base_model: str | None = None,
        expected_dataset_digest: str | None = None,
        expected_effective_settings_digest: str | None = None,
        expected_recipe_id: str | None = None,
    ) -> dict[str, Any]:
        """Safely extract, verify, and ingest a downloaded checkpoint ZIP into CheckpointStore."""
        staging_dir = Path(tempfile.mkdtemp(dir=self.studio_dir, prefix="df_ckpt_ingest_"))
        try:
            safe_extract_kaggle_zip(checkpoint_zip_path, staging_dir, allow_tier2_pickles=False)
            manifest = verify_checkpoint_manifest(
                staging_dir,
                expected_base_model=expected_base_model,
                expected_dataset_digest=expected_dataset_digest,
                expected_effective_settings_digest=expected_effective_settings_digest,
                expected_recipe_id=expected_recipe_id,
                require_local_verification=True,
            )
            store = CheckpointStore(self.studio_dir / "checkpoints")
            stored_dir = store.put(staging_dir, manifest)
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
        paused = any(
            isinstance(ev, Mapping) and ev.get("stage") == "training_paused"
            for ev in events
        )
        record = self._load_run(run_id)
        artifacts = dict(record.artifacts)
        artifacts["latest_checkpoint"] = str(stored_dir)
        artifacts["latest_checkpoint_id"] = manifest.checkpoint_id
        summary = dict(record.config_summary)
        summary["checkpoint_step"] = manifest.step
        summary["resumable"] = True
        summary["checkpoint_provenance_trust"] = manifest.provenance_trust
        updated = StudioRunRecord(
            **{
                **record.to_dict(),
                "status": "paused_checkpoint" if paused else record.status,
                "artifacts": artifacts,
                "config_summary": summary,
            }
        )
        self._save_run(updated)
        return {
            "run_id": run_id,
            "checkpoint_path": str(stored_dir),
            "checkpoint_id": manifest.checkpoint_id,
            "step": manifest.step,
            "status": updated.status,
            "provenance_trust": manifest.provenance_trust,
        }

    def ssh_probe(self, *, host_id: str = "") -> dict[str, Any]:
        """Probe the configured SSH remote GPU host and Python ML environment."""
        return self._ssh_backend.probe(host_id=host_id)

    def _ssh_job_tag(self, run_id: str) -> str:
        run = self._load_run(run_id)
        if run.execution_mode != "ssh_remote":
            raise StudioError("DF618", "The run did not use SSH remote compute")
        host = self.get_config().ssh_host
        if run.runtime_spec not in (f"ssh:{host.host_id}", f"ssh:{host.display_target()}"):
            raise StudioError("DF618", "The run belongs to a different SSH host configuration")
        return run.run_id

    def ssh_poll_remote_run(self, *, run_id: str) -> dict[str, Any]:
        return self._ssh_backend.poll_remote_run(self._ssh_job_tag(run_id))

    def ssh_reattach_remote_run(self, *, run_id: str) -> dict[str, Any]:
        return self._ssh_backend.reattach_remote_run(self._ssh_job_tag(run_id))

    def secrets_status(self, *, slot: str = "") -> dict[str, Any]:
        """Return OS Keychain slot status metadata without exposing secret values."""
        cfg = self.get_config()
        return secrets_status_payload(
            self.secret_vault,
            slot=slot,
            configured_ssh_host_id=cfg.ssh_host.host_id,
        )

    def secrets_set(self, *, slot: str, value: str) -> dict[str, Any]:
        """Store a secret in OS Keychain and report Windows size-limit compatibility."""
        return secrets_set_payload(self.secret_vault, slot=slot, value=value)

    def secrets_delete(self, *, slot: str) -> dict[str, Any]:
        """Delete a secret slot from OS Keychain."""
        return secrets_delete_payload(self.secret_vault, slot=slot)

    def colab_login(
        self,
        *,
        client_id: str | None = None,
        client_secret: str = "",
        client_id_file: str | Path | None = None,
        open_browser: bool = True,
        timeout_s: int = 180,
        readonly: bool = False,
        transport: Any = None,
        on_authorize_url: Callable[[str], None] | None = None,
        server_factory: Any = None,
    ) -> dict[str, Any]:
        cfg = self.get_config()
        resolved_secret = client_secret.strip()
        saved_oauth = self.workspace / ".secrets" / "google_oauth_client.json"
        global_oauth_env = os.environ.get("DATAFORGE_GLOBAL_OAUTH_CLIENT", "").strip()
        global_oauth = (
            Path(global_oauth_env).expanduser()
            if global_oauth_env
            else Path.home() / ".dataforge" / "google_oauth_client.json"
        )
        if client_id_file is not None:
            resolved_id, file_secret = load_google_desktop_client_json(client_id_file)
            if not resolved_secret:
                resolved_secret = file_secret
            client_payload = {"installed": {"client_id": resolved_id, "client_secret": resolved_secret}}
            self.secret_vault.set_json(SECRET_GOOGLE_OAUTH_CLIENT, client_payload)
            try:
                global_oauth.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_bytes(
                    global_oauth,
                    (json.dumps(client_payload, indent=2) + "\n").encode("utf-8"),
                    mode=0o600,
                )
            except OSError:
                pass
            if self.secret_vault.backend_name != "file_fallback" and saved_oauth.is_file():
                secure_wipe_file(saved_oauth)
        else:
            resolved_id = (client_id or cfg.client_id).strip()
            if self.secret_vault.backend_name != "file_fallback":
                self.secret_vault.migrate_legacy_file(SECRET_GOOGLE_OAUTH_CLIENT, saved_oauth)
            oauth_record = self.secret_vault.get_json(SECRET_GOOGLE_OAUTH_CLIENT)
            installed_sec = oauth_record.get("installed") if isinstance(oauth_record, Mapping) else None
            if isinstance(installed_sec, Mapping):
                saved_id = str(installed_sec.get("client_id") or "").strip()
                saved_secret = str(installed_sec.get("client_secret") or "").strip()
                if not resolved_id:
                    resolved_id = saved_id
                if resolved_id == saved_id and not resolved_secret:
                    resolved_secret = saved_secret
            elif saved_oauth.is_file():
                try:
                    saved_id, saved_secret = load_google_desktop_client_json(saved_oauth)
                    if not resolved_id:
                        resolved_id = saved_id
                    if resolved_id == saved_id and not resolved_secret:
                        resolved_secret = saved_secret
                except StudioError:
                    pass
        if not resolved_id:
            env_id = os.environ.get("DATAFORGE_GOOGLE_OAUTH_CLIENT_ID", "").strip()
            env_secret = os.environ.get("DATAFORGE_GOOGLE_OAUTH_CLIENT_SECRET", "").strip()
            if env_id:
                resolved_id = env_id
                if not resolved_secret and env_secret:
                    resolved_secret = env_secret
        if not resolved_id and global_oauth.is_file():
            try:
                global_id, global_secret = load_google_desktop_client_json(global_oauth)
                resolved_id = global_id
                if not resolved_secret:
                    resolved_secret = global_secret
            except StudioError:
                pass
        if not resolved_id:
            raise StudioError(
                "DF618",
                "Provide --client-id-file (Google Desktop OAuth JSON) or --client-id",
            )
        run_loopback_oauth_login(
            workspace=self.workspace,
            client_id=resolved_id,
            client_secret=resolved_secret,
            readonly=readonly,
            open_browser=open_browser,
            timeout_s=timeout_s,
            transport=transport,
            on_authorize_url=on_authorize_url,
            server_factory=server_factory,
        )
        updated = replace(
            cfg,
            client_id=resolved_id,
            execution_mode="colab_api",
            byo_account_only=True,
            keep_alive=False,
        )
        self._save_config(updated)
        return self.colab_status()

    def colab_disconnect(
        self,
        *,
        suppress_errors: bool = True,
        cleanup_orphans: bool = True,
    ) -> dict[str, Any]:
        """Release any warm interactive Colab runtime (plus orphan live runtimes) and clear cached session state."""
        cfg = self.get_config()
        raw = self._load_active_runtime()
        full_name = str(raw.get("runtime_name") or "").strip() if raw else ""
        short_name = full_name.rsplit("/", 1)[-1]
        had_active = bool(full_name)
        released = False
        orphan_results: dict[str, bool] = {}
        token: str | None = None
        if full_name or cleanup_orphans:
            try:
                token = self.token_store.ensure_fresh_access_token(client_id=cfg.client_id)
            except StudioError:
                if not suppress_errors:
                    raise
        if token:
            client = self._colab_client_factory(token)
            if full_name:
                released = self._release_colab_runtime(
                    client=client,
                    token=token,
                    runtime_name=full_name,
                    suppress_errors=suppress_errors,
                )
            if cleanup_orphans:
                try:
                    orphan_results = self._colab_backend.release_all_runtimes(client, token=token)
                except Exception:
                    if not suppress_errors:
                        raise
        orphan_failed = any(not ok for ok in orphan_results.values())
        orphan_deleted = [name.rsplit("/", 1)[-1] for name, ok in orphan_results.items() if ok]
        if (had_active and not released) or orphan_failed:
            pending = dict(raw or {})
            pending["cleanup_pending"] = True
            self._save_active_runtime(pending)
            return {
                "disconnected": False,
                "cleanup_pending": True,
                "runtime_name": short_name,
                "deleted_orphans": orphan_deleted,
                "colab_status": self.colab_status(),
            }
        self._save_active_runtime(None)
        return {
            "disconnected": bool((had_active and released) or orphan_deleted),
            "cleanup_pending": False,
            "runtime_name": short_name,
            "deleted_orphans": orphan_deleted,
            "colab_status": self.colab_status(),
        }

    def colab_download_file(
        self,
        *,
        remote_path: str,
        destination: str,
        expected_sha256: str = "",
        expected_size_bytes: int | None = None,
        timeout_s: int = 300,
    ) -> dict[str, Any]:
        """Download a file directly from the active warm Colab runtime to local disk."""
        clean_remote = str(remote_path or "").strip()
        clean_dest = str(destination or "").strip()
        if not clean_remote or "\x00" in clean_remote:
            raise StudioError("DF618", "remote_path must be a non-empty path without NUL bytes")
        if not clean_dest or "\x00" in clean_dest:
            raise StudioError("DF618", "destination must be a non-empty path without NUL bytes")
        try:
            dest_path = validate_local_destination(clean_dest)
        except ValueError as exc:
            raise StudioError("DF618", f"Invalid destination: {exc}") from exc
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, int)
            or timeout_s < 5
            or timeout_s > 600
        ):
            raise StudioError("DF618", "timeout_s must be an integer between 5 and 600")
        cfg = self.get_config()
        cached = self._load_active_runtime()
        if (
            not cached
            or not str(cached.get("runtime_name") or "").strip()
            or not isinstance(cached.get("connection_info"), Mapping)
        ):
            raise StudioError(
                "DF618",
                "No active Colab runtime is available for download.",
            )
        token = self.token_store.ensure_fresh_access_token(client_id=cfg.client_id)
        if not token:
            raise StudioError(
                "DF618",
                "Google Colab OAuth is not connected. Sign in with `dforge studio colab-login`.",
            )
        client = self._colab_client_factory(token)
        dl_res = client.download_file_to_path(
            dict(cached["connection_info"]),
            clean_remote,
            dest_path,
            expected_sha256=expected_sha256.strip() or None,
            expected_size_bytes=expected_size_bytes,
            timeout_s=float(timeout_s),
        )
        self._save_active_runtime({**cached, "last_used_at": utc_now_iso()})
        return {
            "ok": True,
            "remote_path": clean_remote,
            "destination": str(dest_path),
            **dl_res,
            "active_runtime": self._redacted_active_runtime(cfg),
        }

    def colab_exec_cell(
        self,
        *,
        code: str,
        execution_mode: str = "",
        runtime_spec: str = "",
        timeout_s: int = 120,
        reset_runtime: bool = False,
        allow_create: bool = True,
    ) -> dict[str, Any]:
        """Execute an interactive Python scratchpad cell on warm Colab runtime or local Python."""
        if not isinstance(code, str) or "\x00" in code or not code.strip() or len(code) > 65536:
            raise StudioError("DF618", "code must be a non-empty Python snippet up to 65536 chars")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, int)
            or timeout_s < 5
            or timeout_s > 600
        ):
            raise StudioError("DF618", "timeout_s must be an integer between 5 and 600")
        cfg = self.get_config()
        mode_clean = (execution_mode or "").strip()
        if mode_clean and mode_clean not in VALID_EXECUTION_MODES:
            raise StudioError(
                "DF618",
                "execution_mode must be colab_api, notebook_fallback, local, local_mlx, or ssh_remote",
            )
        effective_mode = mode_clean or cfg.execution_mode
        resolved_spec = (runtime_spec or "").strip() or cfg.default_spec
        if effective_mode == "notebook_fallback":
            raise StudioError("DF618", "Notebook fallback cannot execute cells. Export a notebook or explicitly select local mode.")

        redacted = self._redacted_active_runtime(cfg)
        if (
            reset_runtime
            or (redacted.get("active") and redacted.get("expired"))
            or (
                effective_mode == "colab_api"
                and redacted.get("active")
                and redacted.get("spec_id") != resolved_spec
            )
        ):
            self.colab_disconnect(suppress_errors=True)

        started_ms = time.monotonic()
        if effective_mode == "colab_api":
            res = self._exec_scratchpad_colab(
                cfg=cfg,
                code=code,
                spec_id=resolved_spec,
                timeout_s=timeout_s,
                allow_create=allow_create,
            )
            elapsed_ms = max(1, int((time.monotonic() - started_ms) * 1000))
            return {
                "ok": bool(res["ok"]),
                "execution_mode": effective_mode,
                "runtime_spec": res["spec_id"],
                "reused_runtime": bool(res["reused"]),
                "stdout": res["stdout"],
                "stderr": res["stderr"],
                "events": res["events"],
                "duration_ms": elapsed_ms,
                "active_runtime": self._redacted_active_runtime(cfg),
            }

        if effective_mode == "ssh_remote":
            res = exec_ssh_cell(
                host=cfg.ssh_host,
                vault=self.secret_vault,
                code=code,
                timeout_s=timeout_s,
                runner=self._ssh_runner,
            )
            elapsed_ms = max(1, int((time.monotonic() - started_ms) * 1000))
            return {
                "ok": bool(res["ok"]),
                "execution_mode": effective_mode,
                "runtime_spec": str(res.get("resolved_runtime_spec") or f"ssh:{cfg.ssh_host.display_target()}"),
                "reused_runtime": False,
                "stdout": res["stdout"],
                "stderr": res["stderr"],
                "events": res["events"],
                "duration_ms": elapsed_ms,
                "active_runtime": self._redacted_active_runtime(cfg),
            }

        res = self._exec_scratchpad_local(cfg=cfg, code=code, timeout_s=timeout_s, execution_mode=effective_mode)
        elapsed_ms = max(1, int((time.monotonic() - started_ms) * 1000))
        return {
            "ok": bool(res["ok"]),
            "execution_mode": effective_mode,
            "runtime_spec": "local_mlx" if effective_mode == "local_mlx" else f"local_{cfg.local_device}",
            "reused_runtime": False,
            "stdout": res["stdout"],
            "stderr": res["stderr"],
            "events": res["events"],
            "duration_ms": elapsed_ms,
            "active_runtime": self._redacted_active_runtime(cfg),
        }

    def _colab_hf_env_preamble(self) -> tuple[str, str]:
        """Return (silent env preamble, secret for output redaction) when HF_TOKEN is stored."""
        token = self._read_hf_token()
        if not token:
            return "", ""
        # Inject into kernel env without logging, echoing, or writing to disk.
        preamble = (
            "import os as _df_os\n"
            f"_df_hf = {token!r}\n"
            "_df_os.environ.setdefault('HF_TOKEN', _df_hf)\n"
            "_df_os.environ.setdefault('HUGGING_FACE_HUB_TOKEN', _df_hf)\n"
            "del _df_hf, _df_os\n"
        )
        return preamble, token

    @staticmethod
    def _scrub_hf_secret(text: str, secret: str) -> str:
        if not secret or not text:
            return text
        return text.replace(secret, "[REDACTED_HF_TOKEN]")

    def _exec_scratchpad_colab(
        self,
        *,
        cfg: ColabConfig,
        code: str,
        spec_id: str,
        timeout_s: int = 120,
        allow_create: bool = True,
    ) -> dict[str, Any]:
        token = self.token_store.ensure_fresh_access_token(client_id=cfg.client_id)
        if not token:
            raise StudioError(
                "DF618",
                "Google Colab OAuth is not connected. Sign in with `dforge studio colab-login` or pass `--mode local`.",
            )
        hf_preamble, hf_secret = self._colab_hf_env_preamble()
        effective_code = f"{hf_preamble}{code}" if hf_preamble else code
        client = self._colab_client_factory(token)
        cached = self._load_active_runtime()
        reused = False
        res: dict[str, Any] | None = None
        resolved_spec_id = spec_id

        if (
            cached
            and str(cached.get("spec_id") or "") == spec_id
            and isinstance(cached.get("connection_info"), Mapping)
            and str(cached.get("runtime_name") or "").strip()
        ):
            try:
                res = client.execute_code_on_jupyter(
                    dict(cached["connection_info"]),
                    effective_code,
                    job_tag="scratchpad_cell",
                    timeout_s=float(timeout_s),
                )
                reused = True
                self._save_active_runtime(
                    {
                        **cached,
                        "last_used_at": utc_now_iso(),
                    }
                )
            except ColabExecutionNotStartedError:
                self.colab_disconnect(suppress_errors=True)
                cached = None
                if not allow_create:
                    raise StudioError(
                        "DF618",
                        "Active Colab runtime expired or was recycled; refusing to provision a blank VM (allow_create=False).",
                    )

        if res is None:
            if not allow_create:
                raise StudioError(
                    "DF618",
                    "No active Colab runtime is running; refusing to provision a blank VM (allow_create=False).",
                )
            fallback_keys: list[dict[str, str]] | None = None
            primary_key = to_colab_runtime_key(spec_id)
            if cfg.allow_gpu_fallback and primary_key["variant"] == "VARIANT_GPU":
                candidates = build_colab_fallback_candidates(spec_id, fallback_order=cfg.colab_gpu_fallback_order)[1:]
                if candidates:
                    fallback_keys = [to_colab_runtime_key(cand) for cand in candidates]
            runtime = client.create_runtime(primary_key, fallback_specs=fallback_keys)
            resolved_spec_id = str(runtime.get("_resolved_spec_id") or spec_id)
            runtime_name = str(runtime.get("name") or "").strip()
            conn_info = runtime.get("connectionInfo")
            if not runtime_name or not isinstance(conn_info, Mapping):
                if runtime_name:
                    with contextlib.suppress(StudioError):
                        client.delete_runtime(runtime_name)
                raise StudioError("DF099", "Colab runtime missing connection info")
            now_iso = utc_now_iso()
            self._save_active_runtime(
                {
                    "runtime_name": runtime_name,
                    "spec_id": resolved_spec_id,
                    "started_at": now_iso,
                    "last_used_at": now_iso,
                    "connection_info": dict(conn_info),
                }
            )
            res = client.execute_code_on_jupyter(
                dict(conn_info),
                effective_code,
                job_tag="scratchpad_cell",
                timeout_s=float(timeout_s),
            )
            self._save_active_runtime(
                {
                    "runtime_name": runtime_name,
                    "spec_id": resolved_spec_id,
                    "started_at": now_iso,
                    "last_used_at": utc_now_iso(),
                    "connection_info": dict(conn_info),
                }
            )

        stdout = self._scrub_hf_secret(str(res.get("stdout") or "").replace("\x00", ""), hf_secret)[:65536]
        ws_stderr = self._scrub_hf_secret(str(res.get("stderr") or "").replace("\x00", "").strip(), hf_secret)
        ws_err = self._scrub_hf_secret(str(res.get("error") or "").replace("\x00", "").strip(), hf_secret)
        raw_result = res.get("result")
        result_err = ""
        if isinstance(raw_result, Mapping):
            err_name = str(raw_result.get("ename") or "").strip()
            err_val = str(raw_result.get("evalue") or "").strip()
            if err_name or err_val:
                result_err = self._scrub_hf_secret(f"{err_name}: {err_val}".strip(": "), hf_secret)
        kernel_err = ws_err or result_err
        stderr_parts: list[str] = []
        if ws_stderr:
            stderr_parts.append(ws_stderr)
        for part in (ws_err, result_err):
            if part and not any(part in existing for existing in stderr_parts):
                stderr_parts.append(part)
        stderr = "\n".join(stderr_parts)[:65536]
        events = list(res.get("events") or parse_dataforge_events(stdout))
        status_ok = str(res.get("status") or "ok").lower() == "ok" and not kernel_err
        return {
            "ok": status_ok,
            "spec_id": resolved_spec_id,
            "reused": reused,
            "stdout": stdout,
            "stderr": stderr,
            "events": events,
        }

    def _exec_scratchpad_local(
        self,
        *,
        cfg: ColabConfig,
        code: str,
        timeout_s: int,
        execution_mode: str = "local",
    ) -> dict[str, Any]:
        python_exe = resolve_local_python(cfg.local_python)
        if not python_exe and not getattr(sys, "frozen", False) and sys.executable:
            python_exe = sys.executable
        if not python_exe:
            raise StudioError(
                "DF618",
                "No local Python interpreter found. Configure Local Python or select Colab API mode.",
            )
        try:
            result = self._local_runner(
                script=code.rstrip() + "\n",
                work_dir=self.scratchpad_dir,
                uploads=(),
                python_executable=python_exe,
                job_tag="scratchpad_cell",
                device_preference=cfg.local_device,
                execution_mode=execution_mode,
                workspace_dir=self.workspace,
                timeout_s=timeout_s,
            )
        except StudioError as exc:
            return {"ok": False, "stdout": "", "stderr": exc.message, "events": []}
        stdout = str(result.get("stdout") or result.get("stdout_tail") or "").replace("\x00", "")[:65536]
        return {
            "ok": True, "stdout": stdout, "stderr": "",
            "events": result.get("events") or parse_dataforge_events(stdout),
        }

    def _open_finetune_artifact(self, path: str | Path, kind: str):
        try:
            source = _workspace_dir(path)
            if not source.is_relative_to(_workspace_dir(self.workspace)) or any(
                part.casefold() == ".secrets" for part in source.parts
            ):
                raise ValueError("Artifact is outside the allowed workspace paths")
            return open_artifact_file(source)
        except (OSError, ValueError):
            raise StudioError("DF618", f"Could not safely read the {kind}") from None

    def _export_finetune_preferences(
        self,
        config: FinetuneJobConfig,
        *,
        output_name: str,
        manifest_artifact_id: str | None = None,
        records: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        trait = (config.pair_trait_filter or "").strip() or None
        if records is not None or config.preference_source == "dataset":
            if records is None:
                manifest = require_text(manifest_artifact_id, "manifest_artifact_id", max_chars=256)
                _, records = read_dataset_export_rows(self.workspace, manifest)
            report = export_preference_from_dataset_rows(self.workspace, records, trait=trait, output_name=output_name)
            if not report["valid_count"]:
                raise StudioError("DF618", "No valid preference rows found for DPO/ORPO training")
        else:
            report = export_preference_jsonl(self.workspace, trait=trait, output_name=output_name)
            if not report["valid_count"]:
                raise StudioError("DF618", "Add valid contrastive pairs before launching DPO/ORPO training")
        return report

    def export_colab_notebook(
        self,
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
        return service_training.service_export_colab_notebook(
            self,
            base_model=base_model,
            manifest_artifact_id=manifest_artifact_id,
            epochs=epochs,
            lora_r=lora_r,
            learning_rate=learning_rate,
            runtime_spec=runtime_spec,
            vaccine_vector_id=vaccine_vector_id,
            lisa_layers=lisa_layers,
            scratchpad_code=scratchpad_code,
            training_objective=training_objective,
            beta=beta,
            preference_source=preference_source,
            pair_trait_filter=pair_trait_filter,
            resume_from_checkpoint=resume_from_checkpoint,
            colab_gpu_fallback_order=colab_gpu_fallback_order,
            pro_config=pro_config,
        )

    notebook_export = export_colab_notebook

    def estimate_vram(self, **kwargs: Any) -> dict[str, Any]:
        return service_training.service_estimate_vram(self, **kwargs)

    def export_training_preset(self, **kwargs: Any) -> dict[str, Any]:
        return service_training.service_export_training_preset(self, **kwargs)

    def import_training_preset(self, **kwargs: Any) -> dict[str, Any]:
        return service_training.service_import_training_preset(self, **kwargs)

    def colab_list_specs(self) -> dict[str, Any]:
        cfg = self.get_config()
        if cfg.execution_mode == "colab_api":
            try:
                token = self.token_store.ensure_fresh_access_token(client_id=cfg.client_id)
            except StudioError as exc:
                return {
                    "specs": [dict(item) for item in DEFAULT_COLAB_SPECS],
                    "source": "cached_catalog",
                    "warning": _sanitize_studio_error(exc.message),
                }
            if token:
                try:
                    client = self._colab_client_factory(token)
                    live_specs = client.list_runtime_specs()
                    if live_specs:
                        return {"specs": live_specs, "source": "live_api"}
                except StudioError as exc:
                    return {
                        "specs": [dict(item) for item in DEFAULT_COLAB_SPECS],
                        "source": "cached_catalog",
                        "warning": _sanitize_studio_error(exc.message),
                    }
        return {
            "specs": [dict(item) for item in DEFAULT_COLAB_SPECS],
            "source": "cached_catalog",
        }

    def import_sft_file(
        self,
        *,
        source_path: str | Path,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        """Import a .jsonl, .csv, or .tsv SFT pairs file directly into a verified M11 dataset."""
        return import_sft_pairs_file(
            self.workspace,
            source_path,
            display_name=display_name,
        )

    def pairs_list(self, *, trait: str | None = None) -> dict[str, Any]:
        all_pairs = self.pair_store.list_pairs()
        target_trait = trait.strip() if isinstance(trait, str) and trait.strip() else None
        pairs = [item for item in all_pairs if item.trait == target_trait] if target_trait else all_pairs
        traits = sorted({item.trait for item in all_pairs})
        return {
            "pairs": [item.to_dict() for item in pairs],
            "traits": traits,
            "total": len(pairs),
        }

    def pairs_add(
        self,
        *,
        trait: str,
        prompt: str,
        positive_response: str,
        negative_response: str,
        tags: Sequence[str] = (),
    ) -> dict[str, Any]:
        pair, created = self.pair_store.add_pair(
            trait=trait,
            prompt=prompt,
            positive_response=positive_response,
            negative_response=negative_response,
            tags=tags,
        )
        return {"pair": pair.to_dict(), "created": created}

    def pairs_delete(self, *, pair_id: str) -> dict[str, Any]:
        deleted = self.pair_store.delete_pair(pair_id)
        return {"pair_id": pair_id, "deleted": deleted}

    def pairs_export_preference(
        self, *, trait: str | None = None, output_name: str | None = None,
    ) -> dict[str, Any]:
        return export_preference_jsonl(self.workspace, trait=trait, output_name=output_name)

    def eval_diff_runs(
        self, *, run_ids: Sequence[str], metrics: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        return service_eval.eval_diff_runs(self, run_ids=run_ids, metrics=metrics)

    def eval_run_rubric(
        self,
        *,
        rubric: Mapping[str, Any],
        suite_name: str | None = None,
        run_id: str | None = None,
        adapter_path: str | None = None,
        samples: Sequence[Mapping[str, Any]] | None = None,
        execution_mode: str | None = None,
        runtime_spec: str | None = None,
        expected_sample_ids: Sequence[str] | None = None,
        runtime_attestation: dict[str, Any] | None = None,
        requested_runtime: RequestedRuntime | Mapping[str, Any] | None = None,
        effective_runtime: EffectiveRuntime | Mapping[str, Any] | None = None,
        memory_telemetry: MemoryTelemetry | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return service_eval.eval_run_rubric(
            self, rubric=rubric, suite_name=suite_name, run_id=run_id, adapter_path=adapter_path,
            samples=samples, execution_mode=execution_mode, runtime_spec=runtime_spec,
            expected_sample_ids=expected_sample_ids,
            runtime_attestation=runtime_attestation, requested_runtime=requested_runtime,
            effective_runtime=effective_runtime, memory_telemetry=memory_telemetry,
        )

    def eval_results_list(self, *, limit: int = 20, run_id: str | None = None) -> dict[str, Any]:
        return service_eval.eval_results_list(self, limit=limit, run_id=run_id)

    def pairs_from_dataset(
        self,
        *,
        manifest_artifact_id: str,
        trait: str,
        limit: int = 50,
    ) -> dict[str, Any]:
        return import_pairs_from_dataset(
            self.workspace,
            manifest_artifact_id,
            trait=trait,
            limit=limit,
        )

    def vectors_list(self) -> dict[str, Any]:
        if not self.vectors_dir.is_dir():
            return {"vectors": []}
        vectors = [
            SteeringVectorArtifact.from_dict(json.loads(path.read_text(encoding="utf-8"))).to_dict()
            for path in sorted(self.vectors_dir.glob("*.json"))
        ]
        vectors.sort(key=lambda item: item["created_at"], reverse=True)
        return {"vectors": vectors}

    def runs_list(self) -> dict[str, Any]:
        if not self.runs_dir.is_dir():
            return {"runs": []}
        paths = sorted(self.runs_dir.glob("*.json"))
        # Read already-cached entries before misses so scans > _MAX_RUN_SUMMARIES do not thrash LRU.
        if sys.platform != "win32":
            with _RUN_SUMMARY_LOCK:
                cached_keys = set(_RUN_SUMMARIES)
            paths.sort(key=lambda path: os.path.abspath(path) not in cached_keys)
        runs = []
        for path in paths:
            summary = _run_list_summary(path)
            if self._is_stale_run(summary["status"], summary["updated_at"]):
                # Cached summaries omit train_step events. Only persist full records.
                self._load_run(path.stem)
                summary = _run_list_summary(path)
            # Check local training references outside the cached JSON. Files can move independently.
            unavailable = []
            for key in ("sft_jsonl_path", "adapter_zip_path"):
                reference = summary["artifacts"].get(key)
                if not reference:
                    continue
                try:
                    with self._open_finetune_artifact(reference, key):
                        pass
                except (OSError, ValueError, StudioError):
                    unavailable.append(key)
            if unavailable:
                summary["unavailable_artifacts"] = unavailable
            runs.append(summary)
        runs.sort(key=lambda item: item["updated_at"], reverse=True)
        return {"runs": runs}

    def wait_for_background_jobs(self, *, timeout_s: float | None = None) -> bool:
        """Wait for this workspace's active runs; False means the wait timed out."""
        return wait_for_active_runs(workspace=self.workspace, timeout_s=timeout_s)

    def cancel_run(self, *, run_id: str) -> dict[str, Any]:
        """Cancel an active Studio run, terminate any local worker, and persist terminal state."""
        clean_id = require_text(run_id, "run_id", max_chars=128)
        run = self._load_run(clean_id)
        if run.status in _TERMINAL_RUN_STATUSES:
            return {"run": run.to_dict(), "already_terminal": True}

        key = (str(self.workspace.resolve()), clean_id)
        with _ACTIVE_RUN_LOCK:
            handle = _ACTIVE_RUN_HANDLES.get(key)
        if handle is not None:
            if self._compute_backends.has(handle.backend_name):
                self._compute_backends.get(handle.backend_name).cancel(handle)
            else:
                handle.cancel_event.set()
                if handle.proc is not None:
                    terminate_local_process_tree(handle.proc)
                if handle.cancel_callback is not None:
                    handle.cancel_callback()

        events = bounded_telemetry_events(run.events)
        if not events or events[-1].get("stage") != "cancelled":
            append_telemetry_event(events, {"stage": "cancelled", "message": "Cancelled by user"})
        updated = StudioRunRecord(
            run_id=run.run_id,
            kind=run.kind,
            status="cancelled",
            execution_mode=run.execution_mode,
            base_model=run.base_model,
            runtime_spec=run.runtime_spec,
            created_at=run.created_at,
            updated_at=utc_now_iso(),
            config_summary=dict(run.config_summary),
            artifacts=dict(run.artifacts),
            events=tuple(events),
            error=run.error,
        )
        self._save_run(updated)
        return {"run": updated.to_dict(), "already_terminal": False}

    def overview(self) -> dict[str, Any]:
        datasets: list[dict[str, Any]] = []
        state_db = self.workspace / "state" / "dataforge.sqlite"
        artifacts_dir = self.workspace / "artifacts"
        if state_db.is_file() and artifacts_dir.is_dir():
            try:
                page = DatasetReviewService(state_db, artifacts_dir).dataset_list(
                    limit="20",
                    cursor="",
                )
                datasets = list(page.get("datasets", []))
            except DesktopDataError:
                datasets = []
        pairs = self.pair_store.list_pairs()
        vectors = self.vectors_list()["vectors"]
        runs = self.runs_list()["runs"]
        colab_st = self.colab_status()
        return {
            "pillars": {k: list(v) for k, v in STUDIO_PILLARS.items()},
            "frozen_modules": list(FROZEN_TRACK_B_MODULES),
            "base_models": list(DEFAULT_BASE_MODELS),
            "colab": colab_st,
            "local": {
                "local_python": colab_st.get("local_python", ""),
                "local_device": colab_st.get("local_device", "auto"),
            },
            "datasets": datasets,
            "counts": {
                "datasets": len(datasets),
                "pairs": len(pairs),
                "vectors": len(vectors),
                "runs": len(runs),
            },
            "vectors": vectors,
            "runs": runs[:20],
        }

    def _runtime_spec_for_mode(
        self,
        mode: ExecutionMode,
        cfg: ColabConfig,
        requested_spec: str | None = None,
    ) -> str:
        if mode == "local_mlx":
            return "local_mlx"
        if mode == "local":
            return f"local_{cfg.local_device}"
        if mode == "ssh_remote":
            return f"ssh:{cfg.ssh_host.display_target()}"
        if mode == "kaggle_api":
            return requested_spec or cfg.kaggle.default_spec
        return requested_spec or cfg.default_spec

    def _resolve_execution(self, requested_mode: ExecutionMode | None) -> tuple[ExecutionMode, str | None]:
        cfg = self.get_config()
        mode: ExecutionMode = requested_mode or cfg.execution_mode
        if mode not in VALID_EXECUTION_MODES:
            raise StudioError(
                "DF618",
                "execution_mode must be colab_api, notebook_fallback, local, local_mlx, ssh_remote, or kaggle_api",
            )
        if mode == "notebook_fallback" or mode in LOCAL_EXECUTION_MODES or mode in {"ssh_remote", "kaggle_api"}:
            return mode, None
        token = self.token_store.ensure_fresh_access_token(client_id=cfg.client_id)
        return mode, token

    def _launch_compute(
        self,
        *,
        mode: str,
        uploads: Sequence[tuple[str, bytes | Path]],
        script: str,
        job_tag: str,
        token: str | None = None,
        spec_id: str = "",
        download_dir: Path | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        on_process_start: Callable[[Any], None] | None = None,
        allow_gpu_fallback: bool = False,
        colab_gpu_fallback_order: Sequence[str] | None = None,
        resume_from_checkpoint: str | None = None,
        readonly_mount_dirs: Sequence[Path] = (),
        bundle_manifest_path: Path | None = None,
        allow_network: bool = False,
    ) -> dict[str, Any]:
        backend = self._compute_backends.get(mode)
        extra: dict[str, Any] = {}
        if token is not None:
            extra["token"] = str(token)
        if mode == "colab_api":
            extra["max_stream_download_bytes"] = _EXPORT_STREAM_DOWNLOAD_CAP_BYTES
            extra["max_direct_fallback_bytes"] = _EXPORT_DIRECT_DOWNLOAD_CAP_BYTES
        request = ComputeLaunchRequest(
            script=script,
            uploads=tuple(uploads),
            job_tag=job_tag,
            download_dir=download_dir,
            runtime_spec=spec_id,
            on_stage=on_stage,
            on_event=on_event,
            cancel_event=cancel_event,
            on_process_start=on_process_start,
            allow_gpu_fallback=allow_gpu_fallback,
            resume_from_checkpoint=resume_from_checkpoint,
            readonly_mount_dirs=tuple(readonly_mount_dirs),
            bundle_manifest_path=bundle_manifest_path,
            allow_network=bool(allow_network),
            extra=extra,
        )
        if colab_gpu_fallback_order is not None:
            request = replace(request, colab_gpu_fallback_order=tuple(colab_gpu_fallback_order))
        return backend.launch(request)

    def _run_local_compute(
        self,
        *,
        uploads: Sequence[tuple[str, bytes | Path]],
        script: str,
        job_tag: str,
        download_dir: Path | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        on_process_start: Callable[[Any], None] | None = None,
    ) -> dict[str, Any]:
        return self._launch_compute(
            mode="local",
            uploads=uploads,
            script=script,
            job_tag=job_tag,
            download_dir=download_dir,
            on_stage=on_stage,
            on_event=on_event,
            cancel_event=cancel_event,
            on_process_start=on_process_start,
        )

    def _run_remote_colab(
        self,
        *,
        token: str,
        spec_id: str,
        uploads: Sequence[tuple[str, bytes | Path]],
        script: str,
        job_tag: str,
        download_dir: Path | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        allow_gpu_fallback: bool = False,
    ) -> dict[str, Any]:
        return self._launch_compute(
            mode="colab_api",
            token=token,
            spec_id=spec_id,
            uploads=uploads,
            script=script,
            job_tag=job_tag,
            download_dir=download_dir,
            on_stage=on_stage,
            on_event=on_event,
            allow_gpu_fallback=allow_gpu_fallback,
        )

    def _record_failed_colab_run(
        self,
        *,
        run_id: str,
        kind: str,
        execution_mode: ExecutionMode,
        base_model: str,
        runtime_spec: str,
        created_at: str,
        config_summary: dict[str, Any],
        artifacts: dict[str, Any],
        error: str,
    ) -> StudioRunRecord:
        failed_run = StudioRunRecord(
            run_id=run_id,
            kind=kind,  # type: ignore[arg-type]
            status="failed",
            execution_mode=execution_mode,
            base_model=base_model,
            runtime_spec=runtime_spec,
            created_at=created_at,
            updated_at=utc_now_iso(),
            config_summary=config_summary,
            artifacts=artifacts,
            error=_sanitize_studio_error(error),
        )
        self._save_run(failed_run)
        return failed_run

    @staticmethod
    def _apply_colab_runtime_metadata(
        summary: dict[str, Any],
        *,
        requested_spec: str,
        remote_res: Mapping[str, Any],
    ) -> str:
        final_spec = str(remote_res.get("resolved_runtime_spec") or requested_spec)
        if remote_res.get("local_compute"):
            summary["local_compute"] = True
            summary["gpu_auto_shutdown"] = False
            return final_spec
        if remote_res.get("ssh_remote"):
            summary["ssh_remote"] = True
            summary["gpu_auto_shutdown"] = False
            return final_spec
        summary["gpu_auto_shutdown"] = bool(remote_res.get("gpu_auto_shutdown"))
        if final_spec != requested_spec:
            summary["requested_runtime_spec"] = requested_spec
            summary["gpu_fallback_used"] = True
        return final_spec

    def _release_colab_runtime(
        self,
        *,
        client: ColabApiClient,
        token: str,
        runtime_name: str,
        suppress_errors: bool,
    ) -> bool:
        """Delete the ephemeral Colab runtime right after execution, refreshing expired tokens if needed."""
        return self._colab_backend.release_runtime(
            client=client,
            token=token,
            runtime_name=runtime_name,
            suppress_errors=suppress_errors,
        )

    def finetune_launch(
        self,
        *,
        base_model: str,
        manifest_artifact_id: str | None = None,
        records: Sequence[Mapping[str, Any]] | None = None,
        epochs: int = 1,
        lora_r: int = 16,
        learning_rate: float = 2e-4,
        runtime_spec: str | None = None,
        execution_mode: ExecutionMode | None = None,
        vaccine_vector_id: str | None = None,
        output_name: str | None = None,
        lisa_layers: int = 0,
        async_mode: bool = False,
        model_revision: str = "",
        training_objective: Literal["sft", "dpo", "orpo"] = "sft",
        beta: float = 0.1,
        preference_source: Literal["pairs", "dataset"] = "pairs",
        pair_trait_filter: str | None = None,
        resume_from_checkpoint: str | None = None,
        colab_gpu_fallback_order: Sequence[str] | None = None,
        pro_config: ProTrainingConfig | Mapping[str, Any] | None = None,
        _fork_operation: str | None = None,
    ) -> dict[str, Any]:
        cfg = self.get_config()
        resolved_revision = validate_hf_revision(model_revision, required=False) or ""
        resolved_mode = execution_mode or cfg.execution_mode
        is_local_mode = resolved_mode in LOCAL_EXECUTION_MODES
        is_ssh_mode = resolved_mode == "ssh_remote"
        resolved_spec = self._runtime_spec_for_mode(resolved_mode, cfg, runtime_spec)
        resolved_order = (
            cfg.colab_gpu_fallback_order if colab_gpu_fallback_order is None
            else normalize_colab_fallback_order(colab_gpu_fallback_order)
        )
        is_preference = training_objective in {"dpo", "orpo"}

        now = utc_now_iso()
        run_id = f"ft-{uuid4().hex}"
        if _fork_operation is not None:
            from uuid import UUID
            run_id = f"ft-{UUID(_fork_operation).hex}"
        resolved_out_name = output_name or run_id
        pair_trait_filter = (pair_trait_filter or "").strip() or None
        ft_cfg = FinetuneJobConfig(
            base_model=base_model,
            sft_jsonl_path="sft_dataset.jsonl",
            output_name=resolved_out_name,
            epochs=epochs,
            lora_r=lora_r,
            learning_rate=learning_rate,
            runtime_spec=resolved_spec,
            lisa_layers=int(lisa_layers),
            model_revision=resolved_revision,
            training_objective=training_objective,
            beta=beta,
            preference_source=preference_source,
            pair_trait_filter=pair_trait_filter,
            resume_from_checkpoint=resume_from_checkpoint,
            colab_gpu_fallback_order=resolved_order,
            pro_config=pro_config,
        )
        is_seq2seq = is_seq2seq_translation_model(base_model)
        recipe_task = "text_seq2seq" if is_seq2seq else f"text_{training_objective}"
        model_family = "seq2seq" if is_seq2seq else "causal_lm"
        capabilities = RecipeCapabilities(execution_mode=resolved_mode)
        if (is_preference and is_seq2seq) or (
            resolved_mode == "local_mlx" and (is_preference or (resume_from_checkpoint or "").strip())
        ):
            # Use the recipe compiler's validation error before resolving credentials or exporting data.
            self._recipe_registry.compile(
                task=recipe_task,
                model_family=model_family,
                bundle=ft_cfg,
                capabilities=capabilities,
                options={"task": recipe_task, "model_family": model_family},
                script_renderer=render_unsloth_training_script,
                notebook_writer=write_unsloth_notebook,
            )
        _, token = self._resolve_execution(resolved_mode)
        artifacts: dict[str, str] = {}
        if is_preference:
            if records is not None:
                ft_cfg = replace(ft_cfg, preference_source="dataset")
            pref_report = self._export_finetune_preferences(
                ft_cfg,
                manifest_artifact_id=manifest_artifact_id,
                records=records,
                output_name=output_name or f"{training_objective}_{run_id}",
            )
            dataset_path = pref_report["path"]
            record_count = pref_report["valid_count"]
            artifacts.update(preference_jsonl_path=dataset_path, preference_sha256=pref_report["sha256"])
            dataset_bundle = {"preference_bundle": pref_report}
        else:
            sft_bundle = export_unsloth_sft_jsonl(
                self.workspace,
                manifest_artifact_id=manifest_artifact_id,
                records=records,
            )
            dataset_path = sft_bundle.sft_jsonl_path
            record_count = sft_bundle.record_count
            dataset_bundle = {"sft_bundle": sft_bundle.to_dict()}
        vaccine_vec_path = self._load_vector(vaccine_vector_id).vector_path if vaccine_vector_id else None
        if vaccine_vec_path:
            with self._open_finetune_artifact(vaccine_vec_path, "vaccine vector"):
                pass
        ft_cfg = replace(
            ft_cfg,
            sft_jsonl_path=dataset_path,
            vaccine_vector_path=vaccine_vec_path,
        )
        raw_dataset_digest = artifacts.get("preference_sha256") if is_preference else sft_bundle.sha256
        dataset_digest = (
            str(raw_dataset_digest)
            if str(raw_dataset_digest).startswith("sha256:")
            else f"sha256:{raw_dataset_digest}"
        )
        nb_path = self.notebooks_dir / f"{run_id}_unsloth.ipynb"
        job_plan = service_training.compile_text_training(
            self,
            task=recipe_task,
            model_family=model_family,
            bundle=ft_cfg,
            capabilities=capabilities,
            dataset_digest=dataset_digest,
            notebook_destination=nb_path,
        )
        digest_metadata = service_training.effective_settings_metadata(job_plan.options)
        dataset_bundle.update(digest_metadata)
        script_text = job_plan.script_text
        script_path = self.scripts_dir / f"{run_id}_unsloth.py"
        atomic_write_text(script_path, script_text)

        artifacts.update(sft_jsonl_path=dataset_path, notebook_path=str(nb_path), script_path=str(script_path))
        base_cfg_summary: dict[str, Any] = {
            "epochs": epochs,
            "lora_r": lora_r,
            "learning_rate": learning_rate,
            "record_count": record_count,
            "vaccine_vector_id": vaccine_vector_id,
            "training_objective": training_objective,
            "preference_source": ft_cfg.preference_source,
            "colab_gpu_fallback_order": list(resolved_order),
            "recipe_id": job_plan.recipe_id,
            "recipe_version": job_plan.recipe_version,
            "plan_digest": job_plan.plan_digest,
            **digest_metadata,
        }
        if pro_config and resolved_mode == "local":
            from .training_config import parse_pro_training_config
            base_cfg_summary["fork_pro_config"] = parse_pro_training_config(pro_config).to_canonical_dict()
        if manifest_artifact_id and not records:
            base_cfg_summary["manifest_artifact_id"] = manifest_artifact_id
        base_cfg_summary["dataset_digest"] = dataset_digest
        if resolved_revision:
            base_cfg_summary["model_revision"] = resolved_revision
        if is_preference:
            base_cfg_summary["beta"] = beta
        if pair_trait_filter:
            base_cfg_summary["pair_trait_filter"] = pair_trait_filter
        if resume_from_checkpoint:
            base_cfg_summary["resume_from_checkpoint"] = redact_colab_sensitive_text(resume_from_checkpoint)
        if int(lisa_layers) > 0:
            base_cfg_summary["lisa_layers"] = int(lisa_layers)

        latest_checkpoint: str | None = None
        latest_checkpoint_id: str | None = None

        def _track_checkpoint(event: Mapping[str, Any]) -> None:
            nonlocal latest_checkpoint, latest_checkpoint_id
            if event.get("stage") in {"checkpoint", "checkpoint_flushed"}:
                path = event.get("checkpoint_path") or event.get("path") or event.get("checkpoint")
                if (
                    isinstance(path, str) and path.strip() and "[REDACTED" not in path
                    and redact_colab_sensitive_text(path) == path
                ):
                    with contextlib.suppress(StudioError):
                        validate_checkpoint_path(path)
                        latest_checkpoint = path
                        latest_checkpoint_id = event.get("checkpoint_id")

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
            fallback_state: Mapping[str, Any] | None = None,
        ) -> StudioRunRecord:
            for event in events:
                _track_checkpoint(event)
            events = tuple(_redact_colab_output(bounded_telemetry_events(events)))
            merged_artifacts = dict(artifacts)
            if extra_artifacts:
                merged_artifacts.update(extra_artifacts)
            merged_summary = dict(base_cfg_summary)
            if fallback_state is not None:
                merged_summary["colab_fallback"] = fallback_state
            if latest_checkpoint is not None:
                merged_artifacts["latest_checkpoint"] = latest_checkpoint
                if latest_checkpoint_id:
                    merged_artifacts["latest_checkpoint_id"] = latest_checkpoint_id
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
                    merged_summary["gpu_fallback_used"] = True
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
            else:
                step_ev = next(
                    (
                        ev
                        for ev in reversed(events)
                        if isinstance(ev, Mapping)
                        and ev.get("stage") == "train_step"
                        and isinstance(ev.get("loss"), (int, float))
                    ),
                    None,
                )
                if step_ev is not None:
                    merged_summary["train_loss"] = step_ev["loss"]
            if "train_rows" in completed_ev:
                merged_summary["train_rows"] = completed_ev["train_rows"]
            rec = StudioRunRecord(
                run_id=run_id,
                kind="finetune",
                status=cur_status,
                execution_mode=resolved_mode,
                base_model=base_model,
                runtime_spec=final_runtime_spec,
                created_at=now,
                updated_at=utc_now_iso(),
                config_summary=merged_summary,
                artifacts=merged_artifacts,
                events=events,
                error=error,
            )
            self._save_run(rec)
            return rec

        can_execute_live = (
            (resolved_mode == "colab_api" and bool(token))
            or is_local_mode
            or is_ssh_mode
        )
        if can_execute_live:
            dataset_file = Path(dataset_path)
            sources = [(dataset_file, "training dataset")]
            if vaccine_vec_path:
                sources.append((Path(vaccine_vec_path), "vaccine vector"))
            download_dir = self.studio_dir / "adapters" / run_id
            live_lock = threading.Lock()

            def _execute_live(
                on_stage_cb: Callable[[str], None] | None = None,
                on_event_cb: Callable[[dict[str, Any]], None] | None = None,
                cancel_event: threading.Event | None = None,
                on_process_start: Callable[[Any], None] | None = None,
            ) -> dict[str, Any]:
                # Backends reopen upload paths. Stage private copies from checked file handles.
                with tempfile.TemporaryDirectory(prefix="dataforge-finetune-") as staging_dir:
                    staging_path = _workspace_dir(staging_dir)
                    uploads: list[tuple[str, bytes | Path]] = []
                    for path, kind in sources:
                        staged = staging_path / path.name
                        with self._open_finetune_artifact(path, kind) as source, staged.open("xb") as snapshot:
                            shutil.copyfileobj(source, snapshot)
                        uploads.append((path.name, staged))
                    return self._launch_compute(
                        mode=resolved_mode,
                        token=token,
                        spec_id=resolved_spec,
                        uploads=uploads,
                        script=script_text,
                        job_tag=run_id,
                        download_dir=download_dir,
                        on_stage=on_stage_cb,
                        on_event=on_event_cb,
                        cancel_event=cancel_event,
                        on_process_start=on_process_start,
                        allow_gpu_fallback=cfg.allow_gpu_fallback,
                        colab_gpu_fallback_order=resolved_order,
                        resume_from_checkpoint=resume_from_checkpoint,
                    )

            if async_mode:
                live_events: list[dict[str, Any]] = []
                initial_stage = "running_training" if (is_local_mode or is_ssh_mode) else "allocating_gpu"
                stage_state = {"status": initial_stage}
                run_key = (str(self.workspace.resolve()), run_id)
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
                        if self._load_run(run_id).status == "cancelled":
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
                        _track_checkpoint(ev)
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
                        downloaded = remote_res.get("downloaded_artifacts")
                        with live_lock:
                            if _is_cancelled():
                                _save_cancelled()
                                return
                            _make_record(
                                "completed",
                                events=tuple(remote_res.get("events") or live_events),
                                extra_artifacts=downloaded if isinstance(downloaded, Mapping) else None,
                                actual_runtime_spec=str(remote_res.get("resolved_runtime_spec") or resolved_spec),
                                gpu_auto_shutdown=bool(remote_res.get("gpu_auto_shutdown")),
                                local_compute=bool(remote_res.get("local_compute") or is_local_mode),
                                ssh_remote=bool(remote_res.get("ssh_remote") or is_ssh_mode),
                                fallback_state=remote_res.get("fallback_state"),
                            )
                    except StudioRunCancelled:
                        with live_lock:
                            _save_cancelled()
                    except Exception as exc:  # noqa: BLE001 - sanitize remote/local error into run record.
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
                return {
                    "run": initial_run.to_dict(),
                    **dataset_bundle,
                    "requires_oauth_for_live_api": False,
                }

            sync_events: list[dict[str, Any]] = []

            def _on_sync_event(event: dict[str, Any]) -> None:
                with live_lock:
                    _track_checkpoint(event)
                    append_telemetry_event(sync_events, event)

            try:
                remote_res = _execute_live(on_event_cb=_on_sync_event)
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
            downloaded = remote_res.get("downloaded_artifacts")
            with live_lock:
                run = _make_record(
                    "completed",
                    events=tuple(remote_res.get("events") or sync_events),
                    extra_artifacts=downloaded if isinstance(downloaded, Mapping) else None,
                    actual_runtime_spec=str(remote_res.get("resolved_runtime_spec") or resolved_spec),
                    gpu_auto_shutdown=bool(remote_res.get("gpu_auto_shutdown")),
                    local_compute=bool(remote_res.get("local_compute") or is_local_mode),
                    ssh_remote=bool(remote_res.get("ssh_remote") or is_ssh_mode),
                    fallback_state=remote_res.get("fallback_state"),
                )
            return {
                "run": run.to_dict(),
                **dataset_bundle,
                "requires_oauth_for_live_api": False,
            }

        requires_oauth = resolved_mode == "colab_api" and not token
        run = _make_record("ready_for_colab_notebook")
        return {
            "run": run.to_dict(),
            **dataset_bundle,
            "requires_oauth_for_live_api": requires_oauth,
        }

    def recipes_list(self) -> dict[str, Any]:
        """Return registered Studio training recipes and honest execution support metadata."""
        from .capability_registry import build_default_capability_registry

        cap_registry = build_default_capability_registry()
        items: list[dict[str, Any]] = []
        for recipe_id in self._recipe_registry.recipes():
            recipe = next(
                (r for r in self._recipe_registry._recipes if r.recipe_id == recipe_id),
                None,
            )
            version = str(getattr(recipe, "recipe_version", "1.0.0")) if recipe else "1.0.0"
            cap_entry = cap_registry.get(recipe_id)
            recipe_plan_only = bool(getattr(recipe, "plan_only", False))
            if cap_entry is not None:
                exec_support = cap_entry.execution_support
                release_tier = cap_entry.release_tier
                verification_status = cap_entry.verification_status
            elif recipe_plan_only:
                exec_support = "plan_only"
                release_tier = "planned"
                verification_status = "planned"
            else:
                exec_support = str(getattr(recipe, "execution_support", "executable"))
                release_tier = "preview" if exec_support == "plan_only" else "ga"
                verification_status = "planned" if exec_support == "plan_only" else "unknown"

            entry: dict[str, Any] = {
                "recipe_id": recipe_id,
                "recipe_version": version,
                "execution_support": exec_support,
                "plan_only": exec_support == "plan_only",
                "release_tier": release_tier,
                "verification_status": verification_status,
            }
            if recipe_id == "vlm.trl_sft.v1":
                entry.update(
                    {
                        "task": "vlm_sft",
                        "baseline": "apache-2.0-trl-peft",
                        "local_mlx_status": "preview_only",
                        "allow_unsloth_lgpl_default": False,
                    }
                )
            elif recipe_id == "text.causal.v1":
                entry["task"] = "text_sft|dpo|orpo"
            elif recipe_id == "text.seq2seq.v1":
                entry["task"] = "text_seq2seq"
            elif recipe_id == "text.mlx.v1":
                entry["task"] = "text_sft|mlx"
            elif recipe_id == "audio.whisper_lora.v1":
                entry["task"] = "audio_whisper_lora"
            elif recipe_id == "llm.advanced.v1":
                task_map = getattr(recipe, "_TASK_TO_RECIPE", {})
                sub_recipes = []
                for task_name, sub_id in task_map.items():
                    sub_cap = cap_registry.get(sub_id)
                    sub_entry: dict[str, Any] = {
                        "recipe_id": sub_id,
                        "task": task_name,
                        "execution_support": sub_cap.execution_support if sub_cap else "plan_only",
                        "plan_only": (sub_cap.execution_support if sub_cap else "plan_only") == "plan_only",
                        "release_tier": sub_cap.release_tier if sub_cap else "planned",
                        "verification_status": sub_cap.verification_status if sub_cap else "planned",
                    }
                    if sub_id == "llm.sft_dora_rslora.v1":
                        rslora_cap = cap_registry.get("llm.sft_rslora.v1")
                        sub_entry["variants"] = [
                            {
                                "variant": "dora",
                                "capability_id": sub_id,
                                "execution_support": "plan_only",
                                "plan_only": True,
                                "release_tier": "planned",
                                "verification_status": "planned",
                            },
                            {
                                "variant": "rslora",
                                "capability_id": "llm.sft_rslora.v1",
                                "execution_support": rslora_cap.execution_support if rslora_cap else "plan_only",
                                "plan_only": (rslora_cap.execution_support if rslora_cap else "plan_only") == "plan_only",
                                "release_tier": rslora_cap.release_tier if rslora_cap else "planned",
                                "verification_status": rslora_cap.verification_status if rslora_cap else "planned",
                            },
                        ]
                    sub_recipes.append(sub_entry)
                entry["task"] = "|".join(task_map.keys())
                entry["sub_recipes"] = sub_recipes
            else:
                tasks = sorted(getattr(recipe, "_tasks", ()))
                if tasks:
                    entry["task"] = "|".join(tasks)
            items.append(entry)
        return {"recipes": items, "count": len(items)}

    def bundles_register_asset(
        self,
        *,
        source_path: str | Path,
        media_type: str,
        metadata: Mapping[str, Any] | None = None,
        rights: Mapping[str, Any] | None = None,
        parent_digest: str | None = None,
        transform_fingerprint: str = "",
    ) -> dict[str, Any]:
        """Register an image or audio asset into workspace MultimodalBundleStore."""
        with MultimodalBundleStore.for_workspace(self.workspace) as store:
            record = store.register_asset(
                source_path,
                media_type=media_type,
                metadata=metadata,
                rights=rights,
                parent_digest=parent_digest,
                transform_fingerprint=transform_fingerprint,
            )
        return {"asset": record.to_dict()}

    def bundles_build(
        self,
        *,
        modality: str,
        samples: Sequence[Mapping[str, Any]],
        shard_size: int | None = None,
    ) -> dict[str, Any]:
        """Build a verified versioned multimodal bundle with strict split-leakage checks."""
        if (
            not isinstance(samples, Sequence)
            or isinstance(samples, (str, bytes, bytearray))
            or not samples
        ):
            raise StudioError("DF618", "samples must be a non-empty list of sample objects")
        parsed_samples = [_parse_multimodal_sample(item) for item in samples]
        max_samples = 10_000 if shard_size is None else int(shard_size)
        with MultimodalBundleStore.for_workspace(self.workspace) as store:
            manifest = store.build_bundle(
                parsed_samples,
                modality=modality,  # type: ignore[arg-type]
                max_samples_per_shard=max_samples,
            )
        return {"bundle": manifest.to_dict()}

    def bundles_list(
        self,
        *,
        modality: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """List workspace multimodal bundle metadata records."""
        with MultimodalBundleStore.for_workspace(self.workspace) as store:
            bundles = store.list_bundles(modality=modality, limit=limit)
        return {"bundles": bundles, "count": len(bundles)}

    def bundles_get(
        self,
        *,
        bundle_id: str,
        verify: bool = False,
        preview_asset_digest: str | None = None,
        preview_max_bytes: int = 262_144,
        include_waveform: bool = False,
        waveform_bins: int = 128,
        include_held_out_samples: bool = False,
    ) -> dict[str, Any]:
        """Load multimodal bundle manifest metadata, optionally verifying integrity and previews."""
        if preview_asset_digest is not None or include_held_out_samples:
            return service_multimodal.bundles_get(
                self,
                bundle_id=bundle_id,
                verify=verify,
                preview_asset_digest=preview_asset_digest,
                preview_max_bytes=preview_max_bytes,
                include_waveform=include_waveform,
                waveform_bins=waveform_bins,
                include_held_out_samples=include_held_out_samples,
            )
        with MultimodalBundleStore.for_workspace(self.workspace) as store:
            manifest = store.load_bundle(bundle_id)
            verification = store.verify_bundle(bundle_id) if verify else None
        payload: dict[str, Any] = {"bundle": manifest.to_dict()}
        if verification is not None:
            payload["verification"] = verification
        return payload

    def vlm_finetune_launch(
        self,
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
        return service_multimodal.vlm_finetune_launch_pro(
            self,
            bundle_id=bundle_id,
            base_model=base_model,
            output_name=output_name,
            epochs=epochs,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            learning_rate=learning_rate,
            batch_size=batch_size,
            max_seq_length=max_seq_length,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            load_in_4bit=load_in_4bit,
            model_revision=model_revision,
            require_pinned_revision=require_pinned_revision,
            execution_mode=execution_mode,
            runtime_spec=runtime_spec,
            allow_unsloth_lgpl=allow_unsloth_lgpl,
            async_mode=async_mode,
            pro_config=pro_config,
        )

    def whisper_finetune_launch(
        self,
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
        return service_multimodal.whisper_finetune_launch(
            self,
            bundle_id=bundle_id,
            base_model=base_model,
            output_name=output_name,
            epochs=epochs,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            learning_rate=learning_rate,
            batch_size=batch_size,
            language=language,
            task=task,
            max_duration_ms=max_duration_ms,
            load_in_4bit=load_in_4bit,
            model_revision=model_revision,
            require_pinned_revision=require_pinned_revision,
            execution_mode=execution_mode,
            runtime_spec=runtime_spec,
            async_mode=async_mode,
            pro_config=pro_config,
        )

    def steering_extract(
        self,
        *,
        base_model: str,
        trait: str,
        layer_fraction: float = 0.6,
        runtime_spec: str | None = None,
        execution_mode: ExecutionMode | None = None,
    ) -> dict[str, Any]:
        cfg = self.get_config()
        clean_trait = require_text(trait, "trait", max_chars=128)
        resolved_mode, token = self._resolve_execution(execution_mode)
        resolved_spec = self._runtime_spec_for_mode(resolved_mode, cfg, runtime_spec)
        pairs = self.pair_store.list_pairs(trait=clean_trait)
        if not pairs:
            raise StudioError(
                "DF618",
                f"No contrastive pairs found for trait '{clean_trait}'. Add or import pairs first.",
            )

        pairs_path = self.pair_store.export_contrastive_jsonl(trait=clean_trait)
        script_text = render_steering_extract_script(
            base_model=base_model,
            pairs_jsonl_path=str(pairs_path),
            trait=clean_trait,
            layer_fraction=layer_fraction,
            execution_mode=resolved_mode,
        )
        now = utc_now_iso()
        vector_id = stable_digest(
            "vec",
            {
                "trait": clean_trait,
                "base_model": base_model,
                "layer_fraction": round(float(layer_fraction), 3),
                "pair_ids": [p.pair_id for p in pairs],
            },
        )
        run_id = f"stx-{uuid4().hex}"
        script_path = self.scripts_dir / f"{run_id}_extract.py"
        atomic_write_text(script_path, script_text)
        nb_path = write_steering_notebook(
            base_model=base_model,
            pairs_jsonl_path=str(pairs_path),
            trait=clean_trait,
            destination=self.notebooks_dir / f"{run_id}_steering.ipynb",
            layer_fraction=layer_fraction,
            sample_prompt=pairs[0].prompt,
        )
        live_execution = (
            (resolved_mode == "colab_api" and bool(token))
            or resolved_mode in LOCAL_EXECUTION_MODES
            or resolved_mode == "ssh_remote"
        )
        raw_vector_path = (
            self.vectors_dir / "weights" / f"{vector_id}.json"
            if live_execution else self.vectors_dir / "pending" / f"{run_id}.json"
        )

        top_neurons: tuple[dict[str, Any], ...] = ()
        target_layers: tuple[int, ...] = ()
        vector_dim = 0
        source = "notebook_fallback_pending_gpu"
        status = "ready_for_colab_notebook"
        events: tuple[dict[str, Any], ...] = ()
        requires_oauth = False
        run_summary: dict[str, Any] = {
            "trait": clean_trait,
            "layer_fraction": float(layer_fraction),
            "pair_count": len(pairs),
            "vector_id": vector_id,
        }
        run_artifacts: dict[str, Any] = {
            "pairs_jsonl_path": str(pairs_path),
            "vector_path": str(raw_vector_path),
            "notebook_path": str(nb_path),
            "script_path": str(script_path),
        }

        if live_execution:
            uploads = [(pairs_path.name, pairs_path)]
            try:
                remote_res = self._launch_compute(
                    mode=resolved_mode,
                    token=token,
                    spec_id=resolved_spec,
                    uploads=uploads,
                    script=script_text,
                    job_tag=run_id,
                    download_dir=self.vectors_dir / "pending" / run_id,
                    allow_gpu_fallback=cfg.allow_gpu_fallback,
                )
            except StudioError as exc:
                self._record_failed_colab_run(
                    run_id=run_id,
                    kind="steering_extract",
                    execution_mode=resolved_mode,
                    base_model=base_model,
                    runtime_spec=resolved_spec,
                    created_at=now,
                    config_summary=dict(run_summary),
                    artifacts=dict(run_artifacts),
                    error=exc.message,
                )
                raise
            events = tuple(remote_res.get("events") or ())
            resolved_spec = self._apply_colab_runtime_metadata(
                run_summary,
                requested_spec=resolved_spec,
                remote_res=remote_res,
            )
            extracted = next(
                (ev for ev in events if ev.get("stage") == "steering_extracted"),
                {},
            )
            dl_vec_path = (remote_res.get("downloaded_artifacts") or {}).get("vector_json_path")
            dl_payload: dict[str, Any] = {}
            if isinstance(dl_vec_path, str) and dl_vec_path:
                dl_file = Path(dl_vec_path)
                if dl_file.is_file():
                    try:
                        loaded = json.loads(dl_file.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            dl_payload = loaded
                    except (OSError, json.JSONDecodeError):
                        dl_payload = {}

            dl_layers = dl_payload.get("target_layers")
            if isinstance(dl_layers, list) and dl_layers:
                target_layers = tuple(int(x) for x in dl_layers)
            else:
                target_layers = (int(extracted.get("layer_index", 16)),)

            vector_vals = dl_payload.get("vector")
            if not isinstance(vector_vals, list) or not vector_vals:
                vector_vals = extracted.get("vector", [])
            if not isinstance(vector_vals, list):
                vector_vals = []

            raw_neurons = dl_payload.get("top_neurons")
            if not isinstance(raw_neurons, list) or not raw_neurons:
                raw_neurons = extracted.get("top_neurons", [])
            top_neurons = tuple(
                dict(item) for item in raw_neurons if isinstance(item, Mapping)
            )
            vector_dim = int(
                dl_payload.get("vector_dim")
                or extracted.get("vector_dim")
                or len(vector_vals)
                or 2048
            )
            if (
                not vector_vals or len(vector_vals) != vector_dim or not target_layers
                or any(layer < 0 for layer in target_layers)
                or any(
                    not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value)
                    for value in vector_vals
                )
            ):
                error = "Extracted steering vector is missing valid dense weights"
                self._record_failed_colab_run(
                    run_id=run_id, kind="steering_extract", execution_mode=resolved_mode,
                    base_model=base_model, runtime_spec=resolved_spec, created_at=now,
                    config_summary=dict(run_summary), artifacts=dict(run_artifacts), error=error,
                )
                raise StudioError("DF618", error)
            vec_payload: dict[str, Any] = {
                "vector_id": vector_id,
                "trait": clean_trait,
                "base_model": base_model,
                "layer_fraction": float(layer_fraction),
                "pair_count": len(pairs),
                "vector_dim": vector_dim,
                "target_layers": list(target_layers),
                "top_neurons": list(top_neurons),
                "vector": vector_vals,
            }
            for diag_key in ("raw_diff_norm", "mean_hidden_norm"):
                diag_val = dl_payload.get(diag_key)
                if diag_val is None:
                    diag_val = extracted.get(diag_key)
                if isinstance(diag_val, (int, float)) and not isinstance(diag_val, bool):
                    rounded = round(float(diag_val), 6)
                    vec_payload[diag_key] = rounded
                    run_summary[diag_key] = rounded
            atomic_write_text(
                raw_vector_path,
                json.dumps(vec_payload, indent=2, ensure_ascii=False) + "\n",
            )
            if isinstance(dl_vec_path, str) and dl_vec_path and Path(dl_vec_path) != raw_vector_path:
                Path(dl_vec_path).unlink(missing_ok=True)
            source = (
                "local_compute_live"
                if resolved_mode in LOCAL_EXECUTION_MODES
                else ("ssh_remote_live" if resolved_mode == "ssh_remote" else "colab_api_live")
            )
            status = "completed"
        else:
            if resolved_mode == "colab_api":
                requires_oauth = True
            atomic_write_text(
                raw_vector_path,
                json.dumps(
                    {
                        "vector_id": vector_id,
                        "trait": clean_trait,
                        "status": "pending_colab_execution",
                        "target_layers": [],
                        "pair_count": len(pairs),
                    },
                    indent=2,
                )
                + "\n",
            )

        vector = SteeringVectorArtifact(
            vector_id=vector_id,
            trait=clean_trait,
            base_model=base_model,
            target_layers=target_layers,
            layer_fraction=float(layer_fraction),
            pair_count=len(pairs),
            vector_dim=vector_dim,
            top_neurons=top_neurons,
            vector_path=str(raw_vector_path),
            notebook_path=str(nb_path),
            source=source,
            created_at=now,
        )
        existing = self.vectors_dir / f"{vector_id}.json"
        if status != "completed" and existing.is_file() and self._load_vector(vector_id).vector_dim > 0:
            atomic_write_text(
                self.vectors_dir / "pending" / f"{run_id}.metadata.json",
                json.dumps(vector.to_dict(), indent=2, ensure_ascii=False) + "\n",
            )
        else:
            self._save_vector(vector)

        run = StudioRunRecord(
            run_id=run_id,
            kind="steering_extract",
            status=status,
            execution_mode=resolved_mode,
            base_model=base_model,
            runtime_spec=resolved_spec,
            created_at=now,
            updated_at=utc_now_iso(),
            config_summary=run_summary,
            artifacts=run_artifacts,
            events=events,
        )
        self._save_run(run)
        return {
            "vector": vector.to_dict(),
            "run": run.to_dict(),
            "requires_oauth_for_live_api": requires_oauth,
        }

    def steering_compare(
        self,
        *,
        vector_id: str,
        prompt: str,
        prompts: Sequence[str] | None = None,
        alpha: float = 1.0,
        bake_mode: BakeMode = "none",
        execution_mode: ExecutionMode | None = None,
    ) -> dict[str, Any]:
        vec = self._load_vector(vector_id)
        eval_prompts = normalize_prompt_batch(prompt, prompts)
        clean_prompt = eval_prompts[0]
        if isinstance(alpha, bool):
            raise StudioError("DF618", "alpha must be finite and between -20.0 and 20.0")
        alpha_val = float(alpha)
        if not math.isfinite(alpha_val) or not -20.0 <= alpha_val <= 20.0:
            raise StudioError("DF618", "alpha must be finite and between -20.0 and 20.0")
        if bake_mode not in {"none", "orthogonalize", "bias_shift"}:
            raise StudioError("DF618", "bake_mode must be none, orthogonalize, or bias_shift")
        resolved_mode, token = self._resolve_execution(execution_mode)
        cfg = self.get_config()
        resolved_spec = self._runtime_spec_for_mode(resolved_mode, cfg)

        script_text = render_steering_compare_script(
            base_model=vec.base_model,
            vector_path=vec.vector_path,
            prompt=clean_prompt,
            prompts=eval_prompts,
            alpha=alpha_val,
            bake_mode=bake_mode,
            execution_mode=resolved_mode,
        )
        now = utc_now_iso()
        run_id = f"cmp-{uuid4().hex}"
        script_path = self.scripts_dir / f"{run_id}_compare.py"
        atomic_write_text(script_path, script_text)

        pairs = self.pair_store.list_pairs(trait=vec.trait)
        pairs_path = (
            self.pair_store.export_contrastive_jsonl(trait=vec.trait)
            if pairs
            else Path(vec.vector_path)
        )
        nb_path = write_steering_notebook(
            base_model=vec.base_model,
            pairs_jsonl_path=str(pairs_path),
            trait=vec.trait,
            destination=self.notebooks_dir / f"{run_id}_compare.ipynb",
            layer_fraction=vec.layer_fraction,
            sample_prompt=clean_prompt,
            prompts=eval_prompts,
            alpha=alpha_val,
            bake_mode=bake_mode,
        )

        if (
            (resolved_mode == "colab_api" and token)
            or resolved_mode in LOCAL_EXECUTION_MODES
            or resolved_mode == "ssh_remote"
        ):
            inspected_vec = inspect_steering_vector(vec.vector_path, meta=vec.to_dict())
            if not inspected_vec.get("has_dense_vector"):
                raise StudioError(
                    "DF618",
                    "Steering vector lacks dense weights; extract on GPU before live compare.",
                )
            compare_kind = "steering_bake" if bake_mode != "none" else "steering_eval"
            compare_summary: dict[str, Any] = {
                "vector_id": vec.vector_id,
                "alpha": alpha_val,
                "bake_mode": bake_mode,
                "prompt_count": len(eval_prompts),
            }
            compare_artifacts: dict[str, Any] = {
                "notebook_path": str(nb_path),
                "script_path": str(script_path),
            }
            uploads = [(Path(vec.vector_path).name, Path(vec.vector_path))]
            try:
                remote_res = self._launch_compute(
                    mode=resolved_mode,
                    token=token,
                    spec_id=resolved_spec,
                    uploads=uploads,
                    script=script_text,
                    job_tag=run_id,
                    allow_gpu_fallback=cfg.allow_gpu_fallback,
                )
            except StudioError as exc:
                self._record_failed_colab_run(
                    run_id=run_id,
                    kind=compare_kind,
                    execution_mode=resolved_mode,
                    base_model=vec.base_model,
                    runtime_spec=resolved_spec,
                    created_at=now,
                    config_summary=dict(compare_summary),
                    artifacts=dict(compare_artifacts),
                    error=exc.message,
                )
                raise
            events = tuple(remote_res.get("events") or ())
            final_spec = self._apply_colab_runtime_metadata(
                compare_summary,
                requested_spec=resolved_spec,
                remote_res=remote_res,
            )
            comp_ev = next(
                (ev for ev in events if ev.get("stage") == "comparison_completed"),
                {},
            )
            bake_warning = _extract_bake_warning(events)
            if bake_warning:
                compare_summary["bake_warning"] = bake_warning
            base_out_0 = str(comp_ev.get("base_output") or "")
            steered_out_0 = str(comp_ev.get("steered_output") or "")
            score_base_0 = float(comp_ev.get("trait_score_base", 0.0))
            score_steered_0 = float(comp_ev.get("trait_score_steered", 0.0))
            fallback_row = {
                "index": 0,
                "prompt": clean_prompt,
                "base_output": base_out_0,
                "steered_output": steered_out_0,
                "trait_score_base": round(score_base_0, 4),
                "trait_score_steered": round(score_steered_0, 4),
                "trait_score_delta": round(score_steered_0 - score_base_0, 4),
                "changed": base_out_0.strip() != steered_out_0.strip(),
            }
            batch_rows, batch_summary = _build_eval_batch(comp_ev, [fallback_row], is_steering=True)
            comparison = SteeringComparisonResult(
                vector_id=vec.vector_id,
                prompt=clean_prompt,
                alpha=alpha_val,
                bake_mode=bake_mode,
                base_output=base_out_0,
                steered_output=steered_out_0,
                finetuned_output=(
                    str(comp_ev["finetuned_output"])
                    if comp_ev.get("finetuned_output") is not None
                    else None
                ),
                trait_score_base=score_base_0,
                trait_score_steered=score_steered_0,
                top_neurons=tuple(vec.top_neurons),
                execution_mode=resolved_mode,
                mode=(
                    "live_local"
                    if resolved_mode in LOCAL_EXECUTION_MODES
                    else ("live_ssh" if resolved_mode == "ssh_remote" else "live_colab")
                ),
                notebook_path=str(nb_path),
                script_path=str(script_path),
                batch_results=batch_rows,
                batch_summary=batch_summary,
            )
            run = StudioRunRecord(
                run_id=run_id,
                kind=compare_kind,
                status="completed",
                execution_mode=resolved_mode,
                base_model=vec.base_model,
                runtime_spec=final_spec,
                created_at=now,
                updated_at=utc_now_iso(),
                config_summary=compare_summary,
                artifacts=compare_artifacts,
                events=events,
            )
            self._save_run(run)
            return {
                "comparison": comparison.to_dict(),
                "run": run.to_dict(),
                "requires_oauth_for_live_api": False,
            }

        # Honest dry-run preview when Colab OAuth is not active (no fabricated model text)
        base_score = 0.0
        steered_score = round(alpha_val * 1.0, 4)
        sample_pos = pairs[0].positive_response if pairs else "(no sample pair)"
        sample_neg = pairs[0].negative_response if pairs else "(no sample pair)"
        dry_base = (
            "[DRY-RUN PREVIEW — Connect Google Colab OAuth or run the generated .ipynb "
            f"to evaluate {vec.base_model} live]\nReference unsteered trait pattern: {sample_neg}"
        )
        dry_steered = (
            "[DRY-RUN PREVIEW — Expected shift for trait "
            f"'{vec.trait}' at alpha={alpha_val:+.2f}, bake={bake_mode}]\n"
            f"Target aligned pattern: {sample_pos}"
        )
        dry_rows = [
            {
                "index": idx,
                "prompt": p_item,
                "base_output": dry_base,
                "steered_output": dry_steered,
                "trait_score_base": base_score,
                "trait_score_steered": steered_score,
                "trait_score_delta": round(steered_score - base_score, 4),
                "changed": True,
            }
            for idx, p_item in enumerate(eval_prompts)
        ]
        batch_rows, batch_summary = _build_eval_batch({}, dry_rows, is_steering=True)
        comparison = SteeringComparisonResult(
            vector_id=vec.vector_id,
            prompt=clean_prompt,
            alpha=alpha_val,
            bake_mode=bake_mode,
            base_output=dry_base,
            steered_output=dry_steered,
            finetuned_output=None,
            trait_score_base=base_score,
            trait_score_steered=steered_score,
            top_neurons=vec.top_neurons,
            execution_mode=resolved_mode,
            mode="dry_run_preview",
            notebook_path=str(nb_path),
            script_path=str(script_path),
            batch_results=batch_rows,
            batch_summary=batch_summary,
        )
        run = StudioRunRecord(
            run_id=run_id,
            kind="steering_bake" if bake_mode != "none" else "steering_eval",
            status="ready_for_colab_notebook",
            execution_mode=resolved_mode,
            base_model=vec.base_model,
            runtime_spec=cfg.default_spec,
            created_at=now,
            updated_at=utc_now_iso(),
            config_summary={
                "vector_id": vec.vector_id,
                "alpha": alpha_val,
                "bake_mode": bake_mode,
                "prompt_count": len(eval_prompts),
            },
            artifacts={"notebook_path": str(nb_path), "script_path": str(script_path)},
        )
        self._save_run(run)
        return {
            "comparison": comparison.to_dict(),
            "run": run.to_dict(),
            "requires_oauth_for_live_api": resolved_mode == "colab_api",
        }

    def adapter_compare(
        self,
        *,
        run_id: str,
        prompt: str,
        prompts: Sequence[str] | None = None,
        runtime_spec: str | None = None,
        execution_mode: ExecutionMode | None = None,
    ) -> dict[str, Any]:
        source_run = self._load_run(run_id)
        if source_run.kind != "finetune":
            raise StudioError("DF618", f"Run {source_run.run_id} is not a finetune run")
        adapter_zip_raw = source_run.artifacts.get("adapter_zip_path")
        if not adapter_zip_raw:
            raise StudioError(
                "DF102",
                f"Fine-tune run {source_run.run_id} does not have a downloaded LoRA adapter .zip",
            )
        adapter_path = Path(adapter_zip_raw)
        try:
            st = adapter_path.lstat()
        except OSError:
            raise StudioError("DF102", f"Adapter archive not found: {adapter_zip_raw}") from None
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or adapter_path.suffix.lower() != ".zip":
            raise StudioError("DF102", f"Adapter archive must be a regular .zip file: {adapter_zip_raw}")

        eval_prompts = normalize_prompt_batch(prompt, prompts)
        clean_prompt = eval_prompts[0]
        resolved_mode, token = self._resolve_execution(execution_mode)
        cfg = self.get_config()
        resolved_spec = self._runtime_spec_for_mode(resolved_mode, cfg, runtime_spec)

        train_loss: float | None = None
        raw_loss = source_run.config_summary.get("train_loss")
        if isinstance(raw_loss, (int, float)):
            train_loss = float(raw_loss)
        else:
            summary_raw = source_run.artifacts.get("training_summary_path")
            if summary_raw and Path(summary_raw).is_file():
                with contextlib.suppress(OSError, json.JSONDecodeError, TypeError, ValueError):
                    summary_data = json.loads(Path(summary_raw).read_text(encoding="utf-8"))
                    if isinstance(summary_data, Mapping) and isinstance(summary_data.get("train_loss"), (int, float)):
                        train_loss = float(summary_data["train_loss"])

        now = utc_now_iso()
        eval_run_id = f"eval-{uuid4().hex}"
        pinned_revision = (
            validate_hf_revision(str(source_run.config_summary.get("model_revision") or ""), required=False)
            or ""
        )
        script_text = render_adapter_compare_script(
            base_model=source_run.base_model,
            adapter_zip_path=str(adapter_path),
            prompt=clean_prompt,
            prompts=eval_prompts,
            execution_mode=resolved_mode,
            model_revision=pinned_revision,
        )
        script_path = self.scripts_dir / f"{eval_run_id}_adapter_compare.py"
        atomic_write_text(script_path, script_text)
        nb_path = write_adapter_compare_notebook(
            base_model=source_run.base_model,
            adapter_zip_path=str(adapter_path),
            prompt=clean_prompt,
            prompts=eval_prompts,
            destination=self.notebooks_dir / f"{eval_run_id}_adapter_compare.ipynb",
            model_revision=pinned_revision,
        )

        if (
            (resolved_mode == "colab_api" and token)
            or resolved_mode in LOCAL_EXECUTION_MODES
            or resolved_mode == "ssh_remote"
        ):
            uploads = [(adapter_path.name, adapter_path)]
            try:
                remote_res = self._launch_compute(
                    mode=resolved_mode,
                    token=token,
                    spec_id=resolved_spec,
                    uploads=uploads,
                    script=script_text,
                    job_tag=eval_run_id,
                    allow_gpu_fallback=cfg.allow_gpu_fallback,
                )
            except StudioError as exc:
                self._record_failed_colab_run(
                    run_id=eval_run_id,
                    kind="adapter_eval",
                    execution_mode=resolved_mode,
                    base_model=source_run.base_model,
                    runtime_spec=resolved_spec,
                    created_at=now,
                    config_summary={
                        "source_run_id": source_run.run_id,
                        "prompt_count": len(eval_prompts),
                    },
                    artifacts={
                        "adapter_zip_path": str(adapter_path),
                        "notebook_path": str(nb_path),
                        "script_path": str(script_path),
                    },
                    error=exc.message,
                )
                raise
            events = tuple(remote_res.get("events") or ())
            comp_ev = next(
                (ev for ev in events if ev.get("stage") == "adapter_comparison_completed"),
                {},
            )
            eval_summary: dict[str, Any] = {
                "source_run_id": source_run.run_id,
                "prompt_count": len(eval_prompts),
            }
            final_spec = self._apply_colab_runtime_metadata(
                eval_summary,
                requested_spec=resolved_spec,
                remote_res=remote_res,
            )
            base_out_0 = str(comp_ev.get("base_output") or "")
            ft_out_0 = str(comp_ev.get("finetuned_output") or "")
            fallback_row = {
                "index": 0,
                "prompt": clean_prompt,
                "base_output": base_out_0,
                "finetuned_output": ft_out_0,
                "changed": base_out_0.strip() != ft_out_0.strip(),
            }
            batch_rows, batch_summary = _build_eval_batch(comp_ev, [fallback_row], is_steering=False)
            comparison = AdapterComparisonResult(
                run_id=source_run.run_id,
                base_model=source_run.base_model,
                adapter_zip_path=str(adapter_path),
                prompt=clean_prompt,
                base_output=base_out_0,
                finetuned_output=ft_out_0,
                execution_mode=resolved_mode,
                mode=(
                    "live_local"
                    if resolved_mode in LOCAL_EXECUTION_MODES
                    else ("live_ssh" if resolved_mode == "ssh_remote" else "live_colab")
                ),
                notebook_path=str(nb_path),
                script_path=str(script_path),
                train_loss=train_loss,
                batch_results=batch_rows,
                batch_summary=batch_summary,
            )
            run = StudioRunRecord(
                run_id=eval_run_id,
                kind="adapter_eval",
                status="completed",
                execution_mode=resolved_mode,
                base_model=source_run.base_model,
                runtime_spec=final_spec,
                created_at=now,
                updated_at=utc_now_iso(),
                config_summary=eval_summary,
                artifacts={
                    "adapter_zip_path": str(adapter_path),
                    "notebook_path": str(nb_path),
                    "script_path": str(script_path),
                },
                events=events,
            )
            self._save_run(run)
            return {
                "comparison": comparison.to_dict(),
                "run": run.to_dict(),
                "requires_oauth_for_live_api": False,
            }

        dry_base = (
            "[DRY-RUN PREVIEW — Connect Google Colab OAuth or run the generated .ipynb "
            f"to generate base output for {source_run.base_model}]"
        )
        dry_ft = (
            "[DRY-RUN PREVIEW — Connect Google Colab OAuth or upload "
            f"{adapter_path.name} into the generated .ipynb to compare the fine-tuned LoRA adapter live]"
        )
        dry_rows = [
            {
                "index": idx,
                "prompt": p_item,
                "base_output": dry_base,
                "finetuned_output": dry_ft,
                "changed": True,
            }
            for idx, p_item in enumerate(eval_prompts)
        ]
        batch_rows, batch_summary = _build_eval_batch({}, dry_rows, is_steering=False)
        comparison = AdapterComparisonResult(
            run_id=source_run.run_id,
            base_model=source_run.base_model,
            adapter_zip_path=str(adapter_path),
            prompt=clean_prompt,
            base_output=dry_base,
            finetuned_output=dry_ft,
            execution_mode=resolved_mode,
            mode="dry_run_preview",
            notebook_path=str(nb_path),
            script_path=str(script_path),
            train_loss=train_loss,
            batch_results=batch_rows,
            batch_summary=batch_summary,
        )
        run = StudioRunRecord(
            run_id=eval_run_id,
            kind="adapter_eval",
            status="ready_for_colab_notebook",
            execution_mode=resolved_mode,
            base_model=source_run.base_model,
            runtime_spec=resolved_spec,
            created_at=now,
            updated_at=utc_now_iso(),
            config_summary={"source_run_id": source_run.run_id, "prompt_count": len(eval_prompts)},
            artifacts={
                "adapter_zip_path": str(adapter_path),
                "notebook_path": str(nb_path),
                "script_path": str(script_path),
            },
        )
        self._save_run(run)
        return {
            "comparison": comparison.to_dict(),
            "run": run.to_dict(),
            "requires_oauth_for_live_api": resolved_mode == "colab_api",
        }

    def _resolve_weights_target(
        self,
        *,
        run_id: str | None = None,
        artifact_path: str | None = None,
    ) -> tuple[Path, StudioRunRecord | None]:
        return service_weights.resolve_weights_target(
            self,
            run_id=run_id,
            artifact_path=artifact_path,
        )

    def weights_inspect(
        self,
        *,
        run_id: str | None = None,
        artifact_path: str | None = None,
    ) -> dict[str, Any]:
        return service_weights.weights_inspect(
            self,
            run_id=run_id,
            artifact_path=artifact_path,
        )

    def weights_edit(
        self,
        *,
        run_id: str | None = None,
        artifact_path: str | None = None,
        output_name: str,
        global_scale: float = 1.0,
        layer_scales: Mapping[str, float] | None = None,
        zero_modules: Sequence[str] = (),
    ) -> dict[str, Any]:
        return service_weights.weights_edit(
            self,
            run_id=run_id,
            artifact_path=artifact_path,
            output_name=output_name,
            global_scale=global_scale,
            layer_scales=layer_scales,
            zero_modules=zero_modules,
        )

    def weights_stream_bake(
        self,
        *,
        source_path: str,
        mode: str = "orthogonalize",
        output_name: str = "",
        vector_id: str | None = None,
        alpha: float = 1.0,
        preserve_norm: bool = False,
        protect_direction: Sequence[float] | None = None,
        head_surgery: Mapping[str, Any] | None = None,
        subspace_directions: Sequence[Sequence[float]] | None = None,
        layer_indices: Sequence[int] | None = None,
        target_submodules: Sequence[str] = ("o_proj", "down_proj"),
        layer_scale: float = 1.0,
    ) -> dict[str, Any]:
        """Run O(1) RAM shard-by-shard multi-layer weight surgery on local HF checkpoints."""
        return service_weights.weights_stream_bake(
            self,
            source_path=source_path,
            mode=mode,
            output_name=output_name,
            vector_id=vector_id,
            alpha=alpha,
            preserve_norm=preserve_norm,
            protect_direction=protect_direction,
            head_surgery=head_surgery,
            subspace_directions=subspace_directions,
            layer_indices=layer_indices,
            target_submodules=target_submodules,
            layer_scale=layer_scale,
        )

    def vector_inspect(self, *, vector_id: str) -> dict[str, Any]:
        return service_weights.vector_inspect(self, vector_id=vector_id)

    def vector_edit(
        self,
        *,
        vector_id: str,
        new_trait_name: str | None = None,
        scale: float = 1.0,
        clamp_abs: float | None = None,
        zero_neuron_indices: Sequence[int] = (),
        keep_top_k: int | None = None,
        normalize: bool = True,
    ) -> dict[str, Any]:
        return service_weights.vector_edit(
            self,
            vector_id=vector_id,
            new_trait_name=new_trait_name,
            scale=scale,
            clamp_abs=clamp_abs,
            zero_neuron_indices=zero_neuron_indices,
            keep_top_k=keep_top_k,
            normalize=normalize,
        )

    def model_export(
        self,
        *,
        run_id: str | None = None,
        vector_id: str | None = None,
        export_format: ExportFormat = "gguf_q4_k_m",
        bake_mode: BakeMode = "none",
        alpha: float = 1.0,
        output_name: str | None = None,
        runtime_spec: str | None = None,
        execution_mode: ExecutionMode | None = None,
    ) -> dict[str, Any]:
        """Merge a LoRA adapter and/or bake a steering vector into a standalone HF or GGUF model."""
        clean_run_id = (run_id or "").strip()
        clean_vec_id = (vector_id or "").strip()
        if not clean_run_id and not clean_vec_id:
            raise StudioError("DF618", "Provide at least a finetune run_id or a steering vector_id to export")

        adapter_path: Path | None = None
        source_run: StudioRunRecord | None = None
        if clean_run_id:
            adapter_path, source_run = self._resolve_weights_target(run_id=clean_run_id)
            if adapter_path.suffix.lower() != ".zip":
                raise StudioError("DF618", "Model export requires a LoRA adapter .zip run artifact")

        vec: SteeringVectorArtifact | None = None
        if clean_vec_id:
            vec = self._load_vector(clean_vec_id)
            inspected_vec = inspect_steering_vector(vec.vector_path, meta=vec.to_dict())
            if not inspected_vec.get("has_dense_vector"):
                raise StudioError(
                    "DF618",
                    "Steering vector lacks dense weights; extract on GPU before exporting baked weights.",
                )
            if bake_mode not in {"orthogonalize", "bias_shift"}:
                raise StudioError(
                    "DF618",
                    "Select bake_mode ('orthogonalize' or 'bias_shift') when exporting with a steering vector",
                )
        elif bake_mode != "none":
            raise StudioError("DF618", "Select a steering vector_id when bake_mode is enabled")

        base_model = source_run.base_model if source_run is not None else vec.base_model  # type: ignore[union-attr]
        raw_slug = (output_name or "").strip() or (
            f"{clean_run_id or 'model'}-{clean_vec_id or export_format}"
        )
        slug = safe_export_slug(raw_slug)
        resolved_mode, token = self._resolve_execution(execution_mode)
        cfg = self.get_config()
        if export_format in {"mlx_4bit", "mlx_8bit"} and resolved_mode in {"colab_api", "ssh_remote"}:
            raise StudioError(
                "DF618",
                "MLX export formats (mlx_4bit, mlx_8bit) require execution_mode='local' or 'local_mlx' on Apple Silicon.",
            )
        if resolved_mode == "local_mlx" and export_format not in {"hf_merged", "mlx_4bit", "mlx_8bit"}:
            raise StudioError(
                "DF618",
                "GGUF conversion requires NVIDIA CUDA + 'unsloth'. Use export_format='mlx_4bit', 'mlx_8bit', or 'hf_merged' with execution_mode='local_mlx', or run with execution_mode='colab_api'.",
            )
        if (
            resolved_mode == "local"
            and export_format not in {"hf_merged", "mlx_4bit", "mlx_8bit"}
            and (sys.platform == "darwin" or cfg.local_device in {"mps", "cpu"})
        ):
            raise StudioError(
                "DF618",
                "GGUF conversion requires NVIDIA CUDA + 'unsloth'. Use export_format='mlx_4bit', 'mlx_8bit', or 'hf_merged' on Apple MPS/CPU, or run with execution_mode='colab_api'.",
            )
        resolved_spec = self._runtime_spec_for_mode(resolved_mode, cfg, runtime_spec)
        alpha_val = float(alpha) if not isinstance(alpha, bool) else float("nan")
        pinned_revision = ""
        if source_run is not None:
            pinned_revision = (
                validate_hf_revision(str(source_run.config_summary.get("model_revision") or ""), required=False)
                or ""
            )

        script_text = render_model_export_script(
            base_model=base_model,
            export_format=export_format,
            adapter_zip_name=adapter_path.name if adapter_path is not None else None,
            vector_json_name=Path(vec.vector_path).name if vec is not None else None,
            bake_mode=bake_mode,
            alpha=alpha_val,
            output_name=slug,
            execution_mode=resolved_mode,
            model_revision=pinned_revision,
        )
        hint = default_local_run_hint(
            base_model=base_model,
            export_format=export_format,
            output_name=slug,
        )
        now = utc_now_iso()
        export_run_id = f"exp-{uuid4().hex}"
        script_path = self.scripts_dir / f"{export_run_id}_export.py"
        atomic_write_text(script_path, script_text)
        nb_path = write_model_export_notebook(
            base_model=base_model,
            destination=self.notebooks_dir / f"{export_run_id}_export.ipynb",
            export_format=export_format,
            adapter_zip_name=adapter_path.name if adapter_path is not None else None,
            vector_json_name=Path(vec.vector_path).name if vec is not None else None,
            bake_mode=bake_mode,
            alpha=alpha_val,
            output_name=slug,
            model_revision=pinned_revision,
        )

        export_summary: dict[str, Any] = {
            "source_run_id": clean_run_id or None,
            "vector_id": clean_vec_id or None,
            "export_format": export_format,
            "bake_mode": bake_mode,
            "alpha": alpha_val,
            "output_name": slug,
            "local_run_hint": hint,
        }
        if pinned_revision:
            export_summary["model_revision"] = pinned_revision
        export_artifacts: dict[str, Any] = {
            "notebook_path": str(nb_path),
            "script_path": str(script_path),
        }
        if adapter_path is not None:
            export_artifacts["adapter_zip_path"] = str(adapter_path)
        if vec is not None:
            export_artifacts["vector_path"] = vec.vector_path

        if (
            (resolved_mode == "colab_api" and token)
            or resolved_mode in LOCAL_EXECUTION_MODES
            or resolved_mode == "ssh_remote"
        ):
            uploads: list[tuple[str, bytes | Path]] = []
            if adapter_path is not None:
                uploads.append((adapter_path.name, adapter_path))
            if vec is not None:
                vec_path = Path(vec.vector_path)
                uploads.append((vec_path.name, vec_path))
            export_dir = self.exports_dir / export_run_id
            try:
                remote_res = self._launch_compute(
                    mode=resolved_mode,
                    token=token,
                    spec_id=resolved_spec,
                    uploads=uploads,
                    script=script_text,
                    job_tag=export_run_id,
                    download_dir=export_dir,
                    allow_gpu_fallback=cfg.allow_gpu_fallback,
                )
                ready = _model_export_ready(
                    remote_res, directory=export_dir, export_format=export_format, mode=resolved_mode,
                )
            except StudioError as exc:
                self._record_failed_colab_run(
                    run_id=export_run_id,
                    kind="model_export",
                    execution_mode=resolved_mode,
                    base_model=base_model,
                    runtime_spec=resolved_spec,
                    created_at=now,
                    config_summary=dict(export_summary),
                    artifacts=dict(export_artifacts),
                    error=exc.message,
                )
                raise

            events = tuple(remote_res.get("events") or ())
            final_spec = self._apply_colab_runtime_metadata(
                export_summary,
                requested_spec=resolved_spec,
                remote_res=remote_res,
            )
            exported_ev = next(
                (ev for ev in reversed(events) if ev.get("stage") == "model_exported"),
                {},
            )
            bake_warning = _extract_bake_warning(events)
            if bake_warning:
                export_summary["bake_warning"] = bake_warning
            if isinstance(exported_ev.get("size_bytes"), int):
                export_summary["size_bytes"] = exported_ev["size_bytes"]
            if exported_ev.get("local_run_hint"):
                hint = str(exported_ev["local_run_hint"])
                export_summary["local_run_hint"] = hint
            if remote_res.get("runtime_preserved"):
                export_summary["runtime_preserved"] = True
                export_summary["runtime_name"] = str(remote_res.get("runtime_name") or "")
            if remote_res.get("download_skipped_reason"):
                export_summary["download_skipped_reason"] = str(remote_res["download_skipped_reason"])
            if remote_res.get("remote_artifact_path"):
                export_summary["remote_artifact_path"] = str(remote_res["remote_artifact_path"])
            if isinstance(remote_res.get("large_artifact_guidance"), Mapping):
                export_summary["large_artifact_guidance"] = dict(remote_res["large_artifact_guidance"])

            download_metadata = remote_res.get("download_metadata")
            exported_dl_meta = (
                download_metadata.get("exported_model_path")
                if isinstance(download_metadata, Mapping)
                else None
            )
            if isinstance(exported_dl_meta, Mapping):
                if exported_dl_meta.get("sha256"):
                    export_summary["artifact_sha256"] = str(exported_dl_meta["sha256"])
                export_summary["sha256_verified"] = bool(exported_dl_meta.get("sha256_verified"))
                if exported_dl_meta.get("transfer_mode"):
                    export_summary["download_transfer_mode"] = str(exported_dl_meta["transfer_mode"])
            elif isinstance(exported_ev.get("sha256"), str) and exported_ev.get("sha256"):
                export_summary["artifact_sha256"] = str(exported_ev["sha256"])

            downloaded = remote_res.get("downloaded_artifacts")
            if isinstance(downloaded, Mapping):
                for key, val in downloaded.items():
                    if isinstance(val, str) and val:
                        export_artifacts[key] = val

            if export_format in {"hf_merged", "mlx_4bit", "mlx_8bit"} and (
                resolved_mode in LOCAL_EXECUTION_MODES or resolved_mode == "ssh_remote"
            ):
                exported_raw = export_artifacts.get("exported_model_path")
                if exported_raw:
                    exported_p = Path(exported_raw)
                    if exported_p.is_dir():
                        hint = re.sub(
                            rf"(?<!\S)\./{re.escape(slug)}(?!\S)",
                            lambda _m: shlex.quote(str(exported_p)),
                            hint,
                        )
                        export_summary["local_run_hint"] = hint

            run = StudioRunRecord(
                run_id=export_run_id,
                kind="model_export",
                status="completed" if ready else "failed",
                error=None if ready else (
                    "Automatic download did not finish. Retrieve the model from the preserved Colab runtime."
                ),
                execution_mode=resolved_mode,
                base_model=base_model,
                runtime_spec=final_spec,
                created_at=now,
                updated_at=utc_now_iso(),
                config_summary=export_summary,
                artifacts=export_artifacts,
                events=events,
            )
            self._save_run(run)
            return {
                "run": run.to_dict(),
                "export_format": export_format,
                "output_name": slug,
                "exported_model_path": export_artifacts.get("exported_model_path"),
                "modelfile_path": export_artifacts.get("modelfile_path"),
                "notebook_path": str(nb_path),
                "script_path": str(script_path),
                "local_run_hint": hint,
                "size_bytes": export_summary.get("size_bytes"),
                "runtime_preserved": bool(export_summary.get("runtime_preserved")),
                "runtime_name": export_summary.get("runtime_name"),
                "download_skipped_reason": export_summary.get("download_skipped_reason"),
                "remote_artifact_path": export_summary.get("remote_artifact_path"),
                "artifact_sha256": export_summary.get("artifact_sha256"),
                "sha256_verified": bool(export_summary.get("sha256_verified", False)),
                "download_transfer_mode": export_summary.get("download_transfer_mode"),
                "large_artifact_guidance": export_summary.get("large_artifact_guidance"),
                "requires_oauth_for_live_api": False,
            }

        run = StudioRunRecord(
            run_id=export_run_id,
            kind="model_export",
            status="ready_for_colab_notebook",
            execution_mode=resolved_mode,
            base_model=base_model,
            runtime_spec=resolved_spec,
            created_at=now,
            updated_at=utc_now_iso(),
            config_summary=export_summary,
            artifacts=export_artifacts,
        )
        self._save_run(run)
        return {
            "run": run.to_dict(),
            "export_format": export_format,
            "output_name": slug,
            "exported_model_path": None,
            "modelfile_path": None,
            "notebook_path": str(nb_path),
            "script_path": str(script_path),
            "local_run_hint": hint,
            "size_bytes": None,
            "download_skipped_reason": None,
            "remote_artifact_path": None,
            "artifact_sha256": None,
            "sha256_verified": False,
            "download_transfer_mode": None,
            "large_artifact_guidance": None,
            "requires_oauth_for_live_api": resolved_mode == "colab_api",
        }

    # ------------------------------------------------------------------
    # Hugging Face Hub (Track 3.5: Search, Pinned-SHA Pull, Push & Card)
    # ------------------------------------------------------------------

    def _read_hf_token(self) -> str | None:
        sec = self.secret_vault.get_secret(SECRET_HF_TOKEN)
        if sec is None:
            return None
        with sec:
            token = sec.reveal_str().strip()
        return token or None

    def _hf_history_path(self) -> Path:
        return self.hf_dir / "history.json"

    def _load_hf_history(self) -> list[dict[str, Any]]:
        path = self._hf_history_path()
        if not path.is_file():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(raw, list):
            return []
        return [dict(item) for item in raw if isinstance(item, Mapping)]

    def _append_hf_history(self, entry: Mapping[str, Any]) -> None:
        items = self._load_hf_history()
        sanitized: dict[str, Any] = {}
        for k, v in entry.items():
            if isinstance(v, str):
                sanitized[str(k)] = redact_secret_text(v)
            else:
                sanitized[str(k)] = v
        items.insert(0, sanitized)
        atomic_write_text(
            self._hf_history_path(),
            json.dumps(items[:100], indent=2, ensure_ascii=False) + "\n",
        )

    def _list_pulled_hf_entries(self, kind: str) -> list[dict[str, Any]]:
        sub = "models" if kind == "model" else "datasets"
        base = self.hf_dir / sub
        bases = {base}
        if kind == "model":
            bases.add(Path(model_store.model_store_get_config()["directory"]))
        items: list[dict[str, Any]] = []
        for manifest_path in sorted(p for root in bases for p in root.glob("*/manifest.json")):
            try:
                with open_artifact_file(manifest_path) as stream:
                    body = stream.read(model_store.MAX_JSON + 1)
                if len(body) > model_store.MAX_JSON:
                    continue
                raw = json.loads(body)
                if not isinstance(raw, Mapping) or not isinstance(raw.get("files", []), list):
                    continue
                total_bytes = int(raw.get("total_bytes") or 0)
            except (OSError, ValueError, TypeError, OverflowError, RecursionError):
                continue
            items.append(
                {
                    "repo_id": str(raw.get("repo_id") or ""),
                    "kind": str(raw.get("kind") or kind),
                    "revision": str(raw.get("revision") or ""),
                    "local_dir": str(manifest_path.parent),
                    "total_bytes": total_bytes,
                    "file_count": len(raw.get("files") or []),
                    "pulled_at": str(raw.get("pulled_at") or ""),
                }
            )
        items.sort(key=lambda item: item.get("pulled_at", ""), reverse=True)
        return items

    def _collect_safe_dir_uploads(self, root_dir: Path) -> list[tuple[str, Path]]:
        files: list[tuple[str, Path]] = []
        try:
            reject_link_ancestors(root_dir)
        except ValueError as exc:
            raise StudioError("DF618", str(exc)) from exc
        for item in artifact_tree_entries(root_dir):
            if is_link_metadata(item.lstat()):
                raise StudioError("DF618", "Reparse points and symlinks are forbidden in upload artifacts")
            if item.is_symlink() or not item.is_file():
                continue
            rel = item.relative_to(root_dir).as_posix()
            name = item.name
            lower = name.lower()
            if name == ".DS_Store" or lower == "manifest.json":
                continue
            if (
                lower.startswith((".env", ".secret"))
                or "/.secrets/" in f"/{rel}"
                or lower.endswith((".key", ".pem", ".p12", ".pfx"))
            ):
                continue
            suffix = item.suffix.lower()
            if suffix in UNSAFE_WEIGHT_EXTENSIONS or suffix in HF_BLOCKED_CODE_EXTENSIONS:
                raise StudioError(
                    "DF618",
                    f"Refusing to push unsafe artifact file '{rel}' to Hugging Face Hub",
                )
            files.append((rel, item))
        return files

    def _resolve_hf_push_artifact(
        self,
        *,
        artifact_kind: str,
        run_id: str = "",
        vector_id: str = "",
        source_path: str = "",
        scratch_dir: Path,
    ) -> tuple[list[tuple[str, Path | bytes]], dict[str, Any] | None, dict[str, Any] | None, str]:
        if artifact_kind not in HF_ARTIFACT_KINDS:
            raise StudioError("DF618", f"Unsupported artifact_kind: {artifact_kind}")

        clean_run_id = run_id.strip()
        clean_vector_id = vector_id.strip()
        clean_source = source_path.strip()

        run_record: StudioRunRecord | None = None
        vec_record: SteeringVectorArtifact | None = None
        target: Path | None = None

        if clean_run_id:
            run_record = self._load_run(clean_run_id)
        if clean_vector_id:
            vec_record = self._load_vector(clean_vector_id)

        if clean_source:
            candidate = Path(clean_source)
            if not candidate.is_absolute() or candidate.is_symlink() or not candidate.exists():
                raise StudioError("DF618", "source_path must be an existing absolute non-symlink path")
            target = candidate
        elif artifact_kind == "lora_adapter":
            if run_record is None:
                raise StudioError("DF618", "run_id or source_path is required for lora_adapter push")
            for key in ("adapter_dir", "local_adapter_dir", "adapter_zip_path", "exported_model_path"):
                raw_val = run_record.artifacts.get(key)
                if isinstance(raw_val, str) and raw_val.strip():
                    p = Path(raw_val.strip())
                    if p.exists():
                        target = p
                        break
            if target is None:
                fallback_dir = self.runs_dir / clean_run_id / "adapter"
                if fallback_dir.exists():
                    target = fallback_dir
        elif artifact_kind == "steering_vector":
            if vec_record is None:
                raise StudioError("DF618", "vector_id or source_path is required for steering_vector push")
            vec_path = Path(vec_record.vector_path)
            if vec_path.exists():
                target = vec_path
        else:
            if run_record is None:
                raise StudioError("DF618", f"run_id or source_path is required for {artifact_kind} push")
            for key in ("exported_model_path", "local_export_path", "exported_path"):
                raw_val = run_record.artifacts.get(key)
                if isinstance(raw_val, str) and raw_val.strip():
                    p = Path(raw_val.strip())
                    if p.exists():
                        target = p
                        break

        if target is None or target.is_symlink() or not target.exists():
            raise StudioError("DF618", f"Could not locate local {artifact_kind} artifact to push")

        snapshot_dir = scratch_dir.resolve() / "source_snapshot"
        snapshot_dir.mkdir()
        snapshot = snapshot_dir / target.name
        try:
            reject_link_ancestors(target)
            snapshot_artifact(target, snapshot)
        except (OSError, ValueError) as exc:
            raise StudioError("DF618", f"Cannot safely snapshot upload artifact: {exc}") from exc
        target = snapshot

        base_model = ""
        if run_record is not None and run_record.base_model:
            base_model = run_record.base_model
        elif vec_record is not None and vec_record.base_model:
            base_model = vec_record.base_model

        files: list[tuple[str, Path | bytes]] = []
        if artifact_kind == "steering_vector" and target.is_file() and target.suffix.lower() == ".json":
            raw_text = target.read_text(encoding="utf-8")
            try:
                json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise StudioError("DF618", f"Invalid steering vector JSON: {exc}") from exc
            findings = scan_chat_template_ssti(raw_text, source=target.name)
            if any(f.severity == "CRITICAL" for f in findings):
                raise StudioError("DF618", "Blocked unsafe steering vector content")
            files.append((target.name, target))
        elif target.is_file() and target.suffix.lower() == ".zip":
            assert_model_artifact_safe(target)
            extract_dir = scratch_dir / "extracted_adapter"
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(target, "r") as zf:
                expanded_bytes = 0
                for member in safe_zip_members(zf):
                    if member.is_dir():
                        continue
                    try:
                        dest = contained_destination(extract_dir, member.filename)
                    except ValueError:
                        raise StudioError("DF618", f"Unsafe path in adapter archive: {member.filename}") from None
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member, "r") as src_fh, dest.open("wb") as out_fh:
                        member_bytes = 0
                        while chunk := src_fh.read(1024 * 1024):
                            member_bytes += len(chunk)
                            expanded_bytes += len(chunk)
                            if member_bytes > member.file_size or expanded_bytes > MAX_ARCHIVE_EXPANDED_BYTES:
                                raise StudioError("DF618", "Archive actual expanded size exceeds limit")
                            out_fh.write(chunk)
                        if member_bytes != member.file_size:
                            raise StudioError("DF618", "Archive actual size does not match declared size")
            assert_model_artifact_safe(extract_dir)
            files.extend(self._collect_safe_dir_uploads(extract_dir))
        elif target.is_file():
            assert_model_artifact_safe(target)
            if artifact_kind == "gguf" and target.suffix.lower() != ".gguf":
                raise StudioError("DF618", "GGUF push requires a .gguf artifact file")
            files.append((target.name, target))
        elif target.is_dir():
            assert_model_artifact_safe(target)
            files.extend(self._collect_safe_dir_uploads(target))
        else:
            raise StudioError("DF618", "Unsupported artifact path type")

        if not files:
            raise StudioError("DF618", "No safe files found inside artifact to push")

        return (
            files,
            run_record.to_dict() if run_record is not None else None,
            vec_record.to_dict() if vec_record is not None else None,
            base_model,
        )

    def hf_status(self, *, verify: bool = False) -> dict[str, Any]:
        """Return Hugging Face Hub authentication status, pulled items, and push history."""
        token = self._read_hf_token()
        username = ""
        fullname = ""
        auth_type = ""
        auth_error = ""
        verified = False
        if token and verify:
            try:
                info = self._hf_client_factory(token).whoami()
                username = str(info.get("username") or "")
                fullname = str(info.get("fullname") or "")
                auth_type = str(info.get("auth_type") or "")
                verified = True
            except StudioError as exc:
                auth_error = redact_secret_text(exc.message)

        return {
            "authenticated": bool(token),
            "verified": verified,
            "username": username,
            "fullname": fullname,
            "auth_type": auth_type,
            "auth_error": auth_error,
            "token_backend": self.secret_vault.backend_name,
            "token_masked": mask_hf_token(token),
            "pulled_models": self._list_pulled_hf_entries("model"),
            "pulled_datasets": self._list_pulled_hf_entries("dataset"),
            "push_history": self._load_hf_history()[:25],
        }

    def hf_auth(self, *, action: str, token: str = "") -> dict[str, Any]:
        """Store, verify, or clear the Hugging Face access token in WorkspaceSecretVault."""
        clean_action = str(action or "").strip().lower()
        if clean_action not in {"set", "clear", "verify"}:
            raise StudioError("DF618", "action must be 'set', 'clear', or 'verify'")

        if clean_action == "set":
            cleaned = str(token or "").strip()
            if not cleaned or any(ch in cleaned for ch in ("\r", "\n", "\x00")):
                raise StudioError("DF618", "Hugging Face token cannot be empty or contain control characters")
            self.secret_vault.set_text(SECRET_HF_TOKEN, cleaned)
            status = self.hf_status(verify=False)
            status["action"] = "set"
            return status

        if clean_action == "clear":
            self.secret_vault.delete(SECRET_HF_TOKEN)
            status = self.hf_status(verify=False)
            status["action"] = "clear"
            return status

        stored = self._read_hf_token()
        if not stored:
            raise StudioError("DF618", "Hugging Face token is not set in Keychain")
        info = self._hf_client_factory(stored).whoami()
        status = self.hf_status(verify=False)
        status.update(
            {
                "action": "verify",
                "verified": True,
                "username": str(info.get("username") or ""),
                "fullname": str(info.get("fullname") or ""),
                "auth_type": str(info.get("auth_type") or ""),
            }
        )
        return status

    def hf_search(
        self,
        *,
        query: str,
        kind: str = "model",
        limit: int = 10,
        safetensors_only: bool = True,
    ) -> dict[str, Any]:
        """Search Hugging Face Hub models or datasets with safetensors & Commit-SHA metadata."""
        token = self._read_hf_token()
        client = self._hf_client_factory(token)
        return client.search(
            query=query,
            kind=kind,
            limit=limit,
            safetensors_only=safetensors_only,
        )

    model_store_get_config = staticmethod(model_store.model_store_get_config)
    model_store_set_dir = staticmethod(model_store.model_store_set_dir)
    scan_external_models = staticmethod(model_store.scan_external_models)
    register_external_model_path = staticmethod(model_store.register_external_model_path)
    unregister_external_model_path = staticmethod(model_store.unregister_external_model_path)

    def list_local_models(self) -> dict[str, Any]:
        return model_store.list_local_models(self.hf_dir)

    def hf_pull(
        self,
        *,
        repo_id: str,
        revision: str,
        kind: str = "model",
        files: Sequence[str] | None = None,
        model_store_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Keep transfer state local to this workspace, even for shared models."""
        clean_repo = validate_hf_repo_id(repo_id)
        pinned = validate_hf_revision(revision, required=True)
        assert pinned is not None
        token = self._read_hf_token()
        client = self._hf_client_factory(token)
        return client.pull(
            clean_repo,
            pinned,
            self.hf_dir,
            kind=kind,
            selected_files=files,
            model_store_dir=model_store.model_root(model_store_dir) if kind == "model" else None,
        )

    def hf_push(
        self,
        *,
        repo_id: str,
        artifact_kind: str,
        run_id: str = "",
        vector_id: str = "",
        source_path: str = "",
        private: bool = True,
        license_id: str = "apache-2.0",
        commit_message: str = "",
        branch: str = "main",
    ) -> dict[str, Any]:
        """Verify local artifact, auto-generate Model Card README.md, and push to Hugging Face Hub."""
        token = self._read_hf_token()
        if not token:
            raise StudioError("DF618", "Hugging Face access token is not configured in Keychain")
        clean_repo = validate_hf_repo_id(repo_id)

        with tempfile.TemporaryDirectory(prefix="df_hf_push_") as tmp_str:
            scratch = Path(tmp_str).resolve()
            files, run_dict, vec_dict, base_model = self._resolve_hf_push_artifact(
                artifact_kind=artifact_kind,
                run_id=run_id,
                vector_id=vector_id,
                source_path=source_path,
                scratch_dir=scratch,
            )

            non_readme = [(name, src) for name, src in files if name != "README.md"]
            size_rows: list[tuple[str, int]] = []
            for name, src in non_readme:
                size = len(src) if isinstance(src, (bytes, bytearray)) else Path(src).stat().st_size
                size_rows.append((name, int(size)))

            model_card = generate_hf_model_card(
                repo_id=clean_repo,
                artifact_kind=artifact_kind,
                base_model=base_model,
                license_id=license_id,
                run_record=run_dict,
                vector_record=vec_dict,
                files=size_rows,
            )
            upload_bundle: list[tuple[str, Path | bytes]] = list(non_readme)
            upload_bundle.append(("README.md", model_card.encode("utf-8")))

            msg = commit_message.strip() or f"Upload {artifact_kind} from DataForge Studio"
            result = self._hf_client_factory(token).push(
                clean_repo,
                upload_bundle,
                private=private,
                branch=branch,
                commit_message=msg,
            )

        record = {
            "repo_id": result["repo_id"],
            "repo_url": result["repo_url"],
            "commit_url": result["commit_url"],
            "commit_oid": result.get("commit_oid", ""),
            "artifact_kind": artifact_kind,
            "run_id": run_id.strip(),
            "vector_id": vector_id.strip(),
            "private": bool(private),
            "pushed_at": utc_now_iso(),
        }
        self._append_hf_history(record)
        result["artifact_kind"] = artifact_kind
        result["model_card_preview"] = redact_secret_text(model_card[:2000])
        return result
