"""AutoForge: fail-closed, stdlib-only end-to-end fine-tune orchestrator scaffold (DF-111).

Reuses existing DataForge Studio and Forge Impact modules without duplicating their logic:
- ``bundle_dedup``: bounded text shingle/SimHash/Jaccard duplicate auditing
- ``split_guard``: strict disjoint train/validation split enforcement
- ``preflight``: read-only VRAM and Kaggle working-disk estimation
- ``hardware_gate``: loopback chat probe and process memory verification
- ``finetune_export``: safe export slug and local run hint generation
- ``resume_contract``: fail-closed checkpoint resume verification
- ``training_handoff``: streaming SHA-256 artifact integrity checks
- ``impact.gate``: Forge Impact policy evaluation gate
- ``model_swap``: evidence-gated serving alias transition controller
- ``runner_protocol``: atomic temp-file + fsync + os.replace JSON persistence
- ``security.paths``: symlink/reparse ancestor rejection

No GPU training or serving results are fabricated. Real execution happens only through
explicitly injected adapter callbacks (``AutoForgeExecutors``).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dataforge_workbench.impact.gate import (
    IMPACT_GATE_SCHEMA,
    ImpactGatePolicy,
    evaluate_impact_gate,
)
from dataforge_workbench.security.paths import reject_link_ancestors

from .bundle_dedup import (
    TEXT_JACCARD_THRESHOLD,
    fingerprints_match,
    jaccard_similarity,
    text_shingles,
    text_simhash,
)
from .finetune_export import default_local_run_hint, safe_export_slug
from .hardware_gate import run_hardware_gate
from .model_swap import ModelSwapController
from .models import StudioError, require_text, stable_digest, utc_now_iso
from .preflight import estimate_kaggle_working_gb, estimate_training_vram
from .resume_contract import (
    CHECKPOINT_MANIFEST_FILENAME,
    ResumeExpectation,
    resolve_resume_decision,
)
from .runner_protocol import atomic_write_json
from .split_guard import assert_disjoint_splits, guard_mlx_train_val_split
from .swap_evidence import SwapAuthorization, SwapMode, SwapPolicy
from .training_handoff import verify_artifact

AUTOFORGE_SCHEMA_VERSION = "dataforge.studio.autoforge.v1"
AUTOFORGE_PLAN_SCHEMA = "dataforge.studio.autoforge.plan.v1"
AUTOFORGE_INTENT_SCHEMA = "dataforge.studio.autoforge.intent.v1"
AUTOFORGE_RUN_SCHEMA = "dataforge.studio.autoforge.run.v1"

AUTOFORGE_STAGES: tuple[str, ...] = (
    "dataset_audit",
    "hardware_preflight",
    "gpu_release",
    "train",
    "export_gguf",
    "forge_impact_eval",
    "gated_swap",
)

AUTOFORGE_OUTCOMES: frozenset[str] = frozenset({
    "dry_run",
    "plan_only",
    "candidate_only",
    "promoted",
    "blocked",
})

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_MAX_NEAR_DUP_PAIRWISE = 256
_INTENTS_FILENAME = "intents.json"
_RUNS_DIRNAME = "runs"

_STAGE_SPECS: tuple[tuple[str, str, str, bool, bool], ...] = (
    (
        "dataset_audit",
        "Audit exact/near duplicates and enforce disjoint train/validation splits.",
        "bundle_dedup + split_guard",
        False,
        False,
    ),
    (
        "hardware_preflight",
        "Estimate LoRA VRAM (and Kaggle disk if applicable) and optionally probe serving health.",
        "preflight + hardware_gate",
        False,
        False,
    ),
    (
        "gpu_release",
        "Explicitly release serving runtime (e.g. llama-server) VRAM before training on the same GPU.",
        "training_handoff / injected release_gpu_fn",
        True,
        True,
    ),
    (
        "train",
        "Verify checkpoint resume contract and run fine-tuning via injected backend executor.",
        "resume_contract + service_training / injected train_fn",
        True,
        True,
    ),
    (
        "export_gguf",
        "Export candidate model artifact (e.g. GGUF) and verify SHA-256 digest.",
        "finetune_export + training_handoff",
        True,
        True,
    ),
    (
        "forge_impact_eval",
        "Evaluate candidate against baseline using Forge Impact gate policy and exact SHA binding.",
        "impact.gate.evaluate_impact_gate",
        False,
        False,
    ),
    (
        "gated_swap",
        "Promote candidate alias only on PASS verdict with exact SHA/policy match and confirmation.",
        "model_swap.ModelSwapController",
        True,
        False,
    ),
)


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _sha256_hex(payload: Any) -> str:
    encoded = _canonical_json(payload).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_sha256(value: str | None, *, label: str, allow_none: bool = False) -> str | None:
    if value is None:
        if allow_none:
            return None
        raise StudioError("DF618", f"{label} must be a SHA-256 digest")
    if not isinstance(value, str):
        raise StudioError("DF618", f"{label} must be a string SHA-256 digest")
    cleaned = value.strip().lower().removeprefix("sha256:")
    if not _SHA256_HEX_RE.fullmatch(cleaned):
        raise StudioError("DF618", f"{label} must be a lowercase 64-character SHA-256 hex digest")
    return cleaned


def _validate_identifier(value: str, label: str) -> str:
    cleaned = require_text(value, label, max_chars=128)
    if not _SAFE_ID_RE.fullmatch(cleaned) or ".." in cleaned:
        raise StudioError("DF618", f"{label} contains unsupported characters")
    return cleaned


def _extract_artifact_digest(artifact: Any) -> str | None:
    if isinstance(artifact, str):
        raw = artifact.strip().lower().removeprefix("sha256:")
        return raw if _SHA256_HEX_RE.fullmatch(raw) else None
    if isinstance(artifact, Mapping):
        for key in ("content_digest", "artifact_digest", "sha256", "digest"):
            value = artifact.get(key)
            if isinstance(value, str):
                parsed = _extract_artifact_digest(value)
                if parsed is not None:
                    return parsed
        metadata = artifact.get("metadata")
        if isinstance(metadata, Mapping):
            return _extract_artifact_digest(metadata)
    return None


def _is_finite_non_negative(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


@dataclass(frozen=True)
class AutoForgeBudget:
    """Hard execution limits enforced before and between AutoForge stages."""

    max_runs: int = 3
    max_wall_time_s: float = 7200.0
    max_cost_usd: float | None = None

    def __post_init__(self) -> None:
        if type(self.max_runs) is not int or self.max_runs < 1:
            raise StudioError("DF618", "max_runs must be a positive integer")
        if (
            type(self.max_wall_time_s) not in (int, float)
            or not math.isfinite(self.max_wall_time_s)
            or self.max_wall_time_s <= 0
        ):
            raise StudioError("DF618", "max_wall_time_s must be a finite positive number")
        if self.max_cost_usd is not None and not _is_finite_non_negative(self.max_cost_usd):
            raise StudioError("DF618", "max_cost_usd must be finite and non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_runs": self.max_runs,
            "max_wall_time_s": float(self.max_wall_time_s),
            "max_cost_usd": float(self.max_cost_usd) if self.max_cost_usd is not None else None,
        }


@dataclass(frozen=True)
class AutoForgeRequest:
    """Declarative input specification for an AutoForge pipeline plan or run."""

    project_id: str
    base_model: str
    dataset_rows: tuple[str, ...] = ()
    train_rows: tuple[str, ...] = ()
    valid_rows: tuple[str, ...] = ()
    eval_split_ratio: float | None = None
    seed: int = 0
    output_name: str | None = None
    target_family: str = "text_causal"
    objective: str = "sft"
    execution_mode: str = "local"
    batch_size: int = 2
    max_seq_length: int = 2048
    lora_r: int = 16
    epochs: int = 1
    learning_rate: float = 2e-4
    quantization_mode: str = "4bit"
    gradient_checkpointing: str = "standard"
    available_vram_gb: float | None = None
    known_model_params_b: float | None = None
    export_format: str = "gguf_q4_k_m"
    api_model_id: str = "local-serving"
    active_sha256: str | None = None
    active_artifact_ref: str | None = None
    serving_active: bool = False
    same_gpu: bool = True
    serving_pid: int | None = None
    serving_endpoint: str | None = None
    serving_port: int = 8080
    serving_device: str = "gpu:0"
    resume_checkpoint_path: str | None = None
    expected_dataset_digest: str | None = None
    impact_policy: ImpactGatePolicy | None = None
    policy_id: str = "default"
    budget: AutoForgeBudget = field(default_factory=AutoForgeBudget)
    config_overrides: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "project_id", _validate_identifier(self.project_id, "project_id"))
        object.__setattr__(self, "base_model", require_text(self.base_model, "base_model", max_chars=256))
        object.__setattr__(self, "policy_id", _validate_identifier(self.policy_id, "policy_id"))
        object.__setattr__(self, "api_model_id", require_text(self.api_model_id, "api_model_id", max_chars=128))
        object.__setattr__(self, "dataset_rows", tuple(self.dataset_rows))
        object.__setattr__(self, "train_rows", tuple(self.train_rows))
        object.__setattr__(self, "valid_rows", tuple(self.valid_rows))
        if self.active_sha256 is not None:
            object.__setattr__(
                self,
                "active_sha256",
                _normalize_sha256(self.active_sha256, label="active_sha256"),
            )
        if self.expected_dataset_digest is not None:
            object.__setattr__(
                self,
                "expected_dataset_digest",
                _normalize_sha256(self.expected_dataset_digest, label="expected_dataset_digest"),
            )
        if type(self.serving_active) is not bool or type(self.same_gpu) is not bool:
            raise StudioError("DF618", "serving_active and same_gpu must be booleans")
        if type(self.epochs) is not int or self.epochs < 1:
            raise StudioError("DF618", "epochs must be a positive integer")
        if type(self.learning_rate) not in (int, float) or not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise StudioError("DF618", "learning_rate must be finite and positive")

    def dataset_digest(self) -> str:
        """Compute deterministic content digest for the supplied dataset or pre-split rows."""
        if self.dataset_rows or self.train_rows or self.valid_rows:
            return _sha256_hex({
                "dataset_rows": list(self.dataset_rows),
                "train_rows": list(self.train_rows),
                "valid_rows": list(self.valid_rows),
                "eval_split_ratio": self.eval_split_ratio,
                "seed": self.seed,
            })
        if self.expected_dataset_digest is not None:
            return self.expected_dataset_digest
        return _sha256_hex({"empty_dataset": True})

    def policy_digest(self) -> str:
        """Compute deterministic digest binding the Forge Impact release policy."""
        policy = self.impact_policy or ImpactGatePolicy()
        return _sha256_hex({
            "schema": IMPACT_GATE_SCHEMA,
            "policy_id": self.policy_id,
            "policy": asdict(policy),
        })

    def config_digest(self) -> str:
        """Compute deterministic digest for training, export, and policy settings."""
        return _sha256_hex({
            "target_family": self.target_family,
            "objective": self.objective,
            "execution_mode": self.execution_mode,
            "batch_size": self.batch_size,
            "max_seq_length": self.max_seq_length,
            "lora_r": self.lora_r,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "quantization_mode": self.quantization_mode,
            "gradient_checkpointing": self.gradient_checkpointing,
            "export_format": self.export_format,
            "policy_digest": self.policy_digest(),
            "config_overrides": dict(self.config_overrides),
        })

    def input_digest(self, step: str = "pipeline") -> str:
        """Compute content-addressed digest for ``(project_id, step, inputs)``."""
        return _sha256_hex({
            "project_id": self.project_id,
            "step": step,
            "base_model": self.base_model,
            "dataset_digest": self.dataset_digest(),
            "config_digest": self.config_digest(),
            "policy_digest": self.policy_digest(),
            "active_sha256": self.active_sha256,
            "export_format": self.export_format,
        })


@dataclass(frozen=True)
class AutoForgeStagePlan:
    """Inspectable plan entry for one AutoForge stage."""

    stage: str
    order: int
    description: str
    reused_module: str
    mutates_state: bool
    requires_gpu: bool
    input_digest: str
    status: str = "planned"
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "order": self.order,
            "description": self.description,
            "reused_module": self.reused_module,
            "mutates_state": self.mutates_state,
            "requires_gpu": self.requires_gpu,
            "input_digest": self.input_digest,
            "status": self.status,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class AutoForgePlan:
    """Read-only, side-effect-free AutoForge dry-run execution plan."""

    project_id: str
    base_model: str
    output_slug: str
    dataset_digest: str
    config_digest: str
    policy_digest: str
    pipeline_digest: str
    vram_estimate: dict[str, Any]
    kaggle_disk_estimate: dict[str, Any] | None
    dedup_summary: dict[str, Any]
    split_summary: dict[str, Any]
    budget: dict[str, Any]
    stages: tuple[AutoForgeStagePlan, ...]
    local_run_hint: str
    created_at: str
    warnings: tuple[str, ...] = ()
    schema: str = AUTOFORGE_PLAN_SCHEMA
    mode: str = "dry_run"
    execution_note: str = "dry_run: no models modified and no training started"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "mode": self.mode,
            "project_id": self.project_id,
            "base_model": self.base_model,
            "output_slug": self.output_slug,
            "dataset_digest": self.dataset_digest,
            "config_digest": self.config_digest,
            "policy_digest": self.policy_digest,
            "pipeline_digest": self.pipeline_digest,
            "vram_estimate": dict(self.vram_estimate),
            "kaggle_disk_estimate": dict(self.kaggle_disk_estimate) if self.kaggle_disk_estimate is not None else None,
            "dedup_summary": dict(self.dedup_summary),
            "split_summary": dict(self.split_summary),
            "budget": dict(self.budget),
            "stages": [stage.to_dict() for stage in self.stages],
            "local_run_hint": self.local_run_hint,
            "created_at": self.created_at,
            "warnings": list(self.warnings),
            "execution_note": self.execution_note,
        }


@dataclass(frozen=True)
class AutoForgeExecutors:
    """Injected callbacks bridging AutoForge orchestration to concrete runtimes.

    Leave callbacks ``None`` for dry-run, plan-only, or unconfigured stages; AutoForge
    never fabricates GPU, export, evaluation, or serving verification outputs.
    """

    release_gpu_fn: Callable[[dict[str, Any]], bool] | None = None
    hardware_gate_fn: Callable[..., dict[str, Any]] | None = None
    train_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    export_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    impact_eval_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    served_sha256_fn: Callable[[], str] | None = None
    checkpoint_exists_fn: Callable[[str], bool] | None = None


def _tuple_key(project_id: str, step: str, input_digest: str) -> str:
    return f"{project_id}::{step}::{input_digest}"


class AutoForgeIntentStore:
    """Durable, atomic, project-scoped idempotency intent store (Audit A2).

    Persists ``(project_id, step, input_digest)`` -> ``run_id`` mappings atomically using
    ``runner_protocol.atomic_write_json`` (exclusive sibling temp file + fsync + os.replace).
    Rejects cross-project intent key reuse and prevents late replays from overwriting
    another project's state.
    """

    def __init__(self, state_dir: str | Path) -> None:
        root = Path(state_dir)
        root.mkdir(parents=True, exist_ok=True)
        try:
            reject_link_ancestors(root)
        except (OSError, ValueError) as exc:
            raise StudioError("DF618", f"Unsafe AutoForge state directory: {exc}") from exc
        self._root = root
        self._intents_path = root / _INTENTS_FILENAME
        self._runs_dir = root / _RUNS_DIRNAME
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @property
    def root(self) -> Path:
        return self._root

    @property
    def intents_path(self) -> Path:
        return self._intents_path

    def _empty_state(self) -> dict[str, Any]:
        return {
            "schema": AUTOFORGE_INTENT_SCHEMA,
            "intents": {},
            "by_tuple": {},
            "project_runs": {},
            "updated_at": utc_now_iso(),
        }

    def _read_state_unlocked(self) -> dict[str, Any]:
        if not self._intents_path.exists():
            return self._empty_state()
        try:
            raw = json.loads(self._intents_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise StudioError("DF618", f"Corrupt AutoForge intent store: {exc}") from exc
        if not isinstance(raw, dict) or raw.get("schema") != AUTOFORGE_INTENT_SCHEMA:
            raise StudioError("DF618", "Unsupported or corrupt AutoForge intent store schema")
        for key in ("intents", "by_tuple", "project_runs"):
            if not isinstance(raw.get(key), dict):
                raise StudioError("DF618", f"AutoForge intent store missing mapping field {key!r}")
        return raw

    def _write_state_unlocked(self, state: dict[str, Any]) -> str:
        state["updated_at"] = utc_now_iso()
        return atomic_write_json(self._intents_path, state)

    def _run_path(self, run_id: str) -> Path:
        clean = _validate_identifier(run_id, "run_id")
        return self._runs_dir / f"{clean}.json"

    def lookup_intent(
        self,
        *,
        project_id: str,
        step: str,
        input_digest: str,
        intent_key: str | None = None,
    ) -> tuple[dict[str, Any] | None, bool]:
        """Look up an existing intent, enforcing strict project isolation.

        Returns ``(record_or_none, digest_mismatch)``. Raises ``StudioError("DF618")``
        if ``intent_key`` is already owned by a different ``project_id``.
        """
        pid = _validate_identifier(project_id, "project_id")
        clean_step = _validate_identifier(step, "step")
        digest = _normalize_sha256(input_digest, label="input_digest")
        assert digest is not None
        explicit_key = _validate_identifier(intent_key, "intent_key") if intent_key is not None else None
        tkey = _tuple_key(pid, clean_step, digest)

        with self._lock:
            state = self._read_state_unlocked()
            if explicit_key is not None and explicit_key in state["intents"]:
                record = state["intents"][explicit_key]
                if record.get("project_id") != pid:
                    raise StudioError(
                        "DF618",
                        f"Cross-project idempotency key reuse rejected for key {explicit_key!r}",
                    )
                if record.get("input_digest") != digest:
                    return dict(record), True
                if record.get("status") == "invalidated":
                    return None, False
                return dict(record), False

            mapped_key = state["by_tuple"].get(tkey)
            if mapped_key is not None and mapped_key in state["intents"]:
                record = state["intents"][mapped_key]
                if record.get("project_id") != pid:
                    raise StudioError("DF618", "Cross-project intent mapping integrity violation")
                if record.get("status") == "invalidated":
                    return None, False
                return dict(record), False
            return None, False

    def register_or_get_intent(
        self,
        *,
        project_id: str,
        step: str,
        input_digest: str,
        intent_key: str | None = None,
        run_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Atomically persist a new durable intent or return an existing matching one.

        Returns ``(record, created_new)``.
        """
        pid = _validate_identifier(project_id, "project_id")
        clean_step = _validate_identifier(step, "step")
        digest = _normalize_sha256(input_digest, label="input_digest")
        assert digest is not None
        explicit_key = _validate_identifier(intent_key, "intent_key") if intent_key is not None else None
        tkey = _tuple_key(pid, clean_step, digest)

        with self._lock:
            state = self._read_state_unlocked()
            if explicit_key is not None and explicit_key in state["intents"]:
                existing = state["intents"][explicit_key]
                if existing.get("project_id") != pid:
                    raise StudioError(
                        "DF618",
                        f"Cross-project idempotency key reuse rejected for key {explicit_key!r}",
                    )
                if existing.get("input_digest") == digest and existing.get("status") != "invalidated":
                    return dict(existing), False
                if existing.get("input_digest") != digest:
                    raise StudioError(
                        "DF618",
                        f"Idempotency key {explicit_key!r} bound to a different input_digest",
                    )

            mapped_key = state["by_tuple"].get(tkey)
            if mapped_key is not None and mapped_key in state["intents"]:
                existing = state["intents"][mapped_key]
                if existing.get("project_id") != pid:
                    raise StudioError("DF618", "Cross-project intent mapping integrity violation")
                if existing.get("status") != "invalidated":
                    return dict(existing), False

            resolved_key = explicit_key or stable_digest(
                "intent",
                {"project_id": pid, "step": clean_step, "input_digest": digest},
            )
            if resolved_key in state["intents"]:
                existing = state["intents"][resolved_key]
                if existing.get("project_id") != pid:
                    raise StudioError(
                        "DF618",
                        f"Cross-project idempotency key reuse rejected for key {resolved_key!r}",
                    )
                if existing.get("status") == "invalidated":
                    resolved_key = stable_digest(
                        "intent",
                        {
                            "project_id": pid,
                            "step": clean_step,
                            "input_digest": digest,
                            "prev": existing.get("run_id"),
                            "ts": time.time_ns(),
                        },
                    )

            assigned_run_id = _validate_identifier(
                run_id or stable_digest("af", {"project_id": pid, "key": resolved_key, "digest": digest}),
                "run_id",
            )
            now = utc_now_iso()
            record: dict[str, Any] = {
                "intent_key": resolved_key,
                "project_id": pid,
                "step": clean_step,
                "input_digest": digest,
                "run_id": assigned_run_id,
                "status": "registered",
                "created_at": now,
                "updated_at": now,
                "metadata": dict(metadata or {}),
                "checkpoint_path": None,
                "verdict": None,
            }
            state["intents"][resolved_key] = record
            state["by_tuple"][tkey] = resolved_key
            if clean_step == "pipeline":
                project_list = list(state["project_runs"].get(pid) or ())
                if assigned_run_id not in project_list:
                    project_list.append(assigned_run_id)
                state["project_runs"][pid] = project_list
            self._write_state_unlocked(state)
            return dict(record), True

    def update_intent(
        self,
        intent_key: str,
        *,
        project_id: str,
        status: str | None = None,
        checkpoint_path: str | None = None,
        verdict: str | None = None,
        metadata_updates: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Update an existing intent only if owned by ``project_id`` (blocks late cross-project writes)."""
        pid = _validate_identifier(project_id, "project_id")
        clean_key = _validate_identifier(intent_key, "intent_key")
        with self._lock:
            state = self._read_state_unlocked()
            if clean_key not in state["intents"]:
                raise StudioError("DF618", f"Unknown intent key {clean_key!r}")
            record = state["intents"][clean_key]
            if record.get("project_id") != pid:
                raise StudioError(
                    "DF618",
                    f"Cross-project intent overwrite rejected for key {clean_key!r}",
                )
            if status is not None:
                record["status"] = status
            if checkpoint_path is not None:
                record["checkpoint_path"] = checkpoint_path
            if verdict is not None:
                record["verdict"] = verdict
            if metadata_updates:
                merged = dict(record.get("metadata") or {})
                merged.update(metadata_updates)
                record["metadata"] = merged
            record["updated_at"] = utc_now_iso()
            state["intents"][clean_key] = record
            self._write_state_unlocked(state)
            return dict(record)

    def invalidate_stale_for_project(
        self,
        *,
        project_id: str,
        current_base_model: str,
        current_dataset_digest: str,
        current_config_digest: str,
        current_policy_digest: str,
        reason: str = "input_digest_changed",
    ) -> list[dict[str, Any]]:
        """Invalidate prior intents/checkpoints/verdicts whose digests no longer match."""
        pid = _validate_identifier(project_id, "project_id")
        invalidated: list[dict[str, Any]] = []
        now = utc_now_iso()
        with self._lock:
            state = self._read_state_unlocked()
            changed = False
            for key, record in list(state["intents"].items()):
                if record.get("project_id") != pid or record.get("status") == "invalidated":
                    continue
                meta = record.get("metadata") or {}
                mismatches: list[str] = []
                if meta.get("base_model") and meta["base_model"] != current_base_model:
                    mismatches.append("base_model")
                if meta.get("dataset_digest") and meta["dataset_digest"] != current_dataset_digest:
                    mismatches.append("dataset_digest")
                if meta.get("config_digest") and meta["config_digest"] != current_config_digest:
                    mismatches.append("config_digest")
                if meta.get("policy_digest") and meta["policy_digest"] != current_policy_digest:
                    mismatches.append("policy_digest")
                if not mismatches:
                    continue
                record["status"] = "invalidated"
                record["invalidated_at"] = now
                record["invalidated_reason"] = reason
                record["mismatched_fields"] = mismatches
                record["updated_at"] = now
                state["intents"][key] = record
                tkey = _tuple_key(pid, str(record.get("step") or ""), str(record.get("input_digest") or ""))
                if state["by_tuple"].get(tkey) == key:
                    del state["by_tuple"][tkey]
                invalidated.append({
                    "intent_key": key,
                    "step": record.get("step"),
                    "run_id": record.get("run_id"),
                    "checkpoint_path": record.get("checkpoint_path"),
                    "verdict": record.get("verdict"),
                    "mismatched_fields": mismatches,
                    "reason": reason,
                })
                changed = True
            if changed:
                self._write_state_unlocked(state)
        return invalidated

    def save_run(self, run_record: Mapping[str, Any]) -> str:
        """Atomically persist a full AutoForge run record keyed by ``run_id``."""
        run_id = _validate_identifier(str(run_record.get("run_id") or ""), "run_id")
        with self._lock:
            target = self._run_path(run_id)
            if target.exists():
                existing = json.loads(target.read_text(encoding="utf-8"))
                if existing.get("project_id") != run_record.get("project_id"):
                    raise StudioError(
                        "DF618",
                        f"Cross-project run record overwrite rejected for run_id {run_id!r}",
                    )
            return atomic_write_json(target, dict(run_record))

    def load_run(self, run_id: str) -> dict[str, Any] | None:
        target = self._run_path(run_id)
        if not target.exists():
            return None
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise StudioError("DF618", f"Corrupt AutoForge run record {run_id!r}: {exc}") from exc
        if not isinstance(raw, dict):
            raise StudioError("DF618", f"AutoForge run record {run_id!r} must be a JSON object")
        return raw

    def count_project_runs(self, project_id: str) -> int:
        pid = _validate_identifier(project_id, "project_id")
        with self._lock:
            state = self._read_state_unlocked()
            return len(state["project_runs"].get(pid) or ())

    def list_project_runs(self, project_id: str) -> list[dict[str, Any]]:
        pid = _validate_identifier(project_id, "project_id")
        with self._lock:
            state = self._read_state_unlocked()
            run_ids = list(state["project_runs"].get(pid) or ())
        records: list[dict[str, Any]] = []
        for rid in run_ids:
            rec = self.load_run(rid)
            if rec is not None:
                records.append(rec)
        return records


def _audit_dataset(request: AutoForgeRequest) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Run read-only dedup and disjoint split checks using bundle_dedup & split_guard."""
    warnings: list[str] = []
    source_rows = list(request.dataset_rows) or [*request.train_rows, *request.valid_rows]
    exact_seen: set[str] = set()
    unique_rows: list[str] = []
    exact_duplicates = 0
    for row in source_rows:
        digest = hashlib.sha256(row.strip().encode("utf-8")).hexdigest()
        if digest in exact_seen:
            exact_duplicates += 1
        else:
            exact_seen.add(digest)
            unique_rows.append(row)

    near_pairs = 0
    checked_rows = unique_rows[:_MAX_NEAR_DUP_PAIRWISE]
    capped = len(unique_rows) > _MAX_NEAR_DUP_PAIRWISE
    if capped:
        warnings.append(
            f"Near-duplicate scan capped at first {_MAX_NEAR_DUP_PAIRWISE} unique rows "
            f"(out of {len(unique_rows)})."
        )
    shingles = [text_shingles(row) for row in checked_rows]
    simhashes = [text_simhash(s) for s in shingles]
    for i in range(len(checked_rows)):
        for j in range(i + 1, len(checked_rows)):
            if (
                fingerprints_match(simhashes[i], simhashes[j])
                or jaccard_similarity(shingles[i], shingles[j]) >= TEXT_JACCARD_THRESHOLD
            ):
                near_pairs += 1

    dedup_summary = {
        "total_rows": len(source_rows),
        "unique_rows": len(unique_rows),
        "exact_duplicate_count": exact_duplicates,
        "near_duplicate_pair_count": near_pairs,
        "near_dup_checked_count": len(checked_rows),
        "near_dup_capped": capped,
    }

    split_summary: dict[str, Any]
    if request.train_rows or request.valid_rows:
        try:
            assert_disjoint_splits(request.train_rows, request.valid_rows)
            split_summary = {
                "status": "disjoint",
                "train_count": len(request.train_rows),
                "valid_count": len(request.valid_rows),
                "error": None,
            }
        except StudioError as exc:
            split_summary = {
                "status": "leakage_detected",
                "train_count": len(request.train_rows),
                "valid_count": len(request.valid_rows),
                "error": exc.message,
            }
            warnings.append(exc.message)
    elif request.dataset_rows:
        try:
            train_split, valid_split = guard_mlx_train_val_split(
                request.dataset_rows,
                eval_split_ratio=request.eval_split_ratio,
                seed=request.seed,
            )
            split_summary = {
                "status": "disjoint",
                "train_count": len(train_split),
                "valid_count": len(valid_split),
                "error": None,
            }
        except StudioError as exc:
            split_summary = {
                "status": "invalid_split",
                "train_count": 0,
                "valid_count": 0,
                "error": exc.message,
            }
            warnings.append(exc.message)
    else:
        split_summary = {
            "status": "not_supplied",
            "train_count": 0,
            "valid_count": 0,
            "error": None,
        }
        warnings.append("No dataset rows supplied; split leakage check deferred.")

    return dedup_summary, split_summary, warnings


class AutoForgeOrchestrator:
    """One-click end-to-end fine-tune orchestrator with durable intents and fail-closed gates."""

    def __init__(
        self,
        state_dir: str | Path,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.intent_store = AutoForgeIntentStore(state_dir)
        self._clock = clock

    def build_plan(self, request: AutoForgeRequest) -> AutoForgePlan:
        """Build an inspectable dry-run plan without mutating models, intents, or GPUs."""
        dataset_digest = request.dataset_digest()
        config_digest = request.config_digest()
        policy_digest = request.policy_digest()
        pipeline_digest = request.input_digest("pipeline")
        slug = safe_export_slug(request.output_name or request.base_model.split("/")[-1], fallback="autoforge_model")

        dedup_summary, split_summary, warnings = _audit_dataset(request)
        vram_estimate = estimate_training_vram(
            base_model=request.base_model,
            target_family=request.target_family,
            batch_size=request.batch_size,
            max_seq_length=request.max_seq_length,
            lora_r=request.lora_r,
            quantization_mode=request.quantization_mode,
            gradient_checkpointing=request.gradient_checkpointing,
            available_vram_gb=request.available_vram_gb,
            known_model_params_b=request.known_model_params_b,
            objective=request.objective if request.objective in {"sft", "dpo", "orpo", "whisper_stt", "vlm_sft"} else "sft",
        )
        warnings.extend(vram_estimate.get("warnings") or ())

        kaggle_disk: dict[str, Any] | None = None
        if request.execution_mode == "kaggle_api":
            kaggle_disk = estimate_kaggle_working_gb(
                base_model=request.base_model,
                lora_r=request.lora_r,
                export_format=request.export_format,
                known_model_params_b=request.known_model_params_b,
            )
            warnings.extend(kaggle_disk.get("warnings") or ())

        stages: list[AutoForgeStagePlan] = []
        for idx, (stage_name, description, reused_module, mutates_state, requires_gpu) in enumerate(
            _STAGE_SPECS, start=1
        ):
            stage_digest = request.input_digest(stage_name)
            notes: list[str] = []
            status = "planned"
            if stage_name == "dataset_audit" and split_summary["status"] in {"leakage_detected", "invalid_split"}:
                status = "blocked"
                notes.append(str(split_summary["error"]))
            elif stage_name == "hardware_preflight" and vram_estimate.get("status") == "exceeds":
                status = "blocked"
                notes.append("Estimated VRAM exceeds available_vram_gb.")
            elif stage_name == "gpu_release" and not (request.serving_active and request.same_gpu):
                notes.append("No active serving runtime declared on the same GPU; release hook will be skipped.")
            elif stage_name == "gated_swap" and request.active_sha256 is None:
                notes.append("active_sha256 not set; pipeline can only produce candidate_only until bound.")

            stages.append(
                AutoForgeStagePlan(
                    stage=stage_name,
                    order=idx,
                    description=description,
                    reused_module=reused_module,
                    mutates_state=mutates_state,
                    requires_gpu=requires_gpu,
                    input_digest=stage_digest,
                    status=status,
                    notes=tuple(notes),
                )
            )

        local_hint = default_local_run_hint(
            base_model=request.base_model,
            export_format=request.export_format,  # type: ignore[arg-type]
            output_name=slug,
        )
        return AutoForgePlan(
            project_id=request.project_id,
            base_model=request.base_model,
            output_slug=slug,
            dataset_digest=dataset_digest,
            config_digest=config_digest,
            policy_digest=policy_digest,
            pipeline_digest=pipeline_digest,
            vram_estimate=vram_estimate,
            kaggle_disk_estimate=kaggle_disk,
            dedup_summary=dedup_summary,
            split_summary=split_summary,
            budget=request.budget.to_dict(),
            stages=tuple(stages),
            local_run_hint=local_hint,
            created_at=utc_now_iso(),
            warnings=tuple(dict.fromkeys(warnings)),
        )

    def _stage_entry(
        self,
        stage: str,
        status: str,
        *,
        reason: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "stage": stage,
            "status": status,
            "reason": reason,
            "timestamp": utc_now_iso(),
            "details": dict(details or {}),
        }

    def _finalize_run(
        self,
        record: dict[str, Any],
        *,
        outcome: str,
        reason: str | None,
        intent_key: str | None = None,
        project_id: str | None = None,
        checkpoint_path: str | None = None,
        verdict: str | None = None,
    ) -> dict[str, Any]:
        if outcome not in AUTOFORGE_OUTCOMES:
            raise StudioError("DF618", f"Invalid AutoForge outcome: {outcome!r}")
        record["outcome"] = outcome
        record["reason"] = reason
        record["updated_at"] = utc_now_iso()
        self.intent_store.save_run(record)
        if intent_key is not None and project_id is not None:
            intent_status = "completed" if outcome in {"promoted", "candidate_only", "plan_only"} else outcome
            self.intent_store.update_intent(
                intent_key,
                project_id=project_id,
                status=intent_status,
                checkpoint_path=checkpoint_path,
                verdict=verdict,
                metadata_updates={
                    "outcome": outcome,
                    "reason": reason,
                    "base_model": record["base_model"],
                    "dataset_digest": record["dataset_digest"],
                    "config_digest": record["config_digest"],
                    "policy_digest": record["policy_digest"],
                },
            )
        return record

    def _check_resume_checkpoint(
        self,
        checkpoint_path: str | None,
        *,
        request: AutoForgeRequest,
        plan: AutoForgePlan,
        executors: AutoForgeExecutors | None,
        require_checkpoint: bool,
    ) -> tuple[bool, str | None, dict[str, Any]]:
        """Fail-closed checkpoint check; never silently restarts from scratch."""
        if checkpoint_path is None:
            if require_checkpoint:
                return False, "missing_checkpoint", {"checkpoint_path": None}
            return True, None, {"mode": "fresh", "checkpoint_path": None}

        if executors is not None and executors.checkpoint_exists_fn is not None:
            try:
                exists = executors.checkpoint_exists_fn(checkpoint_path) is True
            except Exception as exc:  # noqa: BLE001 - fail closed into run record.
                return False, "missing_checkpoint", {"checkpoint_path": checkpoint_path, "error": str(exc)}
            if not exists:
                return False, "missing_checkpoint", {"checkpoint_path": checkpoint_path}
            return True, None, {"mode": "resume", "checkpoint_path": checkpoint_path, "verified_via": "adapter"}

        ckpt_dir = Path(checkpoint_path)
        if not ckpt_dir.exists() or not ckpt_dir.is_dir():
            return False, "missing_checkpoint", {"checkpoint_path": checkpoint_path}

        has_manifest = (ckpt_dir / CHECKPOINT_MANIFEST_FILENAME).is_file()
        expectation = ResumeExpectation(
            plan_digest=plan.pipeline_digest if has_manifest else None,
            dataset_digest=plan.dataset_digest if has_manifest else None,
            base_model=request.base_model if has_manifest else None,
            require_manifest=has_manifest,
        )
        try:
            decision = resolve_resume_decision(checkpoint_path, expectation=expectation)
        except StudioError as exc:
            reason = "missing_checkpoint" if "does not exist" in exc.message else "checkpoint_invalid"
            return False, reason, {"checkpoint_path": checkpoint_path, "error": exc.message}
        return True, None, {
            "mode": decision.mode,
            "checkpoint_path": decision.checkpoint_path,
            "reason": decision.reason,
        }

    def run(
        self,
        request: AutoForgeRequest,
        *,
        dry_run: bool = False,
        intent_key: str | None = None,
        executors: AutoForgeExecutors | None = None,
        confirm_swap: bool = False,
        resume_from_checkpoint: str | None = None,
        elapsed_s: float = 0.0,
        spent_cost_usd: float = 0.0,
        fail_on_digest_change: bool = False,
        require_checkpoint_for_resume: bool = False,
    ) -> dict[str, Any]:
        """Run or plan an AutoForge pipeline with durable intents and fail-closed gates."""
        start_mono = self._clock()
        plan = self.build_plan(request)
        if dry_run:
            return {
                "schema": AUTOFORGE_RUN_SCHEMA,
                "project_id": request.project_id,
                "outcome": "dry_run",
                "reason": None,
                "mutated_models": False,
                "training_started": False,
                "promoted": False,
                "serving_model_untouched": True,
                "idempotent_replay": False,
                "duplicate_launch_prevented": False,
                "plan": plan.to_dict(),
                "stages": [stage.to_dict() for stage in plan.stages],
            }

        if not _is_finite_non_negative(elapsed_s):
            raise StudioError("DF618", "elapsed_s must be finite and non-negative")
        if not _is_finite_non_negative(spent_cost_usd):
            raise StudioError("DF618", "spent_cost_usd must be finite and non-negative")

        # 1. Check durable idempotency BEFORE budget checks so replays return the existing run_id.
        existing_intent, key_digest_mismatch = self.intent_store.lookup_intent(
            project_id=request.project_id,
            step="pipeline",
            input_digest=plan.pipeline_digest,
            intent_key=intent_key,
        )
        if existing_intent is not None and not key_digest_mismatch:
            prior_run = self.intent_store.load_run(str(existing_intent["run_id"]))
            if prior_run is not None:
                replay = dict(prior_run)
                replay["idempotent_replay"] = True
                replay["duplicate_launch_prevented"] = True
                return replay
            return {
                "schema": AUTOFORGE_RUN_SCHEMA,
                "run_id": existing_intent["run_id"],
                "intent_key": existing_intent["intent_key"],
                "project_id": request.project_id,
                "outcome": existing_intent.get("status", "blocked"),
                "reason": "existing_intent_without_run_record",
                "idempotent_replay": True,
                "duplicate_launch_prevented": True,
                "promoted": False,
                "serving_model_untouched": True,
                "stages": [],
            }

        # 2. Detect changed base_model / dataset / config / policy digests and invalidate stale state.
        invalidated = self.intent_store.invalidate_stale_for_project(
            project_id=request.project_id,
            current_base_model=request.base_model,
            current_dataset_digest=plan.dataset_digest,
            current_config_digest=plan.config_digest,
            current_policy_digest=plan.policy_digest,
            reason="input_digest_changed",
        )
        if key_digest_mismatch and existing_intent is not None:
            invalidated_entry = {
                "intent_key": existing_intent["intent_key"],
                "step": existing_intent.get("step"),
                "run_id": existing_intent.get("run_id"),
                "checkpoint_path": existing_intent.get("checkpoint_path"),
                "verdict": existing_intent.get("verdict"),
                "mismatched_fields": ["input_digest"],
                "reason": "intent_key_digest_changed",
            }
            if invalidated_entry not in invalidated:
                invalidated.append(invalidated_entry)
            blocked_run_id = stable_digest(
                "af-blocked",
                {
                    "project_id": request.project_id,
                    "pipeline_digest": plan.pipeline_digest,
                    "reason": "intent_key_digest_changed",
                },
            )
            blocked_record: dict[str, Any] = {
                "schema": AUTOFORGE_RUN_SCHEMA,
                "run_id": blocked_run_id,
                "intent_key": intent_key,
                "project_id": request.project_id,
                "base_model": request.base_model,
                "dataset_digest": plan.dataset_digest,
                "config_digest": plan.config_digest,
                "policy_digest": plan.policy_digest,
                "pipeline_digest": plan.pipeline_digest,
                "active_sha256": request.active_sha256,
                "candidate_sha256": None,
                "promoted": False,
                "serving_model_untouched": True,
                "training_started": False,
                "idempotent_replay": False,
                "duplicate_launch_prevented": False,
                "invalidated_artifacts": invalidated,
                "plan": plan.to_dict(),
                "stages": [],
                "created_at": utc_now_iso(),
            }
            return self._finalize_run(
                blocked_record,
                outcome="blocked",
                reason="stale_digest_invalidated",
            )

        if invalidated and (fail_on_digest_change or resume_from_checkpoint or request.resume_checkpoint_path):
            blocked_run_id = stable_digest(
                "af-blocked",
                {
                    "project_id": request.project_id,
                    "pipeline_digest": plan.pipeline_digest,
                    "reason": "stale_digest_invalidated",
                    "count": len(invalidated),
                },
            )
            blocked_record = {
                "schema": AUTOFORGE_RUN_SCHEMA,
                "run_id": blocked_run_id,
                "intent_key": intent_key,
                "project_id": request.project_id,
                "base_model": request.base_model,
                "dataset_digest": plan.dataset_digest,
                "config_digest": plan.config_digest,
                "policy_digest": plan.policy_digest,
                "pipeline_digest": plan.pipeline_digest,
                "active_sha256": request.active_sha256,
                "candidate_sha256": None,
                "promoted": False,
                "serving_model_untouched": True,
                "training_started": False,
                "idempotent_replay": False,
                "duplicate_launch_prevented": False,
                "invalidated_artifacts": invalidated,
                "plan": plan.to_dict(),
                "stages": [],
                "created_at": utc_now_iso(),
            }
            return self._finalize_run(
                blocked_record,
                outcome="blocked",
                reason="stale_digest_invalidated",
            )

        # 3. Budget guards (checked before registering/launching a new training run).
        budget = request.budget
        existing_run_count = self.intent_store.count_project_runs(request.project_id)
        budget_reason: str | None = None
        if existing_run_count >= budget.max_runs:
            budget_reason = "budget_max_runs_exceeded"
        elif elapsed_s >= budget.max_wall_time_s:
            budget_reason = "budget_wall_time_exceeded"
        elif budget.max_cost_usd is not None and spent_cost_usd >= budget.max_cost_usd:
            budget_reason = "budget_cost_exceeded"
        if budget_reason is not None:
            blocked_run_id = stable_digest(
                "af-budget",
                {
                    "project_id": request.project_id,
                    "pipeline_digest": plan.pipeline_digest,
                    "reason": budget_reason,
                    "run_count": existing_run_count,
                },
            )
            budget_record = {
                "schema": AUTOFORGE_RUN_SCHEMA,
                "run_id": blocked_run_id,
                "intent_key": intent_key,
                "project_id": request.project_id,
                "base_model": request.base_model,
                "dataset_digest": plan.dataset_digest,
                "config_digest": plan.config_digest,
                "policy_digest": plan.policy_digest,
                "pipeline_digest": plan.pipeline_digest,
                "active_sha256": request.active_sha256,
                "candidate_sha256": None,
                "promoted": False,
                "serving_model_untouched": True,
                "training_started": False,
                "idempotent_replay": False,
                "duplicate_launch_prevented": False,
                "invalidated_artifacts": invalidated,
                "budget_usage": {
                    "prior_runs": existing_run_count,
                    "elapsed_s": float(elapsed_s),
                    "spent_cost_usd": float(spent_cost_usd),
                },
                "plan": plan.to_dict(),
                "stages": [],
                "created_at": utc_now_iso(),
            }
            return self._finalize_run(budget_record, outcome="blocked", reason=budget_reason)

        # 4. Register durable pipeline intent atomically before mutating anything.
        intent_record, created_new = self.intent_store.register_or_get_intent(
            project_id=request.project_id,
            step="pipeline",
            input_digest=plan.pipeline_digest,
            intent_key=intent_key,
            metadata={
                "base_model": request.base_model,
                "dataset_digest": plan.dataset_digest,
                "config_digest": plan.config_digest,
                "policy_digest": plan.policy_digest,
            },
        )
        resolved_intent_key = str(intent_record["intent_key"])
        run_id = str(intent_record["run_id"])
        if not created_new:
            prior_run = self.intent_store.load_run(run_id)
            if prior_run is not None:
                replay = dict(prior_run)
                replay["idempotent_replay"] = True
                replay["duplicate_launch_prevented"] = True
                return replay

        exec_hooks = executors or AutoForgeExecutors()
        stage_results: list[dict[str, Any]] = []
        current_cost = float(spent_cost_usd)
        run_record: dict[str, Any] = {
            "schema": AUTOFORGE_RUN_SCHEMA,
            "run_id": run_id,
            "intent_key": resolved_intent_key,
            "project_id": request.project_id,
            "base_model": request.base_model,
            "dataset_digest": plan.dataset_digest,
            "config_digest": plan.config_digest,
            "policy_digest": plan.policy_digest,
            "pipeline_digest": plan.pipeline_digest,
            "active_sha256": request.active_sha256,
            "candidate_sha256": None,
            "candidate_artifact_ref": None,
            "promoted": False,
            "serving_model_untouched": True,
            "training_started": False,
            "idempotent_replay": False,
            "duplicate_launch_prevented": False,
            "invalidated_artifacts": invalidated,
            "impact_gate": None,
            "swap_receipt": None,
            "checkpoint_path": None,
            "budget_usage": {
                "prior_runs": existing_run_count,
                "elapsed_s": float(elapsed_s),
                "spent_cost_usd": current_cost,
            },
            "plan": plan.to_dict(),
            "stages": stage_results,
            "outcome": "plan_only",
            "reason": None,
            "created_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
        }
        self.intent_store.save_run(run_record)

        def check_runtime_budget() -> str | None:
            total_elapsed = elapsed_s + max(0.0, self._clock() - start_mono)
            run_record["budget_usage"] = {
                "prior_runs": existing_run_count,
                "elapsed_s": round(total_elapsed, 4),
                "spent_cost_usd": current_cost,
            }
            if total_elapsed >= budget.max_wall_time_s:
                return "budget_wall_time_exceeded"
            if budget.max_cost_usd is not None and current_cost >= budget.max_cost_usd:
                return "budget_cost_exceeded"
            return None

        # Stage 1: dataset_audit
        if plan.split_summary["status"] in {"leakage_detected", "invalid_split"}:
            stage_results.append(
                self._stage_entry(
                    "dataset_audit",
                    "blocked",
                    reason="split_leakage_detected"
                    if plan.split_summary["status"] == "leakage_detected"
                    else "invalid_split",
                    details={"dedup": plan.dedup_summary, "split": plan.split_summary},
                )
            )
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason=stage_results[-1]["reason"],
                intent_key=resolved_intent_key,
                project_id=request.project_id,
            )
        stage_results.append(
            self._stage_entry(
                "dataset_audit",
                "completed",
                details={"dedup": plan.dedup_summary, "split": plan.split_summary},
            )
        )
        self.intent_store.save_run(run_record)

        # Stage 2: hardware_preflight
        if plan.vram_estimate.get("status") == "exceeds":
            stage_results.append(
                self._stage_entry(
                    "hardware_preflight",
                    "blocked",
                    reason="vram_exceeds_budget",
                    details={"vram_estimate": plan.vram_estimate},
                )
            )
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason="vram_exceeds_budget",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
            )
        hw_gate_result: dict[str, Any] | None = None
        if request.serving_pid is not None or request.serving_endpoint is not None:
            gate_fn = exec_hooks.hardware_gate_fn or run_hardware_gate
            try:
                hw_gate_result = gate_fn(pid=request.serving_pid, endpoint=request.serving_endpoint)
            except Exception as exc:  # noqa: BLE001 - fail closed into run record.
                stage_results.append(
                    self._stage_entry(
                        "hardware_preflight",
                        "blocked",
                        reason="hardware_gate_error",
                        details={"error": str(exc)},
                    )
                )
                return self._finalize_run(
                    run_record,
                    outcome="blocked",
                    reason="hardware_gate_error",
                    intent_key=resolved_intent_key,
                    project_id=request.project_id,
                )
            if not isinstance(hw_gate_result, Mapping) or hw_gate_result.get("passed") is not True:
                reason = str((hw_gate_result or {}).get("reason") or "hardware_gate_failed")
                stage_results.append(
                    self._stage_entry(
                        "hardware_preflight",
                        "blocked",
                        reason=reason,
                        details={"vram_estimate": plan.vram_estimate, "hardware_gate": dict(hw_gate_result or {})},
                    )
                )
                return self._finalize_run(
                    run_record,
                    outcome="blocked",
                    reason=reason,
                    intent_key=resolved_intent_key,
                    project_id=request.project_id,
                )
        stage_results.append(
            self._stage_entry(
                "hardware_preflight",
                "completed",
                details={
                    "vram_estimate": plan.vram_estimate,
                    "hardware_gate": dict(hw_gate_result) if hw_gate_result is not None else {"status": "not_probed"},
                },
            )
        )
        self.intent_store.save_run(run_record)

        # Stage 3: gpu_release (explicit fail-closed hook before training on the same GPU)
        if request.serving_active and request.same_gpu:
            if exec_hooks.release_gpu_fn is None:
                stage_results.append(
                    self._stage_entry("gpu_release", "blocked", reason="gpu_release_hook_missing")
                )
                return self._finalize_run(
                    run_record,
                    outcome="blocked",
                    reason="gpu_release_hook_missing",
                    intent_key=resolved_intent_key,
                    project_id=request.project_id,
                )
            release_ctx = {
                "project_id": request.project_id,
                "run_id": run_id,
                "api_model_id": request.api_model_id,
                "serving_port": request.serving_port,
                "serving_device": request.serving_device,
                "serving_pid": request.serving_pid,
            }
            try:
                released = exec_hooks.release_gpu_fn(release_ctx)
            except Exception as exc:  # noqa: BLE001 - fail closed into run record.
                stage_results.append(
                    self._stage_entry(
                        "gpu_release",
                        "blocked",
                        reason="gpu_release_failed",
                        details={"error": str(exc)},
                    )
                )
                return self._finalize_run(
                    run_record,
                    outcome="blocked",
                    reason="gpu_release_failed",
                    intent_key=resolved_intent_key,
                    project_id=request.project_id,
                )
            if released is not True:
                stage_results.append(
                    self._stage_entry(
                        "gpu_release",
                        "blocked",
                        reason="gpu_release_unconfirmed",
                        details={"returned": released},
                    )
                )
                return self._finalize_run(
                    run_record,
                    outcome="blocked",
                    reason="gpu_release_unconfirmed",
                    intent_key=resolved_intent_key,
                    project_id=request.project_id,
                )
            stage_results.append(
                self._stage_entry("gpu_release", "completed", details={"released": True})
            )
        else:
            stage_results.append(
                self._stage_entry(
                    "gpu_release",
                    "skipped",
                    reason="serving_not_active_on_same_gpu",
                )
            )
        self.intent_store.save_run(run_record)

        # Stage 4: train (checkpoint resume verification + idempotent step execution)
        effective_checkpoint = resume_from_checkpoint or request.resume_checkpoint_path
        ckpt_ok, ckpt_reason, ckpt_details = self._check_resume_checkpoint(
            effective_checkpoint,
            request=request,
            plan=plan,
            executors=exec_hooks,
            require_checkpoint=require_checkpoint_for_resume,
        )
        if not ckpt_ok:
            stage_results.append(
                self._stage_entry("train", "blocked", reason=ckpt_reason, details=ckpt_details)
            )
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason=ckpt_reason,
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=effective_checkpoint,
            )

        over_budget = check_runtime_budget()
        if over_budget is not None:
            stage_results.append(self._stage_entry("train", "blocked", reason=over_budget))
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason=over_budget,
                intent_key=resolved_intent_key,
                project_id=request.project_id,
            )

        if exec_hooks.train_fn is None:
            stage_results.append(
                self._stage_entry("train", "not_executed", reason="no_train_executor", details=ckpt_details)
            )
            return self._finalize_run(
                run_record,
                outcome="plan_only",
                reason="no_train_executor",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
            )

        train_ctx = {
            "project_id": request.project_id,
            "run_id": run_id,
            "base_model": request.base_model,
            "dataset_digest": plan.dataset_digest,
            "config_digest": plan.config_digest,
            "pipeline_digest": plan.pipeline_digest,
            "output_slug": plan.output_slug,
            "resume": ckpt_details,
            "plan": plan.to_dict(),
        }
        run_record["training_started"] = True
        self.intent_store.save_run(run_record)
        try:
            train_result = exec_hooks.train_fn(train_ctx)
        except Exception as exc:  # noqa: BLE001 - fail closed into run record.
            stage_results.append(
                self._stage_entry("train", "failed", reason="train_executor_error", details={"error": str(exc)})
            )
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason="train_executor_error",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
            )
        if not isinstance(train_result, Mapping):
            stage_results.append(
                self._stage_entry("train", "failed", reason="invalid_train_result")
            )
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason="invalid_train_result",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
            )

        train_cost = train_result.get("cost_usd")
        if _is_finite_non_negative(train_cost):
            current_cost += float(train_cost)
        ckpt_saved = train_result.get("checkpoint_path")
        if isinstance(ckpt_saved, str) and ckpt_saved.strip():
            run_record["checkpoint_path"] = ckpt_saved.strip()
        candidate_sha = _extract_artifact_digest(train_result.get("candidate_sha256"))
        candidate_ref = train_result.get("adapter_path") or train_result.get("candidate_artifact_ref")
        if isinstance(candidate_ref, str) and candidate_ref.strip():
            run_record["candidate_artifact_ref"] = candidate_ref.strip()
        stage_results.append(
            self._stage_entry("train", "completed", details=dict(train_result))
        )
        self.intent_store.update_intent(
            resolved_intent_key,
            project_id=request.project_id,
            status="training_completed",
            checkpoint_path=run_record["checkpoint_path"],
            metadata_updates={
                "base_model": request.base_model,
                "dataset_digest": plan.dataset_digest,
                "config_digest": plan.config_digest,
                "policy_digest": plan.policy_digest,
            },
        )
        self.intent_store.save_run(run_record)

        # Stage 5: export_gguf
        over_budget = check_runtime_budget()
        if over_budget is not None:
            stage_results.append(self._stage_entry("export_gguf", "blocked", reason=over_budget))
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason=over_budget,
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
            )

        if exec_hooks.export_fn is None:
            if candidate_sha is None:
                stage_results.append(
                    self._stage_entry("export_gguf", "not_executed", reason="no_export_executor")
                )
                return self._finalize_run(
                    run_record,
                    outcome="candidate_only",
                    reason="no_export_executor",
                    intent_key=resolved_intent_key,
                    project_id=request.project_id,
                    checkpoint_path=run_record["checkpoint_path"],
                )
            stage_results.append(
                self._stage_entry("export_gguf", "skipped", reason="candidate_sha_provided_by_train")
            )
        else:
            export_ctx = {
                "project_id": request.project_id,
                "run_id": run_id,
                "output_slug": plan.output_slug,
                "export_format": request.export_format,
                "train_result": dict(train_result),
            }
            try:
                export_result = exec_hooks.export_fn(export_ctx)
            except Exception as exc:  # noqa: BLE001 - fail closed into run record.
                stage_results.append(
                    self._stage_entry(
                        "export_gguf",
                        "failed",
                        reason="export_executor_error",
                        details={"error": str(exc)},
                    )
                )
                return self._finalize_run(
                    run_record,
                    outcome="blocked",
                    reason="export_executor_error",
                    intent_key=resolved_intent_key,
                    project_id=request.project_id,
                    checkpoint_path=run_record["checkpoint_path"],
                )
            if not isinstance(export_result, Mapping):
                stage_results.append(
                    self._stage_entry("export_gguf", "failed", reason="invalid_export_result")
                )
                return self._finalize_run(
                    run_record,
                    outcome="blocked",
                    reason="invalid_export_result",
                    intent_key=resolved_intent_key,
                    project_id=request.project_id,
                    checkpoint_path=run_record["checkpoint_path"],
                )
            export_cost = export_result.get("cost_usd")
            if _is_finite_non_negative(export_cost):
                current_cost += float(export_cost)
            exported_sha = _extract_artifact_digest(
                export_result.get("candidate_sha256") or export_result.get("artifact_sha256")
            )
            if exported_sha is None:
                stage_results.append(
                    self._stage_entry(
                        "export_gguf",
                        "blocked",
                        reason="invalid_candidate_sha256",
                        details=dict(export_result),
                    )
                )
                return self._finalize_run(
                    run_record,
                    outcome="blocked",
                    reason="invalid_candidate_sha256",
                    intent_key=resolved_intent_key,
                    project_id=request.project_id,
                    checkpoint_path=run_record["checkpoint_path"],
                )
            artifact_path = export_result.get("artifact_path")
            if isinstance(artifact_path, str) and artifact_path.strip() and Path(artifact_path).is_file():
                try:
                    verify_artifact(artifact_path, exported_sha)
                except StudioError as exc:
                    stage_results.append(
                        self._stage_entry(
                            "export_gguf",
                            "blocked",
                            reason="export_sha_verification_failed",
                            details={"error": exc.message},
                        )
                    )
                    return self._finalize_run(
                        run_record,
                        outcome="blocked",
                        reason="export_sha_verification_failed",
                        intent_key=resolved_intent_key,
                        project_id=request.project_id,
                        checkpoint_path=run_record["checkpoint_path"],
                    )
            candidate_sha = exported_sha
            if isinstance(artifact_path, str) and artifact_path.strip():
                run_record["candidate_artifact_ref"] = artifact_path.strip()
            stage_results.append(
                self._stage_entry("export_gguf", "completed", details=dict(export_result))
            )

        run_record["candidate_sha256"] = candidate_sha
        self.intent_store.save_run(run_record)

        # Stage 6: forge_impact_eval (fail-closed gate; Audit A3)
        over_budget = check_runtime_budget()
        if over_budget is not None:
            stage_results.append(self._stage_entry("forge_impact_eval", "blocked", reason=over_budget))
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason=over_budget,
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
            )

        if exec_hooks.impact_eval_fn is None:
            stage_results.append(
                self._stage_entry("forge_impact_eval", "not_executed", reason="missing_impact_evidence")
            )
            return self._finalize_run(
                run_record,
                outcome="candidate_only",
                reason="missing_impact_evidence",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
            )

        eval_ctx = {
            "project_id": request.project_id,
            "run_id": run_id,
            "active_sha256": request.active_sha256,
            "candidate_sha256": candidate_sha,
            "policy_digest": plan.policy_digest,
            "pipeline_digest": plan.pipeline_digest,
        }
        try:
            eval_payload = exec_hooks.impact_eval_fn(eval_ctx)
        except Exception as exc:  # noqa: BLE001 - fail closed into run record.
            stage_results.append(
                self._stage_entry(
                    "forge_impact_eval",
                    "blocked",
                    reason="impact_eval_error",
                    details={"error": str(exc)},
                )
            )
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason="impact_eval_error",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
            )

        if not isinstance(eval_payload, Mapping) or not eval_payload:
            stage_results.append(
                self._stage_entry("forge_impact_eval", "not_executed", reason="missing_impact_evidence")
            )
            return self._finalize_run(
                run_record,
                outcome="candidate_only",
                reason="missing_impact_evidence",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
            )

        # Verify policy digest binding before inspecting verdict.
        supplied_policy_digest = eval_payload.get("policy_digest")
        if supplied_policy_digest is not None and supplied_policy_digest != plan.policy_digest:
            stage_results.append(
                self._stage_entry(
                    "forge_impact_eval",
                    "blocked",
                    reason="impact_policy_mismatch",
                    details={
                        "expected_policy_digest": plan.policy_digest,
                        "supplied_policy_digest": supplied_policy_digest,
                    },
                )
            )
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason="impact_policy_mismatch",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
                verdict="FAIL",
            )

        comparison = eval_payload.get("comparison")
        if not isinstance(comparison, dict):
            stage_results.append(
                self._stage_entry("forge_impact_eval", "not_executed", reason="missing_impact_evidence")
            )
            return self._finalize_run(
                run_record,
                outcome="candidate_only",
                reason="missing_impact_evidence",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
            )

        release_artifact = eval_payload.get("release_artifact")
        candidate_eval = eval_payload.get("candidate_eval")
        release_sha = _extract_artifact_digest(release_artifact)
        candidate_eval_sha = _extract_artifact_digest(candidate_eval)
        if release_sha is not None and release_sha != candidate_sha:
            stage_results.append(
                self._stage_entry(
                    "forge_impact_eval",
                    "blocked",
                    reason="impact_sha_mismatch",
                    details={"candidate_sha256": candidate_sha, "release_artifact_sha256": release_sha},
                )
            )
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason="impact_sha_mismatch",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
                verdict="FAIL",
            )
        if candidate_eval_sha is not None and candidate_eval_sha != candidate_sha:
            stage_results.append(
                self._stage_entry(
                    "forge_impact_eval",
                    "blocked",
                    reason="impact_sha_mismatch",
                    details={"candidate_sha256": candidate_sha, "candidate_eval_sha256": candidate_eval_sha},
                )
            )
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason="impact_sha_mismatch",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
                verdict="FAIL",
            )

        verification_scope = eval_payload.get("verification_scope")
        impact_policy = request.impact_policy or ImpactGatePolicy()
        gate = evaluate_impact_gate(
            comparison,
            policy=impact_policy,
            xray=eval_payload.get("xray") if isinstance(eval_payload.get("xray"), dict) else None,
            release_artifact=release_artifact,
            candidate_eval=candidate_eval,
            base_provenance=eval_payload.get("base_provenance"),
            candidate_provenance=eval_payload.get("candidate_provenance"),
            verification_scope=verification_scope if isinstance(verification_scope, Mapping) else None,
        )
        run_record["impact_gate"] = gate
        verdict = str(gate.get("verdict") or "INCONCLUSIVE")
        reasons = list(gate.get("reasons") or ())
        is_stale = (
            comparison.get("status") == "STALE"
            or "stale_evaluation" in reasons
            or bool(isinstance(candidate_eval, Mapping) and candidate_eval.get("stale"))
        )

        # Also enforce policy_digest presence for strict PASS promotion.
        if verdict == "PASS" and supplied_policy_digest is None:
            stage_results.append(
                self._stage_entry(
                    "forge_impact_eval",
                    "blocked",
                    reason="impact_policy_missing",
                    details={"gate": gate},
                )
            )
            return self._finalize_run(
                run_record,
                outcome="candidate_only",
                reason="impact_policy_missing",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
                verdict="INCONCLUSIVE",
            )

        if verdict == "PASS" and not gate.get("release_artifact_verified"):
            stage_results.append(
                self._stage_entry(
                    "forge_impact_eval",
                    "blocked",
                    reason="release_artifact_unverified",
                    details={"gate": gate},
                )
            )
            return self._finalize_run(
                run_record,
                outcome="candidate_only",
                reason="release_artifact_unverified",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
                verdict="INCONCLUSIVE",
            )

        if is_stale:
            stage_results.append(
                self._stage_entry("forge_impact_eval", "blocked", reason="impact_gate_stale", details={"gate": gate})
            )
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason="impact_gate_stale",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
                verdict="STALE",
            )

        if verdict == "FAIL":
            stage_results.append(
                self._stage_entry("forge_impact_eval", "blocked", reason="impact_gate_fail", details={"gate": gate})
            )
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason="impact_gate_fail",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
                verdict="FAIL",
            )

        if verdict != "PASS":
            stage_results.append(
                self._stage_entry(
                    "forge_impact_eval",
                    "blocked",
                    reason="impact_gate_inconclusive",
                    details={"gate": gate},
                )
            )
            return self._finalize_run(
                run_record,
                outcome="candidate_only",
                reason="impact_gate_inconclusive",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
                verdict=verdict,
            )

        stage_results.append(
            self._stage_entry("forge_impact_eval", "completed", details={"gate": gate})
        )
        self.intent_store.update_intent(
            resolved_intent_key,
            project_id=request.project_id,
            status="impact_passed",
            checkpoint_path=run_record["checkpoint_path"],
            verdict="PASS",
        )
        self.intent_store.save_run(run_record)

        # Stage 7: gated_swap (defense-in-depth fail-closed alias transition; Audit A3)
        if request.active_sha256 is None:
            stage_results.append(
                self._stage_entry("gated_swap", "skipped", reason="missing_active_sha256")
            )
            return self._finalize_run(
                run_record,
                outcome="candidate_only",
                reason="missing_active_sha256",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
                verdict="PASS",
            )
        if candidate_sha is None:
            stage_results.append(
                self._stage_entry("gated_swap", "blocked", reason="invalid_candidate_sha256")
            )
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason="invalid_candidate_sha256",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
                verdict="PASS",
            )
        if confirm_swap is not True:
            stage_results.append(
                self._stage_entry("gated_swap", "skipped", reason="swap_confirmation_required")
            )
            return self._finalize_run(
                run_record,
                outcome="candidate_only",
                reason="swap_confirmation_required",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
                verdict="PASS",
            )
        if exec_hooks.served_sha256_fn is None:
            stage_results.append(
                self._stage_entry("gated_swap", "skipped", reason="missing_served_sha_probe")
            )
            return self._finalize_run(
                run_record,
                outcome="candidate_only",
                reason="missing_served_sha_probe",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
                verdict="PASS",
            )

        swap_comparison = eval_payload.get("swap_comparison")
        # An evaluation cannot opt automatic promotion into legacy or manual mode.
        policy = eval_payload.get("swap_policy")
        authorization = eval_payload.get("swap_authorization")
        minimum = SwapPolicy(policy_digest=plan.policy_digest, min_samples=impact_policy.min_samples)
        swap_kwargs: dict[str, Any] = {
            "swap_mode": SwapMode.POLICY_GATED,
            "policy": policy,
            "authorization": authorization,
            "confirmed": True,
            "served_sha256_fn": exec_hooks.served_sha256_fn,
            "candidate_artifact_ref": run_record["candidate_artifact_ref"],
            "comparison": swap_comparison if isinstance(swap_comparison, Mapping) else None,
            "release_artifact_sha256": release_sha or candidate_sha,
        }
        for payload_key, swap_key in (
            ("verification_scope", "verification_scope"),
            ("artifact_paths", "artifact_paths"),
            ("artifact_hashes", "artifact_hashes"),
            ("evidence_paths", "evidence_paths"),
            ("evidence_hashes", "evidence_hashes"),
            ("baseline_artifact_path", "baseline_artifact_path"),
            ("candidate_artifact_path", "candidate_artifact_path"),
            ("adapter_artifact_path", "adapter_artifact_path"),
            ("adapter_sha256", "adapter_sha256"),
            ("candidate_model_id", "candidate_model_id"),
        ):
            if eval_payload.get(payload_key) is not None:
                swap_kwargs[swap_key] = eval_payload[payload_key]

        controller = ModelSwapController(
            request.api_model_id,
            request.active_sha256,
            active_artifact_ref=request.active_artifact_ref,
        )
        try:
            if (
                not isinstance(policy, SwapPolicy)
                or policy.policy_digest != minimum.policy_digest
                or not policy.require_verification_scope
                or not policy.require_live_eval
                or not policy.require_holdout_isolated
                or policy.min_samples < minimum.min_samples
                or not minimum.required_permissions <= policy.required_permissions
                or not minimum.forbidden_methods <= policy.forbidden_methods
                or not policy.allowed_roles <= minimum.allowed_roles
                or not policy.allowed_score_sources <= minimum.allowed_score_sources
            ):
                raise StudioError("DF618", "AutoForge requires a matching, strict swap policy")
            if not isinstance(authorization, SwapAuthorization):
                raise StudioError("DF618", "AutoForge requires explicit swap authorization")
            receipt = controller.swap(candidate_sha, **swap_kwargs)
        except StudioError as exc:
            error_details: dict[str, Any] = {"error": exc.message}
            reason_code = getattr(exc, "reason_code", None)
            if reason_code is not None:
                error_details["error_code"] = str(reason_code)
            stage_results.append(
                self._stage_entry("gated_swap", "blocked", reason="swap_rejected", details=error_details)
            )
            return self._finalize_run(
                run_record,
                outcome="blocked",
                reason="swap_rejected",
                intent_key=resolved_intent_key,
                project_id=request.project_id,
                checkpoint_path=run_record["checkpoint_path"],
                verdict="PASS",
            )

        run_record["swap_receipt"] = receipt
        run_record["active_sha256"] = receipt["active_sha256"]
        run_record["promoted"] = True
        run_record["serving_model_untouched"] = False
        stage_results.append(
            self._stage_entry("gated_swap", "completed", details={"receipt": receipt})
        )
        return self._finalize_run(
            run_record,
            outcome="promoted",
            reason=None,
            intent_key=resolved_intent_key,
            project_id=request.project_id,
            checkpoint_path=run_record["checkpoint_path"],
            verdict="PASS",
        )
