"""DF-116 Weight Surgery & Merge Stack backend core.

Composes the existing small-matrix surgery primitives from ``lora_surgery`` and
``spectral_surgery`` under ``surgery_policy`` fail-closed tensor rules, with
immutable pre-edit SHA-256 snapshots and fail-closed GGUF export gating.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from dataforge_workbench.security.paths import reject_link_ancestors

from .lora_surgery import (
    _jacobi_svd,
    _matrix,
    dare_rescale_matrix,
    iso_c_merge_lora_layer,
    ties_merge_matrices,
    tsv_merge_lora_layer,
)
from .models import StudioError, atomic_write_text, utc_now_iso
from .spectral_surgery import laser_rank_reduce_matrix
from .surgery_policy import SurgeryCheckResult, check_tensor_surgery_allowed

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback uses per-path thread lock
    _fcntl = None

MERGE_STACK_SCHEMA = "dataforge.merge_stack.v1"
_MAX_LORA_FACTOR_RANK = 64
_MAX_JACOBI_WORK = 128**3
_STACK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SNAPSHOT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_STACKS_REL_DIR = Path(".dataforge") / "merge_stacks"

_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.Lock] = {}

Matrix = list[list[float]]


class MergeMethod(StrEnum):
    """Supported surgery/merge operations in an ordered stack."""

    TSV_M = "tsv_m"
    ISO_C = "iso_c"
    TIES = "ties"
    DARE = "dare"
    LASER = "laser"


class ForgeImpactVerdict(StrEnum):
    """Forge Impact evaluation verdict controlling GGUF export gating."""

    PASS = "PASS"
    FAIL = "FAIL"
    STALE = "STALE"
    INCONCLUSIVE = "INCONCLUSIVE"
    MISSING = "MISSING"


def _validate_id(value: str, pattern: re.Pattern[str], label: str) -> str:
    clean = value.strip() if isinstance(value, str) else ""
    if not pattern.fullmatch(clean) or ".." in clean:
        raise StudioError("DF116_INVALID_ID", f"Invalid {label}: {value!r}")
    return clean


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _copy_matrix(matrix: Sequence[Sequence[float]]) -> Matrix:
    return _matrix(matrix)


def _copy_matrices_map(matrices_by_tensor: Mapping[str, Sequence[Sequence[float]]]) -> dict[str, Matrix]:
    return {name: _copy_matrix(mat) for name, mat in sorted(matrices_by_tensor.items())}


def compute_matrices_digest(matrices_by_tensor: Mapping[str, Sequence[Sequence[float]]]) -> str:
    """Compute a deterministic SHA-256 hex digest over sorted tensor matrices."""
    normalized = {name: _copy_matrix(mat) for name, mat in sorted(matrices_by_tensor.items())}
    return _sha256_text(_canonical_json(normalized))


def _ensure_small_matrix(matrix: Matrix, tensor_name: str) -> None:
    m, n = len(matrix), len(matrix[0])
    width = min(m, n)
    if m * n * width > _MAX_JACOBI_WORK:
        raise ValueError(
            f"Tensor '{tensor_name}' shape ({m}, {n}) exceeds the small-matrix Jacobi work limit"
        )


def _frobenius_norm(matrix: Matrix) -> float:
    return math.sqrt(math.fsum(x * x for row in matrix for x in row))


def _matrix_diff_stats(before: Matrix, after: Matrix) -> tuple[float, float]:
    """Return (delta_frobenius_norm, max_abs_diff)."""
    if len(before) != len(after) or len(before[0]) != len(after[0]):
        raise ValueError("Before and after matrices must have identical shapes")
    sq_sum: list[float] = []
    max_abs = 0.0
    for row_a, row_b in zip(before, after, strict=True):
        for a, b in zip(row_a, row_b, strict=True):
            d = b - a
            sq_sum.append(d * d)
            max_abs = max(max_abs, abs(d))
    return math.sqrt(math.fsum(sq_sum)), max_abs


def _effective_rank(matrix: Matrix) -> float:
    """Entropy-based effective rank exp(-sum p_i ln p_i) from singular values."""
    m, n = len(matrix), len(matrix[0])
    width = min(m, n)
    if m * n * width > _MAX_JACOBI_WORK:
        raise ValueError("Matrix exceeds the small-matrix Jacobi work limit")
    scale = max(abs(x) for row in matrix for x in row)
    if scale == 0.0:
        return 0.0
    modes = _jacobi_svd([[x / scale for x in row] for row in matrix], 0.0)
    sigmas = [s for s, _, _ in modes if s > 0.0]
    if not sigmas:
        return 0.0
    total = math.fsum(sigmas)
    if total <= 0.0:
        return 0.0
    entropy = -math.fsum((s / total) * math.log(s / total) for s in sigmas)
    return float(math.exp(entropy))


def _factor_matrix_to_lora(matrix: Matrix) -> tuple[Matrix, Matrix]:
    """Factor a matrix into LoRA (B, A) with rank capped at 64 using Jacobi SVD."""
    m, n = len(matrix), len(matrix[0])
    scale = max(abs(x) for row in matrix for x in row)
    if scale == 0.0:
        return [[0.0] for _ in range(m)], [[0.0] * n]
    _ensure_small_matrix(matrix, "<factor>")
    modes = _jacobi_svd([[x / scale for x in row] for row in matrix], 0.0)[:_MAX_LORA_FACTOR_RANK]
    if not modes:
        return [[0.0] for _ in range(m)], [[0.0] * n]
    rank = len(modes)
    roots = [math.sqrt(s * scale) for s, _, _ in modes]
    b = [[modes[k][1][i] * roots[k] for k in range(rank)] for i in range(m)]
    a = [[roots[k] * modes[k][2][j] for j in range(n)] for k in range(rank)]
    return b, a


def _add_matrices(base: Matrix, delta: Matrix) -> Matrix:
    if len(base) != len(delta) or len(base[0]) != len(delta[0]):
        raise ValueError("Base matrix and delta shapes differ")
    return [
        [a + b for a, b in zip(row_a, row_b, strict=True)]
        for row_a, row_b in zip(base, delta, strict=True)
    ]


def _scale_matrix(matrix: Matrix, factor: float) -> Matrix:
    if not math.isfinite(factor):
        raise ValueError("Scale factor must be finite")
    return [[x * factor for x in row] for row in matrix]


def _compute_diff_metrics(tensor_name: str, before: Matrix, after: Matrix) -> TensorDiffMetrics:
    norm_before = _frobenius_norm(before)
    norm_after = _frobenius_norm(after)
    delta_norm, max_abs = _matrix_diff_stats(before, after)
    rel_change = (delta_norm / norm_before) if norm_before > 0.0 else (0.0 if delta_norm == 0.0 else math.inf)
    return TensorDiffMetrics(
        tensor_name=tensor_name,
        before_frobenius_norm=norm_before,
        after_frobenius_norm=norm_after,
        delta_frobenius_norm=delta_norm,
        relative_change=rel_change if math.isfinite(rel_change) else 0.0,
        effective_rank_before=_effective_rank(before),
        effective_rank_after=_effective_rank(after),
        max_abs_diff=max_abs,
    )


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


@dataclass(frozen=True)
class MergeStackStep:
    """Single configured surgery step in an ordered Merge Stack."""

    step_id: str
    method: MergeMethod
    enabled: bool = True
    target_tensors: tuple[str, ...] = ()
    alpha: float = 1.0
    scale: float = 1.0
    k_per_task: int | None = None
    density: float = 0.5
    drop_rate: float = 0.5
    seed: int = 0
    keep_ratio: float = 0.8
    target_rank: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.step_id, str) or not self.step_id.strip():
            raise ValueError("step_id must be a non-empty string")
        object.__setattr__(self, "step_id", self.step_id.strip())
        object.__setattr__(self, "method", MergeMethod(self.method))
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        targets = tuple(t.strip() for t in self.target_tensors)
        object.__setattr__(self, "target_tensors", targets)
        alpha = _finite_number(self.alpha, "alpha")
        scale = _finite_number(self.scale, "scale")
        density = _finite_number(self.density, "density")
        drop_rate = _finite_number(self.drop_rate, "drop_rate")
        keep_ratio = _finite_number(self.keep_ratio, "keep_ratio")
        if not 0.0 <= density <= 1.0:
            raise ValueError("density must be in [0, 1]")
        if not 0.0 <= drop_rate < 1.0:
            raise ValueError("drop_rate must be in [0, 1)")
        if not 0.0 <= keep_ratio <= 1.0:
            raise ValueError("keep_ratio must be in [0, 1]")
        if self.k_per_task is not None and (type(self.k_per_task) is not int or self.k_per_task < 1):
            raise ValueError("k_per_task must be a positive integer")
        if self.target_rank is not None and (type(self.target_rank) is not int or self.target_rank < 0):
            raise ValueError("target_rank must be a nonnegative integer")
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "density", density)
        object.__setattr__(self, "drop_rate", drop_rate)
        object.__setattr__(self, "keep_ratio", keep_ratio)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "method": self.method.value,
            "enabled": self.enabled,
            "target_tensors": list(self.target_tensors),
            "alpha": self.alpha,
            "scale": self.scale,
            "k_per_task": self.k_per_task,
            "density": self.density,
            "drop_rate": self.drop_rate,
            "seed": self.seed,
            "keep_ratio": self.keep_ratio,
            "target_rank": self.target_rank,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MergeStackStep:
        return cls(
            step_id=str(raw["step_id"]),
            method=MergeMethod(str(raw["method"])),
            enabled=bool(raw.get("enabled", True)),
            target_tensors=tuple(str(t) for t in raw.get("target_tensors", ())),
            alpha=float(raw.get("alpha", 1.0)),
            scale=float(raw.get("scale", 1.0)),
            k_per_task=raw.get("k_per_task"),
            density=float(raw.get("density", 0.5)),
            drop_rate=float(raw.get("drop_rate", 0.5)),
            seed=int(raw.get("seed", 0)),
            keep_ratio=float(raw.get("keep_ratio", 0.8)),
            target_rank=raw.get("target_rank"),
        )


@dataclass(frozen=True)
class TensorDiffMetrics:
    """Norm and effective-rank diff metrics for a single tensor."""

    tensor_name: str
    before_frobenius_norm: float
    after_frobenius_norm: float
    delta_frobenius_norm: float
    relative_change: float
    effective_rank_before: float
    effective_rank_after: float
    max_abs_diff: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensor_name": self.tensor_name,
            "before_frobenius_norm": self.before_frobenius_norm,
            "after_frobenius_norm": self.after_frobenius_norm,
            "delta_frobenius_norm": self.delta_frobenius_norm,
            "relative_change": self.relative_change,
            "effective_rank_before": self.effective_rank_before,
            "effective_rank_after": self.effective_rank_after,
            "max_abs_diff": self.max_abs_diff,
        }


@dataclass(frozen=True)
class StepPreviewResult:
    """Dry-run outcome for one step in a merge stack."""

    step_id: str
    method: MergeMethod
    enabled: bool
    applied_tensors: tuple[str, ...]
    blocked_tensors: tuple[SurgeryCheckResult, ...]
    tensor_diffs: tuple[TensorDiffMetrics, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "method": self.method.value,
            "enabled": self.enabled,
            "applied_tensors": list(self.applied_tensors),
            "blocked_tensors": [item.to_dict() for item in self.blocked_tensors],
            "tensor_diffs": [item.to_dict() for item in self.tensor_diffs],
        }


@dataclass(frozen=True)
class MergeStackPreview:
    """Complete dry-run diff preview report for a merge stack."""

    schema: str
    family: str
    steps: tuple[StepPreviewResult, ...]
    cumulative_diffs: tuple[TensorDiffMetrics, ...]
    blocked_tensors: tuple[SurgeryCheckResult, ...]
    before_digest: str
    after_digest: str
    resulting_matrices: dict[str, Matrix] = field(repr=False)

    def to_dict(self, *, include_matrices: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": self.schema,
            "family": self.family,
            "steps": [step.to_dict() for step in self.steps],
            "cumulative_diffs": [diff.to_dict() for diff in self.cumulative_diffs],
            "blocked_tensors": [item.to_dict() for item in self.blocked_tensors],
            "before_digest": self.before_digest,
            "after_digest": self.after_digest,
            "has_policy_blocks": bool(self.blocked_tensors),
        }
        if include_matrices:
            payload["resulting_matrices"] = {
                name: [list(row) for row in mat] for name, mat in sorted(self.resulting_matrices.items())
            }
        return payload

    def to_json(self, *, indent: int | None = None, include_matrices: bool = False) -> str:
        return json.dumps(
            self.to_dict(include_matrices=include_matrices),
            sort_keys=True,
            indent=indent,
            allow_nan=False,
        )


@dataclass(frozen=True)
class MergeStackPlan:
    """Persisted ordered merge stack configuration."""

    stack_id: str
    family: str = "llm"
    steps: tuple[MergeStackStep, ...] = ()
    label: str = ""
    allow_unsafe_override: bool = False

    def __post_init__(self) -> None:
        clean_id = _validate_id(self.stack_id, _STACK_ID_RE, "stack_id")
        object.__setattr__(self, "stack_id", clean_id)
        if not isinstance(self.family, str) or not self.family.strip():
            raise ValueError("family must be a non-empty string")
        object.__setattr__(self, "family", self.family.strip())
        if type(self.allow_unsafe_override) is not bool:
            raise ValueError("allow_unsafe_override must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        return {
            "stack_id": self.stack_id,
            "family": self.family,
            "label": self.label,
            "allow_unsafe_override": self.allow_unsafe_override,
            "steps": [step.to_dict() for step in self.steps],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MergeStackPlan:
        return cls(
            stack_id=str(raw["stack_id"]),
            family=str(raw.get("family", "llm")),
            label=str(raw.get("label", "")),
            allow_unsafe_override=bool(raw.get("allow_unsafe_override", False)),
            steps=tuple(MergeStackStep.from_dict(item) for item in raw.get("steps", ())),
        )


@dataclass(frozen=True)
class StackSnapshot:
    """Immutable pre-edit snapshot record with SHA-256 content parity digest."""

    snapshot_id: str
    stack_id: str
    created_at: str
    actor: str
    content_digest: str
    plan_digest: str
    tensor_names: tuple[str, ...]
    snapshot_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "stack_id": self.stack_id,
            "created_at": self.created_at,
            "actor": self.actor,
            "content_digest": self.content_digest,
            "plan_digest": self.plan_digest,
            "tensor_names": list(self.tensor_names),
            "snapshot_path": self.snapshot_path,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> StackSnapshot:
        return cls(
            snapshot_id=str(raw["snapshot_id"]),
            stack_id=str(raw["stack_id"]),
            created_at=str(raw["created_at"]),
            actor=str(raw.get("actor", "human")),
            content_digest=str(raw["content_digest"]),
            plan_digest=str(raw.get("plan_digest", "")),
            tensor_names=tuple(str(name) for name in raw.get("tensor_names", ())),
            snapshot_path=str(raw.get("snapshot_path", "")),
        )


@dataclass(frozen=True)
class ExportDecision:
    """Fail-closed decision for exporting a merge stack result to GGUF."""

    allowed: bool
    stack_id: str
    reason_code: str
    reason: str
    impact_verdict: ForgeImpactVerdict
    current_digest: str
    evaluated_digest: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "stack_id": self.stack_id,
            "reason_code": self.reason_code,
            "reason": self.reason,
            "impact_verdict": self.impact_verdict.value,
            "current_digest": self.current_digest,
            "evaluated_digest": self.evaluated_digest,
        }


@dataclass(frozen=True)
class ApplyMergeStackResult:
    """Outcome of applying a merge stack with pre-edit immutable snapshot."""

    stack_id: str
    snapshot: StackSnapshot
    preview: MergeStackPreview
    current_digest: str
    state_path: str
    export_gate: ExportDecision

    def to_dict(self) -> dict[str, Any]:
        return {
            "stack_id": self.stack_id,
            "snapshot": self.snapshot.to_dict(),
            "preview": self.preview.to_dict(),
            "current_digest": self.current_digest,
            "state_path": self.state_path,
            "export_gate": self.export_gate.to_dict(),
        }


@dataclass(frozen=True)
class UndoMergeStackResult:
    """Outcome of restoring a stack to a verified pre-edit snapshot."""

    stack_id: str
    snapshot: StackSnapshot
    restored_digest: str
    verified: bool
    state_path: str
    restored_matrices: dict[str, Matrix] = field(repr=False)

    def to_dict(self, *, include_matrices: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "stack_id": self.stack_id,
            "snapshot": self.snapshot.to_dict(),
            "restored_digest": self.restored_digest,
            "verified": self.verified,
            "state_path": self.state_path,
        }
        if include_matrices:
            payload["restored_matrices"] = {
                name: [list(row) for row in mat] for name, mat in sorted(self.restored_matrices.items())
            }
        return payload


def _policy_operation_for_method(method: MergeMethod) -> str:
    return "laser" if method == MergeMethod.LASER else "merge"


def _apply_step_to_matrix(
    step: MergeStackStep,
    current: Matrix,
    *,
    task_deltas: Sequence[Sequence[Sequence[float]]] | None = None,
) -> Matrix:
    """Execute one surgery step by delegating to existing repo primitives."""
    has_deltas = bool(task_deltas)
    source_matrices: list[Matrix] = [_copy_matrix(m) for m in task_deltas] if has_deltas and task_deltas else [current]

    if step.method == MergeMethod.LASER:
        reduced = laser_rank_reduce_matrix(
            current,
            keep_ratio=step.keep_ratio,
            max_rank=step.target_rank,
        )
        factor = step.alpha * step.scale
        return reduced if factor == 1.0 else _scale_matrix(reduced, factor)

    if step.method in (MergeMethod.ISO_C, MergeMethod.TSV_M):
        b_list: list[Matrix] = []
        a_list: list[Matrix] = []
        for mat in source_matrices:
            b, a = _factor_matrix_to_lora(mat)
            b_list.append(b)
            a_list.append(a)
        scales = [step.scale] * len(source_matrices)
        if step.method == MergeMethod.ISO_C:
            merged = iso_c_merge_lora_layer(b_list, a_list, scales, alpha=step.alpha)
        else:
            merged = tsv_merge_lora_layer(
                b_list,
                a_list,
                scales,
                k_per_task=step.k_per_task,
                alpha=step.alpha,
            )
        return _add_matrices(current, merged) if has_deltas else merged

    if step.method == MergeMethod.TIES:
        weights = [step.scale] * len(source_matrices)
        merged = ties_merge_matrices(source_matrices, density=step.density, weights=weights)
        if step.alpha != 1.0:
            merged = _scale_matrix(merged, step.alpha)
        return _add_matrices(current, merged) if has_deltas else merged

    if step.method == MergeMethod.DARE:
        accum: Matrix | None = None
        for idx, mat in enumerate(source_matrices):
            masked = dare_rescale_matrix(mat, drop_rate=step.drop_rate, seed=step.seed + idx)
            accum = masked if accum is None else _add_matrices(accum, masked)
        assert accum is not None
        factor = step.alpha * step.scale
        if factor != 1.0:
            accum = _scale_matrix(accum, factor)
        return _add_matrices(current, accum) if has_deltas else accum

    raise ValueError(f"Unsupported merge method: {step.method}")


def preview_merge_stack(
    steps: Sequence[MergeStackStep],
    matrices_by_tensor: Mapping[str, Sequence[Sequence[float]]],
    *,
    family: str = "llm",
    task_deltas_by_tensor: Mapping[str, Sequence[Sequence[Sequence[float]]]] | None = None,
    allow_unsafe_override: bool = False,
) -> MergeStackPreview:
    """Compute a non-mutating dry-run diff norm/rank preview for a merge stack."""
    initial = _copy_matrices_map(matrices_by_tensor)
    working = {name: [list(row) for row in mat] for name, mat in initial.items()}
    before_digest = compute_matrices_digest(initial)

    step_previews: list[StepPreviewResult] = []
    all_blocked: list[SurgeryCheckResult] = []
    seen_blocked_keys: set[tuple[str, str]] = set()

    for step in steps:
        candidates = list(step.target_tensors) if step.target_tensors else sorted(working.keys())
        op = _policy_operation_for_method(step.method)
        step_blocked: list[SurgeryCheckResult] = []
        applied_names: list[str] = []
        step_diffs: list[TensorDiffMetrics] = []

        if not step.enabled:
            step_previews.append(
                StepPreviewResult(
                    step_id=step.step_id,
                    method=step.method,
                    enabled=False,
                    applied_tensors=(),
                    blocked_tensors=(),
                    tensor_diffs=(),
                )
            )
            continue

        for tensor_name in candidates:
            decision = check_tensor_surgery_allowed(
                tensor_name,
                model_family=family,
                operation=op,
                allow_unsafe_override=allow_unsafe_override,
            )
            if not decision.allowed:
                step_blocked.append(decision)
                key = (step.step_id, decision.tensor_name)
                if key not in seen_blocked_keys:
                    seen_blocked_keys.add(key)
                    all_blocked.append(decision)
                continue

            if tensor_name not in working:
                continue

            before_mat = working[tensor_name]
            deltas = task_deltas_by_tensor.get(tensor_name) if task_deltas_by_tensor else None
            after_mat = _apply_step_to_matrix(step, before_mat, task_deltas=deltas)
            step_diffs.append(_compute_diff_metrics(tensor_name, before_mat, after_mat))
            working[tensor_name] = after_mat
            applied_names.append(tensor_name)

        step_previews.append(
            StepPreviewResult(
                step_id=step.step_id,
                method=step.method,
                enabled=True,
                applied_tensors=tuple(applied_names),
                blocked_tensors=tuple(step_blocked),
                tensor_diffs=tuple(step_diffs),
            )
        )

    cumulative_diffs = tuple(
        _compute_diff_metrics(name, initial[name], working[name]) for name in sorted(initial)
    )
    after_digest = compute_matrices_digest(working)

    return MergeStackPreview(
        schema=MERGE_STACK_SCHEMA,
        family=family,
        steps=tuple(step_previews),
        cumulative_diffs=cumulative_diffs,
        blocked_tensors=tuple(all_blocked),
        before_digest=before_digest,
        after_digest=after_digest,
        resulting_matrices=working,
    )


def _stack_dir(workspace: str | Path, stack_id: str) -> Path:
    clean_id = _validate_id(stack_id, _STACK_ID_RE, "stack_id")
    root = Path(workspace).resolve()
    target = (root / _STACKS_REL_DIR / clean_id).resolve()
    if not target.is_relative_to(root):
        raise StudioError("DF116_PATH_ESCAPE", f"Stack path escapes workspace: {stack_id!r}")
    return target


@contextlib.contextmanager
def _stack_lock(stack_dir: Path) -> Iterator[None]:
    stack_dir.mkdir(parents=True, exist_ok=True)
    reject_link_ancestors(stack_dir)
    resolved = stack_dir.resolve()
    with _PATH_LOCKS_GUARD:
        tlock = _PATH_LOCKS.setdefault(resolved, threading.Lock())
    with tlock:
        if _fcntl is None:  # pragma: no cover - Windows fallback
            yield
            return
        lock_path = resolved / ".lock"
        with lock_path.open("a+", encoding="utf-8") as handle:
            _fcntl.flock(handle.fileno(), _fcntl.LOCK_EX)
            try:
                yield
            finally:
                _fcntl.flock(handle.fileno(), _fcntl.LOCK_UN)


def _read_json_file(path: Path) -> dict[str, Any]:
    try:
        reject_link_ancestors(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise StudioError("DF116_STORAGE_ERROR", f"Failed to read {path.name}: {exc}") from exc
    if not isinstance(raw, dict):
        raise StudioError("DF116_STORAGE_ERROR", f"Expected JSON object in {path.name}")
    return raw


def _read_history(history_path: Path) -> list[dict[str, Any]]:
    if not history_path.exists():
        return []
    raw = _read_json_file(history_path)
    items = raw.get("snapshots")
    if not isinstance(items, list):
        raise StudioError("DF116_STORAGE_ERROR", "Corrupt merge stack snapshot history")
    return [dict(item) for item in items if isinstance(item, Mapping)]


def apply_merge_stack(
    workspace: str | Path,
    stack_id: str,
    plan: MergeStackPlan,
    matrices_by_tensor: Mapping[str, Sequence[Sequence[float]]],
    *,
    actor: str = "human",
    task_deltas_by_tensor: Mapping[str, Sequence[Sequence[Sequence[float]]]] | None = None,
) -> ApplyMergeStackResult:
    """Persist an immutable pre-edit SHA-256 snapshot and apply the merge stack atomically."""
    clean_id = _validate_id(stack_id, _STACK_ID_RE, "stack_id")
    if plan.stack_id != clean_id:
        raise StudioError(
            "DF116_STACK_ID_MISMATCH",
            f"Plan stack_id {plan.stack_id!r} does not match stack_id {clean_id!r}",
        )
    if not isinstance(actor, str) or not actor.strip():
        raise StudioError("DF116_INVALID_ACTOR", "actor must be a non-empty string")

    initial = _copy_matrices_map(matrices_by_tensor)
    preview = preview_merge_stack(
        plan.steps,
        initial,
        family=plan.family,
        task_deltas_by_tensor=task_deltas_by_tensor,
        allow_unsafe_override=plan.allow_unsafe_override,
    )
    if preview.blocked_tensors:
        blocked_names = ", ".join(sorted({b.tensor_name for b in preview.blocked_tensors}))
        raise StudioError(
            "DF116_POLICY_BLOCKED",
            f"Merge stack '{clean_id}' blocked fail-closed on protected tensor(s): {blocked_names}",
        )

    stack_dir = _stack_dir(workspace, clean_id)
    snapshots_dir = stack_dir / "snapshots"
    state_path = stack_dir / "state.json"
    history_path = stack_dir / "history.json"
    plan_digest = _sha256_text(_canonical_json(plan.to_dict()))
    created_at = utc_now_iso()
    snapshot_id = f"snap-{preview.before_digest[:12]}-{uuid.uuid4().hex[:8]}"
    snapshot_file = snapshots_dir / f"{snapshot_id}.json"

    snapshot = StackSnapshot(
        snapshot_id=snapshot_id,
        stack_id=clean_id,
        created_at=created_at,
        actor=actor.strip(),
        content_digest=preview.before_digest,
        plan_digest=plan_digest,
        tensor_names=tuple(sorted(initial.keys())),
        snapshot_path=str(snapshot_file),
    )

    with _stack_lock(stack_dir):
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        reject_link_ancestors(snapshots_dir)
        if snapshot_file.exists():
            raise StudioError("DF116_SNAPSHOT_EXISTS", f"Snapshot already exists: {snapshot_id}")

        snapshot_payload = {
            **snapshot.to_dict(),
            "schema": MERGE_STACK_SCHEMA,
            "matrices_by_tensor": initial,
        }
        atomic_write_text(snapshot_file, _canonical_json(snapshot_payload) + "\n")

        history = _read_history(history_path)
        history.append(snapshot.to_dict())
        atomic_write_text(history_path, _canonical_json({"stack_id": clean_id, "snapshots": history}) + "\n")

        state_payload = {
            "schema": MERGE_STACK_SCHEMA,
            "stack_id": clean_id,
            "family": plan.family,
            "current_digest": preview.after_digest,
            "plan": plan.to_dict(),
            "latest_snapshot_id": snapshot.snapshot_id,
            "updated_at": created_at,
            "actor": snapshot.actor,
            "matrices_by_tensor": preview.resulting_matrices,
        }
        atomic_write_text(state_path, _canonical_json(state_payload) + "\n")

    export_gate = evaluate_export_gate(
        clean_id,
        preview.after_digest,
        impact_verdict=ForgeImpactVerdict.MISSING,
        evaluated_digest=None,
    )
    return ApplyMergeStackResult(
        stack_id=clean_id,
        snapshot=snapshot,
        preview=preview,
        current_digest=preview.after_digest,
        state_path=str(state_path),
        export_gate=export_gate,
    )


def list_stack_snapshots(workspace: str | Path, stack_id: str) -> tuple[StackSnapshot, ...]:
    """List immutable pre-edit snapshots recorded for a merge stack."""
    stack_dir = _stack_dir(workspace, stack_id)
    history_path = stack_dir / "history.json"
    if not history_path.exists():
        return ()
    with _stack_lock(stack_dir):
        items = _read_history(history_path)
    return tuple(StackSnapshot.from_dict(item) for item in items)


def undo_merge_stack(
    workspace: str | Path,
    stack_id: str,
    snapshot_id: str,
) -> UndoMergeStackResult:
    """Restore exact pre-edit matrices from an immutable snapshot and verify SHA-256 parity."""
    clean_stack_id = _validate_id(stack_id, _STACK_ID_RE, "stack_id")
    clean_snapshot_id = _validate_id(snapshot_id, _SNAPSHOT_ID_RE, "snapshot_id")
    stack_dir = _stack_dir(workspace, clean_stack_id)
    snapshot_file = stack_dir / "snapshots" / f"{clean_snapshot_id}.json"
    state_path = stack_dir / "state.json"

    with _stack_lock(stack_dir):
        if not snapshot_file.exists():
            raise StudioError(
                "DF116_SNAPSHOT_NOT_FOUND",
                f"Snapshot {clean_snapshot_id!r} not found for stack {clean_stack_id!r}",
            )
        raw = _read_json_file(snapshot_file)
        if raw.get("stack_id") != clean_stack_id or raw.get("snapshot_id") != clean_snapshot_id:
            raise StudioError("DF116_SNAPSHOT_MISMATCH", "Snapshot identity mismatch")
        raw_matrices = raw.get("matrices_by_tensor")
        if not isinstance(raw_matrices, Mapping):
            raise StudioError("DF116_STORAGE_ERROR", "Snapshot missing matrices_by_tensor")

        restored = _copy_matrices_map(raw_matrices)
        actual_digest = compute_matrices_digest(restored)
        expected_digest = str(raw.get("content_digest") or "")
        if not expected_digest or actual_digest != expected_digest:
            raise StudioError(
                "DF116_DIGEST_MISMATCH",
                f"Snapshot {clean_snapshot_id!r} failed SHA-256 parity verification",
            )

        snapshot = StackSnapshot.from_dict(raw)
        existing_state = _read_json_file(state_path) if state_path.exists() else {}
        restored_state = {
            "schema": MERGE_STACK_SCHEMA,
            "stack_id": clean_stack_id,
            "family": existing_state.get("family", "llm"),
            "current_digest": actual_digest,
            "plan": existing_state.get("plan"),
            "latest_snapshot_id": clean_snapshot_id,
            "restored_from_snapshot_id": clean_snapshot_id,
            "updated_at": utc_now_iso(),
            "actor": snapshot.actor,
            "matrices_by_tensor": restored,
        }
        atomic_write_text(state_path, _canonical_json(restored_state) + "\n")

    return UndoMergeStackResult(
        stack_id=clean_stack_id,
        snapshot=snapshot,
        restored_digest=actual_digest,
        verified=True,
        state_path=str(state_path),
        restored_matrices=restored,
    )


def evaluate_export_gate(
    stack_id: str,
    current_digest: str,
    *,
    impact_verdict: ForgeImpactVerdict | str | None,
    evaluated_digest: str | None,
) -> ExportDecision:
    """Enforce fail-closed GGUF export gating based on Forge Impact verdict and digest parity."""
    clean_stack_id = stack_id.strip() if isinstance(stack_id, str) else ""
    clean_current = current_digest.strip() if isinstance(current_digest, str) else ""
    clean_eval = evaluated_digest.strip() if isinstance(evaluated_digest, str) and evaluated_digest.strip() else None

    if impact_verdict is None:
        verdict = ForgeImpactVerdict.MISSING
    else:
        try:
            verdict = ForgeImpactVerdict(impact_verdict)
        except ValueError:
            return ExportDecision(
                allowed=False,
                stack_id=clean_stack_id,
                reason_code="IMPACT_INVALID",
                reason=f"Unrecognized Forge Impact verdict: {impact_verdict!r}",
                impact_verdict=ForgeImpactVerdict.MISSING,
                current_digest=clean_current,
                evaluated_digest=clean_eval,
            )

    if not clean_current:
        return ExportDecision(
            allowed=False,
            stack_id=clean_stack_id,
            reason_code="CURRENT_DIGEST_MISSING",
            reason="Current stack digest is empty; export rejected fail-closed",
            impact_verdict=verdict,
            current_digest=clean_current,
            evaluated_digest=clean_eval,
        )

    if verdict != ForgeImpactVerdict.PASS:
        return ExportDecision(
            allowed=False,
            stack_id=clean_stack_id,
            reason_code=f"IMPACT_{verdict.value}",
            reason=f"Forge Impact verdict is {verdict.value}; only PASS permits GGUF export",
            impact_verdict=verdict,
            current_digest=clean_current,
            evaluated_digest=clean_eval,
        )

    if clean_eval is None:
        return ExportDecision(
            allowed=False,
            stack_id=clean_stack_id,
            reason_code="EVALUATED_DIGEST_MISSING",
            reason="Evaluated digest is missing; cannot verify verdict applies to current stack",
            impact_verdict=verdict,
            current_digest=clean_current,
            evaluated_digest=clean_eval,
        )

    if clean_eval != clean_current:
        return ExportDecision(
            allowed=False,
            stack_id=clean_stack_id,
            reason_code="DIGEST_MISMATCH",
            reason="Evaluated digest does not match current stack digest; re-run Forge Impact",
            impact_verdict=verdict,
            current_digest=clean_current,
            evaluated_digest=clean_eval,
        )

    return ExportDecision(
        allowed=True,
        stack_id=clean_stack_id,
        reason_code="EXPORT_ALLOWED",
        reason="Forge Impact PASS verified against current stack digest",
        impact_verdict=verdict,
        current_digest=clean_current,
        evaluated_digest=clean_eval,
    )
