"""Deterministic pure-stdlib multi-worker dispatch & fault-recovery coordinator.

Scope notice: This module implements an in-process coordination protocol and
simulation engine (``transport_mode="in_process_simulation"``). It enforces
resource-aware leasing, monotonic per-task fencing tokens, idempotent
exactly-once logical result commits, and atomic JSON ledger persistence. It
does not implement networked multi-machine transport or GPU benchmarks.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

LEDGER_SCHEMA_VERSION = "dataforge.distributed_coordinator.v1"
TRANSPORT_MODE_SIMULATION = "in_process_simulation"

DEFAULT_LEASE_TTL_SECONDS = 30.0
DEFAULT_WORKER_SUSPECT_AFTER_SECONDS = 15.0
DEFAULT_WORKER_OFFLINE_AFTER_SECONDS = 60.0
DEFAULT_MAX_ATTEMPTS = 3

WorkerStatus = Literal["ONLINE", "SUSPECT", "OFFLINE"]
TaskState = Literal["PENDING", "LEASED", "COMPLETED", "FAILED", "DEAD_LETTER"]

VALID_WORKER_STATUSES: frozenset[str] = frozenset({"ONLINE", "SUSPECT", "OFFLINE"})
VALID_TASK_STATES: frozenset[str] = frozenset(
    {"PENDING", "LEASED", "COMPLETED", "FAILED", "DEAD_LETTER"}
)


class CoordinatorError(Exception):
    """Base error for distributed coordinator protocol violations."""


class CoordinatorValidationError(CoordinatorError, ValueError):
    """Raised when inputs, invariants, or persisted ledger data are invalid."""


class WorkerNotFoundError(CoordinatorError, KeyError):
    """Raised when an operation references an unregistered worker."""


class TaskNotFoundError(CoordinatorError, KeyError):
    """Raised when an operation references an unknown task."""


class StaleLeaseError(CoordinatorError):
    """Raised when a worker presents a missing, expired, or superseded lease/token."""


class ConflictingResultError(CoordinatorError):
    """Raised when an idempotency key is re-committed with a different result digest."""


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise CoordinatorValidationError(f"Value is not valid finite JSON: {exc}") from exc


def compute_payload_digest(payload: Mapping[str, Any] | str | bytes) -> str:
    """Compute a deterministic ``sha256:<hex>`` digest for a JSON mapping, string, or bytes."""
    if isinstance(payload, Mapping):
        raw = _canonical_json_bytes(dict(payload))
    elif isinstance(payload, str):
        raw = payload.encode("utf-8")
    elif isinstance(payload, bytes):
        raw = payload
    else:
        raise CoordinatorValidationError(
            f"Payload must be a mapping, str, or bytes; got {type(payload).__name__}"
        )
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def _validate_non_empty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CoordinatorValidationError(f"{name} must be a non-empty string")
    return value.strip()


def _validate_non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CoordinatorValidationError(f"{name} must be a non-negative integer")
    return value


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CoordinatorValidationError(f"{name} must be a positive integer")
    return value


def _validate_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CoordinatorValidationError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise CoordinatorValidationError(f"{name} must be finite")
    return result


def _validate_positive_float(name: str, value: Any) -> float:
    result = _validate_finite_float(name, value)
    if result <= 0.0:
        raise CoordinatorValidationError(f"{name} must be > 0")
    return result


def _normalize_capabilities(capabilities: Iterable[str]) -> tuple[str, ...]:
    if isinstance(capabilities, (str, bytes)):
        raise CoordinatorValidationError("capabilities must be an iterable of strings, not a string")
    normalized: set[str] = set()
    for item in capabilities:
        normalized.add(_validate_non_empty_str("capability", item))
    return tuple(sorted(normalized))


def _clone_json_mapping(name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise CoordinatorValidationError(f"{name} must be a JSON object mapping")
    raw = _canonical_json_bytes(dict(payload))
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise CoordinatorValidationError(f"{name} must serialize to a JSON object")
    return parsed


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> str:
    """Atomically write canonical JSON via sibling temp file, fsync, and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(
            dict(payload),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )
    digest = f"sha256:{hashlib.sha256(raw).hexdigest()}"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return digest


@dataclass(frozen=True)
class WorkerNode:
    """Immutable snapshot of a registered worker node and its VRAM accounting."""

    worker_id: str
    capabilities: tuple[str, ...]
    total_vram_mb: int
    used_vram_mb: int = 0
    max_concurrent_tasks: int = 1
    last_heartbeat_mono: float = 0.0
    status: WorkerStatus = "ONLINE"

    def __post_init__(self) -> None:
        object.__setattr__(self, "worker_id", _validate_non_empty_str("worker_id", self.worker_id))
        object.__setattr__(self, "capabilities", _normalize_capabilities(self.capabilities))
        total_vram = _validate_non_negative_int("total_vram_mb", self.total_vram_mb)
        used_vram = _validate_non_negative_int("used_vram_mb", self.used_vram_mb)
        if used_vram > total_vram:
            raise CoordinatorValidationError(
                f"Worker {self.worker_id!r} used_vram_mb ({used_vram}) exceeds total_vram_mb ({total_vram})"
            )
        object.__setattr__(self, "total_vram_mb", total_vram)
        object.__setattr__(self, "used_vram_mb", used_vram)
        object.__setattr__(
            self,
            "max_concurrent_tasks",
            _validate_positive_int("max_concurrent_tasks", self.max_concurrent_tasks),
        )
        object.__setattr__(
            self,
            "last_heartbeat_mono",
            _validate_finite_float("last_heartbeat_mono", self.last_heartbeat_mono),
        )
        if self.status not in VALID_WORKER_STATUSES:
            raise CoordinatorValidationError(f"Invalid worker status: {self.status!r}")

    @property
    def available_vram_mb(self) -> int:
        return self.total_vram_mb - self.used_vram_mb

    @property
    def vram_utilization(self) -> float:
        if self.total_vram_mb == 0:
            return 0.0
        return self.used_vram_mb / self.total_vram_mb

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "capabilities": list(self.capabilities),
            "total_vram_mb": self.total_vram_mb,
            "used_vram_mb": self.used_vram_mb,
            "max_concurrent_tasks": self.max_concurrent_tasks,
            "last_heartbeat_mono": self.last_heartbeat_mono,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorkerNode:
        if not isinstance(data, Mapping):
            raise CoordinatorValidationError("WorkerNode record must be a mapping")
        return cls(
            worker_id=data["worker_id"],
            capabilities=data.get("capabilities", ()),
            total_vram_mb=data["total_vram_mb"],
            used_vram_mb=data.get("used_vram_mb", 0),
            max_concurrent_tasks=data.get("max_concurrent_tasks", 1),
            last_heartbeat_mono=data.get("last_heartbeat_mono", 0.0),
            status=data.get("status", "ONLINE"),
        )


@dataclass(frozen=True)
class DistributedTask:
    """Immutable snapshot of a schedulable task and its state-machine metadata."""

    task_id: str
    payload_digest: str
    required_capabilities: tuple[str, ...]
    required_vram_mb: int
    idempotency_key: str
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    state: TaskState = "PENDING"
    attempts: int = 0
    fencing_token: int = 0
    last_error: str | None = None
    priority: int = 0
    enqueue_seq: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_id", _validate_non_empty_str("task_id", self.task_id))
        object.__setattr__(
            self, "payload_digest", _validate_non_empty_str("payload_digest", self.payload_digest)
        )
        object.__setattr__(
            self,
            "required_capabilities",
            _normalize_capabilities(self.required_capabilities),
        )
        object.__setattr__(
            self, "required_vram_mb", _validate_non_negative_int("required_vram_mb", self.required_vram_mb)
        )
        object.__setattr__(
            self, "idempotency_key", _validate_non_empty_str("idempotency_key", self.idempotency_key)
        )
        object.__setattr__(
            self, "max_attempts", _validate_positive_int("max_attempts", self.max_attempts)
        )
        if self.state not in VALID_TASK_STATES:
            raise CoordinatorValidationError(f"Invalid task state: {self.state!r}")
        object.__setattr__(self, "attempts", _validate_non_negative_int("attempts", self.attempts))
        object.__setattr__(
            self, "fencing_token", _validate_non_negative_int("fencing_token", self.fencing_token)
        )
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise CoordinatorValidationError("priority must be an integer")
        object.__setattr__(
            self, "enqueue_seq", _validate_non_negative_int("enqueue_seq", self.enqueue_seq)
        )
        if self.last_error is not None and not isinstance(self.last_error, str):
            raise CoordinatorValidationError("last_error must be a string or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "payload_digest": self.payload_digest,
            "required_capabilities": list(self.required_capabilities),
            "required_vram_mb": self.required_vram_mb,
            "idempotency_key": self.idempotency_key,
            "max_attempts": self.max_attempts,
            "state": self.state,
            "attempts": self.attempts,
            "fencing_token": self.fencing_token,
            "last_error": self.last_error,
            "priority": self.priority,
            "enqueue_seq": self.enqueue_seq,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DistributedTask:
        if not isinstance(data, Mapping):
            raise CoordinatorValidationError("DistributedTask record must be a mapping")
        return cls(
            task_id=data["task_id"],
            payload_digest=data["payload_digest"],
            required_capabilities=data.get("required_capabilities", ()),
            required_vram_mb=data.get("required_vram_mb", 0),
            idempotency_key=data["idempotency_key"],
            max_attempts=data.get("max_attempts", DEFAULT_MAX_ATTEMPTS),
            state=data.get("state", "PENDING"),
            attempts=data.get("attempts", 0),
            fencing_token=data.get("fencing_token", 0),
            last_error=data.get("last_error"),
            priority=data.get("priority", 0),
            enqueue_seq=data.get("enqueue_seq", 0),
        )


@dataclass(frozen=True)
class TaskLease:
    """Active time-bounded lease carrying a per-task monotonic fencing token."""

    task_id: str
    worker_id: str
    fencing_token: int
    attempt: int
    leased_at: float
    expires_at: float
    reserved_vram_mb: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_id", _validate_non_empty_str("task_id", self.task_id))
        object.__setattr__(self, "worker_id", _validate_non_empty_str("worker_id", self.worker_id))
        object.__setattr__(
            self, "fencing_token", _validate_positive_int("fencing_token", self.fencing_token)
        )
        object.__setattr__(self, "attempt", _validate_positive_int("attempt", self.attempt))
        leased_at = _validate_finite_float("leased_at", self.leased_at)
        expires_at = _validate_finite_float("expires_at", self.expires_at)
        if expires_at <= leased_at:
            raise CoordinatorValidationError("expires_at must be greater than leased_at")
        object.__setattr__(self, "leased_at", leased_at)
        object.__setattr__(self, "expires_at", expires_at)
        object.__setattr__(
            self,
            "reserved_vram_mb",
            _validate_non_negative_int("reserved_vram_mb", self.reserved_vram_mb),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "worker_id": self.worker_id,
            "fencing_token": self.fencing_token,
            "attempt": self.attempt,
            "leased_at": self.leased_at,
            "expires_at": self.expires_at,
            "reserved_vram_mb": self.reserved_vram_mb,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskLease:
        if not isinstance(data, Mapping):
            raise CoordinatorValidationError("TaskLease record must be a mapping")
        return cls(
            task_id=data["task_id"],
            worker_id=data["worker_id"],
            fencing_token=data["fencing_token"],
            attempt=data["attempt"],
            leased_at=data["leased_at"],
            expires_at=data["expires_at"],
            reserved_vram_mb=data.get("reserved_vram_mb", 0),
        )


@dataclass(frozen=True)
class TaskResult:
    """Committed logical task result indexed by both task_id and idempotency_key."""

    task_id: str
    idempotency_key: str
    worker_id: str
    fencing_token: int
    result_digest: str
    result_payload: dict[str, Any]
    committed_at: float
    duplicate_ignored: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_id", _validate_non_empty_str("task_id", self.task_id))
        object.__setattr__(
            self, "idempotency_key", _validate_non_empty_str("idempotency_key", self.idempotency_key)
        )
        object.__setattr__(self, "worker_id", _validate_non_empty_str("worker_id", self.worker_id))
        object.__setattr__(
            self, "fencing_token", _validate_positive_int("fencing_token", self.fencing_token)
        )
        object.__setattr__(
            self, "result_digest", _validate_non_empty_str("result_digest", self.result_digest)
        )
        object.__setattr__(
            self, "result_payload", _clone_json_mapping("result_payload", self.result_payload)
        )
        object.__setattr__(
            self, "committed_at", _validate_finite_float("committed_at", self.committed_at)
        )
        if not isinstance(self.duplicate_ignored, bool):
            raise CoordinatorValidationError("duplicate_ignored must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "idempotency_key": self.idempotency_key,
            "worker_id": self.worker_id,
            "fencing_token": self.fencing_token,
            "result_digest": self.result_digest,
            "result_payload": _clone_json_mapping("result_payload", self.result_payload),
            "committed_at": self.committed_at,
            "duplicate_ignored": self.duplicate_ignored,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskResult:
        if not isinstance(data, Mapping):
            raise CoordinatorValidationError("TaskResult record must be a mapping")
        return cls(
            task_id=data["task_id"],
            idempotency_key=data["idempotency_key"],
            worker_id=data["worker_id"],
            fencing_token=data["fencing_token"],
            result_digest=data["result_digest"],
            result_payload=data["result_payload"],
            committed_at=data["committed_at"],
            duplicate_ignored=bool(data.get("duplicate_ignored", False)),
        )


@dataclass(frozen=True)
class ReapReport:
    """Summary of leases expired, tasks transitioned, and workers marked unhealthy."""

    reaped_at: float
    expired_task_ids: tuple[str, ...]
    requeued_task_ids: tuple[str, ...]
    dead_letter_task_ids: tuple[str, ...]
    suspect_worker_ids: tuple[str, ...]
    offline_worker_ids: tuple[str, ...]
    released_vram_mb: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "reaped_at": self.reaped_at,
            "expired_task_ids": list(self.expired_task_ids),
            "requeued_task_ids": list(self.requeued_task_ids),
            "dead_letter_task_ids": list(self.dead_letter_task_ids),
            "suspect_worker_ids": list(self.suspect_worker_ids),
            "offline_worker_ids": list(self.offline_worker_ids),
            "released_vram_mb": self.released_vram_mb,
        }


@dataclass(frozen=True)
class WorkerResourceSnapshot:
    """Per-worker utilization snapshot included in ``ClusterResourceSnapshot``."""

    worker_id: str
    status: WorkerStatus
    capabilities: tuple[str, ...]
    total_vram_mb: int
    used_vram_mb: int
    available_vram_mb: int
    vram_utilization: float
    active_leases: int
    max_concurrent_tasks: int
    last_heartbeat_mono: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "status": self.status,
            "capabilities": list(self.capabilities),
            "total_vram_mb": self.total_vram_mb,
            "used_vram_mb": self.used_vram_mb,
            "available_vram_mb": self.available_vram_mb,
            "vram_utilization": self.vram_utilization,
            "active_leases": self.active_leases,
            "max_concurrent_tasks": self.max_concurrent_tasks,
            "last_heartbeat_mono": self.last_heartbeat_mono,
        }


@dataclass(frozen=True)
class ClusterResourceSnapshot:
    """Cluster-wide VRAM utilization, task lifecycle counts, and simulation mode."""

    snapshot_at: float
    transport_mode: str
    total_workers: int
    online_workers: int
    suspect_workers: int
    offline_workers: int
    total_vram_mb: int
    used_vram_mb: int
    available_vram_mb: int
    pending_tasks: int
    leased_tasks: int
    completed_tasks: int
    failed_tasks: int
    dead_letter_tasks: int
    committed_results: int
    workers: tuple[WorkerResourceSnapshot, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_at": self.snapshot_at,
            "transport_mode": self.transport_mode,
            "total_workers": self.total_workers,
            "online_workers": self.online_workers,
            "suspect_workers": self.suspect_workers,
            "offline_workers": self.offline_workers,
            "total_vram_mb": self.total_vram_mb,
            "used_vram_mb": self.used_vram_mb,
            "available_vram_mb": self.available_vram_mb,
            "pending_tasks": self.pending_tasks,
            "leased_tasks": self.leased_tasks,
            "completed_tasks": self.completed_tasks,
            "failed_tasks": self.failed_tasks,
            "dead_letter_tasks": self.dead_letter_tasks,
            "committed_results": self.committed_results,
            "workers": [worker.to_dict() for worker in self.workers],
        }


class DistributedCoordinator:
    """In-process, thread-safe coordinator enforcing fenced leases and idempotent commits."""

    def __init__(
        self,
        *,
        lease_ttl_s: float = DEFAULT_LEASE_TTL_SECONDS,
        worker_suspect_after_s: float = DEFAULT_WORKER_SUSPECT_AFTER_SECONDS,
        worker_offline_after_s: float = DEFAULT_WORKER_OFFLINE_AFTER_SECONDS,
    ) -> None:
        self._lease_ttl_s = _validate_positive_float("lease_ttl_s", lease_ttl_s)
        suspect_s = _validate_positive_float("worker_suspect_after_s", worker_suspect_after_s)
        offline_s = _validate_positive_float("worker_offline_after_s", worker_offline_after_s)
        if offline_s < suspect_s:
            raise CoordinatorValidationError(
                "worker_offline_after_s must be >= worker_suspect_after_s"
            )
        self._worker_suspect_after_s = suspect_s
        self._worker_offline_after_s = offline_s

        self._lock = threading.RLock()
        self._workers: dict[str, WorkerNode] = {}
        self._tasks: dict[str, DistributedTask] = {}
        self._active_leases: dict[str, TaskLease] = {}
        self._max_fencing_tokens: dict[str, int] = {}
        self._committed_by_task_id: dict[str, TaskResult] = {}
        self._committed_by_idempotency_key: dict[str, TaskResult] = {}
        self._next_enqueue_seq: int = 0

    @property
    def lease_ttl_s(self) -> float:
        return self._lease_ttl_s

    @property
    def worker_suspect_after_s(self) -> float:
        return self._worker_suspect_after_s

    @property
    def worker_offline_after_s(self) -> float:
        return self._worker_offline_after_s

    def _active_lease_count(self, worker_id: str) -> int:
        return sum(1 for lease in self._active_leases.values() if lease.worker_id == worker_id)

    def _require_worker(self, worker_id: str) -> WorkerNode:
        worker = self._workers.get(worker_id)
        if worker is None:
            raise WorkerNotFoundError(f"Unknown worker: {worker_id!r}")
        return worker

    def _require_task(self, task_id: str) -> DistributedTask:
        task = self._tasks.get(task_id)
        if task is None:
            raise TaskNotFoundError(f"Unknown task: {task_id!r}")
        return task

    def register_worker(
        self,
        worker_id: str,
        capabilities: Iterable[str],
        total_vram_mb: int,
        max_concurrent_tasks: int = 1,
        *,
        now: float = 0.0,
    ) -> WorkerNode:
        """Register a new worker or update capacity/capabilities of an existing worker."""
        wid = _validate_non_empty_str("worker_id", worker_id)
        caps = _normalize_capabilities(capabilities)
        total_vram = _validate_non_negative_int("total_vram_mb", total_vram_mb)
        max_conc = _validate_positive_int("max_concurrent_tasks", max_concurrent_tasks)
        ts = _validate_finite_float("now", now)

        with self._lock:
            existing = self._workers.get(wid)
            used_vram = existing.used_vram_mb if existing is not None else 0
            active_count = self._active_lease_count(wid)
            if total_vram < used_vram:
                raise CoordinatorValidationError(
                    f"Cannot shrink worker {wid!r} total_vram_mb ({total_vram}) below used_vram_mb ({used_vram})"
                )
            if max_conc < active_count:
                raise CoordinatorValidationError(
                    f"Cannot shrink worker {wid!r} max_concurrent_tasks ({max_conc}) below active leases ({active_count})"
                )
            node = WorkerNode(
                worker_id=wid,
                capabilities=caps,
                total_vram_mb=total_vram,
                used_vram_mb=used_vram,
                max_concurrent_tasks=max_conc,
                last_heartbeat_mono=max(existing.last_heartbeat_mono, ts) if existing else ts,
                status="ONLINE",
            )
            self._workers[wid] = node
            return node

    def worker_heartbeat(self, worker_id: str, now: float) -> WorkerNode:
        """Refresh a worker's liveness timestamp and return it to ONLINE status."""
        wid = _validate_non_empty_str("worker_id", worker_id)
        ts = _validate_finite_float("now", now)
        with self._lock:
            worker = self._require_worker(wid)
            updated = replace(
                worker,
                last_heartbeat_mono=max(worker.last_heartbeat_mono, ts),
                status="ONLINE",
            )
            self._workers[wid] = updated
            return updated

    def submit_task(
        self,
        task_id: str,
        payload_digest: str,
        required_capabilities: Iterable[str] = (),
        required_vram_mb: int = 0,
        idempotency_key: str | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        *,
        priority: int = 0,
    ) -> DistributedTask:
        """Enqueue a distributed task idempotently by ``task_id``."""
        tid = _validate_non_empty_str("task_id", task_id)
        digest = _validate_non_empty_str("payload_digest", payload_digest)
        caps = _normalize_capabilities(required_capabilities)
        req_vram = _validate_non_negative_int("required_vram_mb", required_vram_mb)
        idem_key = tid if idempotency_key is None else _validate_non_empty_str("idempotency_key", idempotency_key)
        attempts_limit = _validate_positive_int("max_attempts", max_attempts)
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise CoordinatorValidationError("priority must be an integer")

        with self._lock:
            existing = self._tasks.get(tid)
            if existing is not None:
                if (
                    existing.payload_digest == digest
                    and existing.required_capabilities == caps
                    and existing.required_vram_mb == req_vram
                    and existing.idempotency_key == idem_key
                    and existing.max_attempts == attempts_limit
                    and existing.priority == priority
                ):
                    return existing
                raise CoordinatorValidationError(
                    f"Task {tid!r} already exists with different parameters"
                )
            task = DistributedTask(
                task_id=tid,
                payload_digest=digest,
                required_capabilities=caps,
                required_vram_mb=req_vram,
                idempotency_key=idem_key,
                max_attempts=attempts_limit,
                state="PENDING",
                attempts=0,
                fencing_token=self._max_fencing_tokens.get(tid, 0),
                last_error=None,
                priority=priority,
                enqueue_seq=self._next_enqueue_seq,
            )
            self._next_enqueue_seq += 1
            self._tasks[tid] = task
            self._max_fencing_tokens.setdefault(tid, 0)
            return task

    def get_worker(self, worker_id: str) -> WorkerNode:
        with self._lock:
            return self._require_worker(_validate_non_empty_str("worker_id", worker_id))

    def get_task(self, task_id: str) -> DistributedTask:
        with self._lock:
            return self._require_task(_validate_non_empty_str("task_id", task_id))

    def get_lease(self, task_id: str) -> TaskLease | None:
        with self._lock:
            return self._active_leases.get(_validate_non_empty_str("task_id", task_id))

    def get_result_by_task(self, task_id: str) -> TaskResult | None:
        with self._lock:
            res = self._committed_by_task_id.get(_validate_non_empty_str("task_id", task_id))
            return replace(res, result_payload=_clone_json_mapping("result_payload", res.result_payload)) if res else None

    def get_result_by_idempotency_key(self, idempotency_key: str) -> TaskResult | None:
        with self._lock:
            res = self._committed_by_idempotency_key.get(
                _validate_non_empty_str("idempotency_key", idempotency_key)
            )
            return replace(res, result_payload=_clone_json_mapping("result_payload", res.result_payload)) if res else None

    def claim_next_task(self, worker_id: str, now: float) -> TaskLease | None:
        """Atomically match and lease the highest-priority best-fit task for ``worker_id``.

        Scheduling order among eligible ``PENDING`` tasks:
        1. Higher ``priority`` first.
        2. Larger ``required_vram_mb`` first (First-Fit Decreasing bin-packing).
        3. Lower ``enqueue_seq`` first (FIFO tie-breaker).
        """
        wid = _validate_non_empty_str("worker_id", worker_id)
        ts = _validate_finite_float("now", now)

        with self._lock:
            worker = self._require_worker(wid)
            if worker.status == "OFFLINE":
                return None
            if self._active_lease_count(wid) >= worker.max_concurrent_tasks:
                return None

            worker_caps = frozenset(worker.capabilities)
            avail_vram = worker.available_vram_mb

            candidates = [
                task
                for task in self._tasks.values()
                if task.state == "PENDING"
                and task.required_vram_mb <= avail_vram
                and frozenset(task.required_capabilities).issubset(worker_caps)
            ]
            if not candidates:
                # Worker is alive and polling; refresh heartbeat when idle too.
                self._workers[wid] = replace(
                    worker,
                    last_heartbeat_mono=max(worker.last_heartbeat_mono, ts),
                    status="ONLINE",
                )
                return None

            candidates.sort(key=lambda t: (-t.priority, -t.required_vram_mb, t.enqueue_seq))
            chosen = candidates[0]

            next_token = max(chosen.fencing_token, self._max_fencing_tokens.get(chosen.task_id, 0)) + 1
            next_attempt = chosen.attempts + 1

            lease = TaskLease(
                task_id=chosen.task_id,
                worker_id=wid,
                fencing_token=next_token,
                attempt=next_attempt,
                leased_at=ts,
                expires_at=ts + self._lease_ttl_s,
                reserved_vram_mb=chosen.required_vram_mb,
            )
            self._max_fencing_tokens[chosen.task_id] = next_token
            self._tasks[chosen.task_id] = replace(
                chosen,
                state="LEASED",
                attempts=next_attempt,
                fencing_token=next_token,
            )
            self._active_leases[chosen.task_id] = lease
            self._workers[wid] = replace(
                worker,
                used_vram_mb=worker.used_vram_mb + chosen.required_vram_mb,
                last_heartbeat_mono=max(worker.last_heartbeat_mono, ts),
                status="ONLINE",
            )
            return lease

    def heartbeat(
        self,
        worker_id: str,
        task_id: str,
        fencing_token: int,
        now: float,
    ) -> TaskLease:
        """Extend an active lease only if ``(worker_id, fencing_token)`` matches and is unexpired."""
        wid = _validate_non_empty_str("worker_id", worker_id)
        tid = _validate_non_empty_str("task_id", task_id)
        token = _validate_positive_int("fencing_token", fencing_token)
        ts = _validate_finite_float("now", now)

        with self._lock:
            worker = self._require_worker(wid)
            self._require_task(tid)
            lease = self._active_leases.get(tid)
            if lease is None or lease.worker_id != wid or lease.fencing_token != token:
                raise StaleLeaseError(
                    f"Heartbeat rejected for task {tid!r}: worker={wid!r} token={token} does not hold active lease"
                )
            if ts >= lease.expires_at:
                raise StaleLeaseError(
                    f"Heartbeat rejected for task {tid!r}: lease token={token} expired at {lease.expires_at} (now={ts})"
                )

            renewed = replace(lease, expires_at=max(lease.expires_at, ts + self._lease_ttl_s))
            self._active_leases[tid] = renewed
            self._workers[wid] = replace(
                worker,
                last_heartbeat_mono=max(worker.last_heartbeat_mono, ts),
                status="ONLINE",
            )
            return renewed

    def _release_lease_locked(self, lease: TaskLease) -> None:
        self._active_leases.pop(lease.task_id, None)
        worker = self._workers.get(lease.worker_id)
        if worker is not None:
            new_used = worker.used_vram_mb - lease.reserved_vram_mb
            if new_used < 0:
                raise CoordinatorValidationError(
                    f"VRAM accounting underflow for worker {worker.worker_id!r}: {new_used}"
                )
            self._workers[lease.worker_id] = replace(worker, used_vram_mb=new_used)

    def fail_task(
        self,
        task_id: str,
        worker_id: str,
        fencing_token: int,
        error: str,
        now: float,
        *,
        retryable: bool = True,
    ) -> DistributedTask:
        """Release a leased task on failure, requeuing or moving to FAILED/DEAD_LETTER."""
        tid = _validate_non_empty_str("task_id", task_id)
        wid = _validate_non_empty_str("worker_id", worker_id)
        token = _validate_positive_int("fencing_token", fencing_token)
        err_text = _validate_non_empty_str("error", error)
        ts = _validate_finite_float("now", now)

        with self._lock:
            worker = self._require_worker(wid)
            task = self._require_task(tid)
            lease = self._active_leases.get(tid)
            if lease is None or lease.worker_id != wid or lease.fencing_token != token:
                raise StaleLeaseError(
                    f"Failure report rejected for task {tid!r}: worker={wid!r} token={token} does not hold active lease"
                )
            if ts >= lease.expires_at:
                raise StaleLeaseError(
                    f"Failure report rejected for task {tid!r}: lease token={token} expired at {lease.expires_at} (now={ts})"
                )

            self._release_lease_locked(lease)
            self._workers[wid] = replace(
                self._workers[wid],
                last_heartbeat_mono=max(worker.last_heartbeat_mono, ts),
                status="ONLINE",
            )

            if not retryable:
                new_state: TaskState = "FAILED"
            elif task.attempts < task.max_attempts:
                new_state = "PENDING"
            else:
                new_state = "DEAD_LETTER"

            updated = replace(task, state=new_state, last_error=err_text)
            self._tasks[tid] = updated
            return updated

    def reap_expired_leases(self, now: float) -> ReapReport:
        """Reclaim expired leases, release VRAM, requeue or dead-letter, and update worker health."""
        ts = _validate_finite_float("now", now)

        with self._lock:
            expired_task_ids: list[str] = []
            requeued_task_ids: list[str] = []
            dead_letter_task_ids: list[str] = []
            released_vram_mb = 0
            workers_with_expired_lease: set[str] = set()

            for tid in sorted(self._active_leases.keys()):
                lease = self._active_leases[tid]
                if ts < lease.expires_at:
                    continue
                expired_task_ids.append(tid)
                workers_with_expired_lease.add(lease.worker_id)
                released_vram_mb += lease.reserved_vram_mb
                self._release_lease_locked(lease)

                task = self._tasks[tid]
                reason = f"lease_expired:{lease.worker_id}:token={lease.fencing_token}"
                if task.attempts < task.max_attempts:
                    self._tasks[tid] = replace(task, state="PENDING", last_error=reason)
                    requeued_task_ids.append(tid)
                else:
                    self._tasks[tid] = replace(task, state="DEAD_LETTER", last_error=reason)
                    dead_letter_task_ids.append(tid)

            suspect_worker_ids: list[str] = []
            offline_worker_ids: list[str] = []
            for wid in sorted(self._workers.keys()):
                worker = self._workers[wid]
                elapsed = ts - worker.last_heartbeat_mono
                new_status: WorkerStatus = worker.status
                if elapsed >= self._worker_offline_after_s:
                    new_status = "OFFLINE"
                elif (
                    elapsed >= self._worker_suspect_after_s or wid in workers_with_expired_lease
                ) and new_status != "OFFLINE":
                    new_status = "SUSPECT"

                if new_status != worker.status:
                    self._workers[wid] = replace(worker, status=new_status)
                if new_status == "OFFLINE":
                    offline_worker_ids.append(wid)
                elif new_status == "SUSPECT":
                    suspect_worker_ids.append(wid)

            return ReapReport(
                reaped_at=ts,
                expired_task_ids=tuple(expired_task_ids),
                requeued_task_ids=tuple(requeued_task_ids),
                dead_letter_task_ids=tuple(dead_letter_task_ids),
                suspect_worker_ids=tuple(suspect_worker_ids),
                offline_worker_ids=tuple(offline_worker_ids),
                released_vram_mb=released_vram_mb,
            )

    def complete_task(
        self,
        task_id: str,
        worker_id: str,
        fencing_token: int,
        result_payload: Mapping[str, Any],
        now: float,
    ) -> TaskResult:
        """Commit a task result with strict fencing and exactly-once idempotency semantics.

        - If ``(worker_id, fencing_token)`` matches the already-committed winning
          attempt of ``task_id``:
          - Same ``result_digest`` returns existing result with ``duplicate_ignored=True``.
          - Different ``result_digest`` raises ``ConflictingResultError``.
        - If ``(worker_id, fencing_token)`` does not hold the current active unexpired
          lease for ``task_id``, raises ``StaleLeaseError`` (zero duplicate writes).
        - If another task already committed the same ``idempotency_key``:
          - Same ``result_digest`` links to the canonical committed result and returns
            it with ``duplicate_ignored=True``.
          - Different ``result_digest`` raises ``ConflictingResultError`` without
            mutating the committed result index.
        """
        tid = _validate_non_empty_str("task_id", task_id)
        wid = _validate_non_empty_str("worker_id", worker_id)
        token = _validate_positive_int("fencing_token", fencing_token)
        ts = _validate_finite_float("now", now)
        cloned_payload = _clone_json_mapping("result_payload", result_payload)
        result_digest = compute_payload_digest(cloned_payload)

        with self._lock:
            self._require_worker(wid)
            task = self._require_task(tid)

            # Retry of the already-committed winning attempt (e.g., lost ACK replay).
            existing_task_result = self._committed_by_task_id.get(tid)
            if existing_task_result is not None:
                if (
                    existing_task_result.worker_id == wid
                    and existing_task_result.fencing_token == token
                ):
                    if existing_task_result.result_digest == result_digest:
                        return replace(
                            existing_task_result,
                            result_payload=_clone_json_mapping(
                                "result_payload", existing_task_result.result_payload
                            ),
                            duplicate_ignored=True,
                        )
                    raise ConflictingResultError(
                        f"Conflicting result digest for already-committed task {tid!r} "
                        f"(idempotency_key={task.idempotency_key!r})"
                    )
                raise StaleLeaseError(
                    f"Late completion rejected for task {tid!r}: worker={wid!r} token={token} "
                    f"superseded by worker={existing_task_result.worker_id!r} "
                    f"token={existing_task_result.fencing_token}"
                )

            lease = self._active_leases.get(tid)
            if lease is None or lease.worker_id != wid or lease.fencing_token != token:
                raise StaleLeaseError(
                    f"Completion rejected for task {tid!r}: worker={wid!r} token={token} "
                    f"does not hold active lease"
                )
            if ts >= lease.expires_at:
                raise StaleLeaseError(
                    f"Completion rejected for task {tid!r}: lease token={token} "
                    f"expired at {lease.expires_at} (now={ts})"
                )

            # Check cross-task idempotency key deduplication before mutating state.
            existing_idem = self._committed_by_idempotency_key.get(task.idempotency_key)
            if existing_idem is not None:
                if existing_idem.result_digest != result_digest:
                    raise ConflictingResultError(
                        f"Conflicting result digest for idempotency_key {task.idempotency_key!r}: "
                        f"existing={existing_idem.result_digest}, incoming={result_digest}"
                    )
                self._release_lease_locked(lease)
                self._workers[wid] = replace(
                    self._workers[wid],
                    last_heartbeat_mono=max(self._workers[wid].last_heartbeat_mono, ts),
                    status="ONLINE",
                )
                self._tasks[tid] = replace(task, state="COMPLETED", last_error=None)
                self._committed_by_task_id[tid] = existing_idem
                return replace(
                    existing_idem,
                    result_payload=_clone_json_mapping(
                        "result_payload", existing_idem.result_payload
                    ),
                    duplicate_ignored=True,
                )

            # Fresh canonical commit.
            committed = TaskResult(
                task_id=tid,
                idempotency_key=task.idempotency_key,
                worker_id=wid,
                fencing_token=token,
                result_digest=result_digest,
                result_payload=cloned_payload,
                committed_at=ts,
                duplicate_ignored=False,
            )
            self._release_lease_locked(lease)
            self._workers[wid] = replace(
                self._workers[wid],
                last_heartbeat_mono=max(self._workers[wid].last_heartbeat_mono, ts),
                status="ONLINE",
            )
            self._tasks[tid] = replace(task, state="COMPLETED", last_error=None)
            self._committed_by_task_id[tid] = committed
            self._committed_by_idempotency_key[task.idempotency_key] = committed
            return replace(
                committed,
                result_payload=_clone_json_mapping("result_payload", committed.result_payload),
            )

    def cluster_snapshot(self, now: float) -> ClusterResourceSnapshot:
        """Build a point-in-time cluster resource & task lifecycle snapshot."""
        ts = _validate_finite_float("now", now)
        with self._lock:
            worker_snaps: list[WorkerResourceSnapshot] = []
            online_count = 0
            suspect_count = 0
            offline_count = 0
            total_vram = 0
            used_vram = 0

            for wid in sorted(self._workers.keys()):
                worker = self._workers[wid]
                total_vram += worker.total_vram_mb
                used_vram += worker.used_vram_mb
                if worker.status == "ONLINE":
                    online_count += 1
                elif worker.status == "SUSPECT":
                    suspect_count += 1
                else:
                    offline_count += 1
                worker_snaps.append(
                    WorkerResourceSnapshot(
                        worker_id=worker.worker_id,
                        status=worker.status,
                        capabilities=worker.capabilities,
                        total_vram_mb=worker.total_vram_mb,
                        used_vram_mb=worker.used_vram_mb,
                        available_vram_mb=worker.available_vram_mb,
                        vram_utilization=worker.vram_utilization,
                        active_leases=self._active_lease_count(wid),
                        max_concurrent_tasks=worker.max_concurrent_tasks,
                        last_heartbeat_mono=worker.last_heartbeat_mono,
                    )
                )

            counts: dict[str, int] = {state: 0 for state in VALID_TASK_STATES}
            for task in self._tasks.values():
                counts[task.state] += 1

            return ClusterResourceSnapshot(
                snapshot_at=ts,
                transport_mode=TRANSPORT_MODE_SIMULATION,
                total_workers=len(self._workers),
                online_workers=online_count,
                suspect_workers=suspect_count,
                offline_workers=offline_count,
                total_vram_mb=total_vram,
                used_vram_mb=used_vram,
                available_vram_mb=total_vram - used_vram,
                pending_tasks=counts["PENDING"],
                leased_tasks=counts["LEASED"],
                completed_tasks=counts["COMPLETED"],
                failed_tasks=counts["FAILED"],
                dead_letter_tasks=counts["DEAD_LETTER"],
                committed_results=len(self._committed_by_idempotency_key),
                workers=tuple(worker_snaps),
            )

    def _build_ledger_body_locked(self) -> dict[str, Any]:
        return {
            "schema_version": LEDGER_SCHEMA_VERSION,
            "transport_mode": TRANSPORT_MODE_SIMULATION,
            "config": {
                "lease_ttl_s": self._lease_ttl_s,
                "worker_suspect_after_s": self._worker_suspect_after_s,
                "worker_offline_after_s": self._worker_offline_after_s,
            },
            "next_enqueue_seq": self._next_enqueue_seq,
            "workers": {wid: self._workers[wid].to_dict() for wid in sorted(self._workers.keys())},
            "tasks": {tid: self._tasks[tid].to_dict() for tid in sorted(self._tasks.keys())},
            "active_leases": {
                tid: self._active_leases[tid].to_dict()
                for tid in sorted(self._active_leases.keys())
            },
            "max_fencing_tokens": {
                tid: self._max_fencing_tokens[tid]
                for tid in sorted(self._max_fencing_tokens.keys())
            },
            "committed_by_task_id": {
                tid: self._committed_by_task_id[tid].to_dict()
                for tid in sorted(self._committed_by_task_id.keys())
            },
            "committed_by_idempotency_key": {
                key: self._committed_by_idempotency_key[key].to_dict()
                for key in sorted(self._committed_by_idempotency_key.keys())
            },
        }

    def save_ledger(self, path: str | Path) -> str:
        """Atomically persist full coordinator state to JSON and return its SHA-256 digest."""
        with self._lock:
            body = self._build_ledger_body_locked()
            body_digest = f"sha256:{hashlib.sha256(_canonical_json_bytes(body)).hexdigest()}"
            envelope = {
                "body": body,
                "ledger_digest": body_digest,
            }
            return _atomic_write_json(Path(path), envelope)

    @classmethod
    def load_ledger(cls, path: str | Path) -> DistributedCoordinator:
        """Load and strictly validate a persisted coordinator ledger JSON file."""
        target = Path(path)
        try:
            raw_text = target.read_text(encoding="utf-8")
            envelope = json.loads(raw_text, parse_constant=_reject_non_finite_constant)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise CoordinatorValidationError(f"Failed to read coordinator ledger {target}: {exc}") from exc

        if not isinstance(envelope, Mapping) or "body" not in envelope or "ledger_digest" not in envelope:
            raise CoordinatorValidationError("Coordinator ledger envelope missing 'body' or 'ledger_digest'")

        body = envelope["body"]
        recorded_digest = envelope["ledger_digest"]
        if not isinstance(body, Mapping) or not isinstance(recorded_digest, str):
            raise CoordinatorValidationError("Coordinator ledger envelope fields have invalid types")

        actual_digest = f"sha256:{hashlib.sha256(_canonical_json_bytes(dict(body))).hexdigest()}"
        if actual_digest != recorded_digest:
            raise CoordinatorValidationError(
                f"Coordinator ledger integrity mismatch: expected {recorded_digest}, got {actual_digest}"
            )
        if body.get("schema_version") != LEDGER_SCHEMA_VERSION:
            raise CoordinatorValidationError(
                f"Unsupported ledger schema_version: {body.get('schema_version')!r}"
            )
        config = body.get("config")
        if not isinstance(config, Mapping):
            raise CoordinatorValidationError("Coordinator ledger 'config' must be a mapping")

        coord = cls(
            lease_ttl_s=config["lease_ttl_s"],
            worker_suspect_after_s=config["worker_suspect_after_s"],
            worker_offline_after_s=config["worker_offline_after_s"],
        )
        coord._next_enqueue_seq = _validate_non_negative_int(
            "next_enqueue_seq", body.get("next_enqueue_seq", 0)
        )

        raw_workers = body.get("workers")
        raw_tasks = body.get("tasks")
        raw_leases = body.get("active_leases")
        raw_tokens = body.get("max_fencing_tokens")
        raw_by_task = body.get("committed_by_task_id")
        raw_by_idem = body.get("committed_by_idempotency_key")
        if not all(
            isinstance(section, Mapping)
            for section in (raw_workers, raw_tasks, raw_leases, raw_tokens, raw_by_task, raw_by_idem)
        ):
            raise CoordinatorValidationError("Coordinator ledger sections must be JSON objects")

        for wid, item in raw_workers.items():
            node = WorkerNode.from_dict(item)
            if node.worker_id != wid:
                raise CoordinatorValidationError(f"Worker key mismatch: {wid!r} != {node.worker_id!r}")
            coord._workers[wid] = node

        for tid, item in raw_tasks.items():
            task = DistributedTask.from_dict(item)
            if task.task_id != tid:
                raise CoordinatorValidationError(f"Task key mismatch: {tid!r} != {task.task_id!r}")
            coord._tasks[tid] = task

        for tid, item in raw_leases.items():
            lease = TaskLease.from_dict(item)
            if lease.task_id != tid:
                raise CoordinatorValidationError(f"Lease key mismatch: {tid!r} != {lease.task_id!r}")
            if tid not in coord._tasks:
                raise CoordinatorValidationError(f"Active lease references unknown task {tid!r}")
            if lease.worker_id not in coord._workers:
                raise CoordinatorValidationError(
                    f"Active lease for task {tid!r} references unknown worker {lease.worker_id!r}"
                )
            coord._active_leases[tid] = lease

        for tid, tok in raw_tokens.items():
            token_val = _validate_non_negative_int(f"max_fencing_tokens[{tid}]", tok)
            coord._max_fencing_tokens[str(tid)] = token_val

        for tid, item in raw_by_task.items():
            result = TaskResult.from_dict(item)
            coord._committed_by_task_id[str(tid)] = result

        for key, item in raw_by_idem.items():
            result = TaskResult.from_dict(item)
            if result.idempotency_key != key:
                raise CoordinatorValidationError(
                    f"Idempotency index key mismatch: {key!r} != {result.idempotency_key!r}"
                )
            coord._committed_by_idempotency_key[str(key)] = result

        # Cross-section invariant checks.
        reserved_by_worker: dict[str, int] = {wid: 0 for wid in coord._workers}
        for tid, lease in coord._active_leases.items():
            task = coord._tasks[tid]
            if task.state != "LEASED":
                raise CoordinatorValidationError(
                    f"Task {tid!r} has active lease but state is {task.state!r}"
                )
            if lease.fencing_token != task.fencing_token:
                raise CoordinatorValidationError(
                    f"Task {tid!r} fencing_token ({task.fencing_token}) != lease token ({lease.fencing_token})"
                )
            reserved_by_worker[lease.worker_id] += lease.reserved_vram_mb

        for wid, worker in coord._workers.items():
            if worker.used_vram_mb != reserved_by_worker[wid]:
                raise CoordinatorValidationError(
                    f"Worker {wid!r} used_vram_mb ({worker.used_vram_mb}) != "
                    f"sum of active lease reservations ({reserved_by_worker[wid]})"
                )

        for tid, task in coord._tasks.items():
            max_tok = coord._max_fencing_tokens.get(tid, 0)
            if max_tok < task.fencing_token:
                raise CoordinatorValidationError(
                    f"Task {tid!r} fencing_token ({task.fencing_token}) exceeds max_fencing_tokens ({max_tok})"
                )
            if task.state == "LEASED" and tid not in coord._active_leases:
                raise CoordinatorValidationError(
                    f"Task {tid!r} is LEASED but has no active lease record"
                )

        return coord


__all__ = [
    "DEFAULT_LEASE_TTL_SECONDS",
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_WORKER_OFFLINE_AFTER_SECONDS",
    "DEFAULT_WORKER_SUSPECT_AFTER_SECONDS",
    "LEDGER_SCHEMA_VERSION",
    "TRANSPORT_MODE_SIMULATION",
    "ClusterResourceSnapshot",
    "ConflictingResultError",
    "CoordinatorError",
    "CoordinatorValidationError",
    "DistributedCoordinator",
    "DistributedTask",
    "ReapReport",
    "StaleLeaseError",
    "TaskLease",
    "TaskNotFoundError",
    "TaskResult",
    "TaskState",
    "WorkerNode",
    "WorkerNotFoundError",
    "WorkerResourceSnapshot",
    "WorkerStatus",
    "compute_payload_digest",
]
