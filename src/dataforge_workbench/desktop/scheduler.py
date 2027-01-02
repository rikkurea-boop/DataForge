"""Bounded lane scheduler separating control RPCs from per-workspace serialized writes (ARCH-03)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar

T = TypeVar("T")


class RequestLane(StrEnum):
    """Scheduling lanes enforcing control responsiveness and write serialization."""

    CONTROL = "control"
    READ = "read"
    WRITE = "write"


CONTROL_LANE_METHODS: frozenset[str] = frozenset(
    {
        "diagnostics.status",
        "health.ping",
        "job.cancel",
        "job.list_recent",
        "job.status",
        "shutdown",
    }
)

WRITE_LANE_METHODS: frozenset[str] = frozenset(
    {
        "capability.path.set",
        "dataset.rename",
        "diagnostics.fix_safe",
        "export.run",
        "job.resume",
        "job.retry",
        "job.submit",
        "plugin.capability.install",
        "plugin.developer_mode.set",
        "plugin.invoke",
        "plugin.remove",
        "plugin.repository.install",
        "plugin.set_enabled",
        "plugin.trust_revision",
        "pro.sandbox.exec",
        "labs.invoke",
        "benchmark.lora_merge",
        "review.accept",
        "review.edit",
        "review.reject",
        "secrets.delete",
        "secrets.set",
        "source.ingest_file",
        "source.url.ingest",
        "studio.bundles.build",
        "studio.bundles.register_asset",
        "studio.colab.configure",
        "studio.colab.disconnect",
        "studio.colab.download_file",
        "studio.colab.exec_cell",
        "studio.colab.login",
        "studio.kaggle.configure",
        "studio.kaggle.reattach_run",
        "studio.dataset.import_pairs",
        "studio.eval.run_rubric",
        "studio.finetune.launch",
        "studio.hf.auth",
        "studio.hf.pull",
        "studio.hf.push",
        "studio.model.export",
        "studio.notebook.export",
        "studio.pairs.add",
        "studio.pairs.delete",
        "studio.pairs.export_preference",
        "studio.pairs.from_dataset",
        "studio.runs.cancel",
        "studio.ssh.configure",
        "studio.steering.extract",
        "studio.vector.edit",
        "studio.vlm.finetune.launch",
        "studio.weights.edit",
        "studio.weights.stream_bake",
        "studio.whisper.finetune.launch",
        "workspace.init",
    }
)


def classify_request_lane(method: str) -> RequestLane:
    """Assign an RPC method deterministically to its scheduling lane."""
    if method in CONTROL_LANE_METHODS:
        return RequestLane.CONTROL
    if method in WRITE_LANE_METHODS:
        return RequestLane.WRITE
    return RequestLane.READ


class BackpressureError(RuntimeError):
    """Raised when a lane's bounded pending capacity is saturated."""


@dataclass(frozen=True)
class SchedulerStats:
    """Point-in-time counters for scheduler saturation and lane traffic."""

    control_submitted: int
    read_submitted: int
    write_submitted: int
    rejected_backpressure: int
    in_flight_control: int
    in_flight_read: int
    in_flight_write: int


class BoundedRequestScheduler:
    """Bounded thread-pool scheduler with isolated control lane and per-workspace FIFO writes."""

    def __init__(
        self,
        *,
        max_control_workers: int = 2,
        max_control_pending: int = 32,
        max_read_workers: int = 4,
        max_read_pending: int = 32,
        max_write_pending: int = 32,
    ) -> None:
        for name, val in (
            ("max_control_workers", max_control_workers),
            ("max_control_pending", max_control_pending),
            ("max_read_workers", max_read_workers),
            ("max_read_pending", max_read_pending),
            ("max_write_pending", max_write_pending),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be positive")

        self._max_write_pending = max_write_pending
        self._lock = threading.Lock()
        self._shutdown = False

        self._control_pool = ThreadPoolExecutor(max_workers=max_control_workers, thread_name_prefix="df-ctrl")
        self._control_sem = threading.BoundedSemaphore(max_control_pending)
        self._read_pool = ThreadPoolExecutor(max_workers=max_read_workers, thread_name_prefix="df-read")
        self._read_sem = threading.BoundedSemaphore(max_read_pending)
        self._write_lanes: dict[str, tuple[ThreadPoolExecutor, threading.BoundedSemaphore]] = {}

        self._control_submitted = 0
        self._read_submitted = 0
        self._write_submitted = 0
        self._rejected_backpressure = 0
        self._in_flight_control = 0
        self._in_flight_read = 0
        self._in_flight_write = 0

    def _get_write_lane(self, workspace_key: str) -> tuple[ThreadPoolExecutor, threading.BoundedSemaphore]:
        lane = self._write_lanes.get(workspace_key)
        if lane is None:
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="df-write")
            sem = threading.BoundedSemaphore(self._max_write_pending)
            lane = (pool, sem)
            self._write_lanes[workspace_key] = lane
        return lane

    def submit(
        self,
        method: str,
        fn: Callable[[], T],
        *,
        workspace_key: str = "__global__",
    ) -> Future[T]:
        lane = classify_request_lane(method)
        clean_ws = workspace_key or "__global__"

        with self._lock:
            if self._shutdown:
                raise RuntimeError("Scheduler has been shut down")
            if lane is RequestLane.CONTROL:
                pool, sem = self._control_pool, self._control_sem
            elif lane is RequestLane.READ:
                pool, sem = self._read_pool, self._read_sem
            else:
                pool, sem = self._get_write_lane(clean_ws)

        if not sem.acquire(blocking=False):
            with self._lock:
                self._rejected_backpressure += 1
            raise BackpressureError(f"Request lane '{lane.value}' queue is full for {method}")

        with self._lock:
            if self._shutdown:
                sem.release()
                raise RuntimeError("Scheduler has been shut down")
            if lane is RequestLane.CONTROL:
                self._control_submitted += 1
                self._in_flight_control += 1
            elif lane is RequestLane.READ:
                self._read_submitted += 1
                self._in_flight_read += 1
            else:
                self._write_submitted += 1
                self._in_flight_write += 1

        def _run() -> T:
            try:
                return fn()
            finally:
                with self._lock:
                    if lane is RequestLane.CONTROL:
                        self._in_flight_control -= 1
                    elif lane is RequestLane.READ:
                        self._in_flight_read -= 1
                    else:
                        self._in_flight_write -= 1
                sem.release()

        try:
            return pool.submit(_run)
        except BaseException:
            with self._lock:
                if lane is RequestLane.CONTROL:
                    self._in_flight_control -= 1
                elif lane is RequestLane.READ:
                    self._in_flight_read -= 1
                else:
                    self._in_flight_write -= 1
            sem.release()
            raise

    def stats(self) -> SchedulerStats:
        with self._lock:
            return SchedulerStats(
                control_submitted=self._control_submitted,
                read_submitted=self._read_submitted,
                write_submitted=self._write_submitted,
                rejected_backpressure=self._rejected_backpressure,
                in_flight_control=self._in_flight_control,
                in_flight_read=self._in_flight_read,
                in_flight_write=self._in_flight_write,
            )

    def shutdown(self, *, wait: bool = True) -> None:
        with self._lock:
            if self._shutdown:
                return
            self._shutdown = True
            write_pools = [pool for pool, _ in self._write_lanes.values()]
        self._control_pool.shutdown(wait=wait)
        self._read_pool.shutdown(wait=wait)
        for pool in write_pools:
            pool.shutdown(wait=wait)


__all__ = [
    "CONTROL_LANE_METHODS",
    "WRITE_LANE_METHODS",
    "BackpressureError",
    "BoundedRequestScheduler",
    "RequestLane",
    "SchedulerStats",
    "classify_request_lane",
]
