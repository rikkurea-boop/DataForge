"""Bounded desktop application adapter for the native shell."""

from .commit_state import CommitConflictError, CommitLedger, CommitRecord, CommitState
from .protocol import PROTOCOL_VERSION
from .scheduler import (
    BackpressureError,
    BoundedRequestScheduler,
    RequestLane,
    SchedulerStats,
    classify_request_lane,
)

__all__ = [
    "PROTOCOL_VERSION",
    "BackpressureError",
    "BoundedRequestScheduler",
    "CommitConflictError",
    "CommitLedger",
    "CommitRecord",
    "CommitState",
    "RequestLane",
    "SchedulerStats",
    "classify_request_lane",
]
