"""Bounded commit-state ledger and idempotent replay registry (ARCH-04)."""

from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


class CommitState:
    """Lifecycle states for tracked RPC executions."""

    IN_FLIGHT = "in_flight"
    COMMITTED = "committed"
    FAILED = "failed"


class CommitConflictError(RuntimeError):
    """Raised when an identical idempotency key is already executing in flight."""


@dataclass(frozen=True)
class CommitRecord:
    """Immutable snapshot of a tracked RPC execution."""

    request_id: str
    method: str
    idempotency_key: str | None
    state: str
    result: dict[str, Any] | None
    error_code: str | None
    created_at: float
    updated_at: float


class CommitLedger:
    """Thread-safe bounded ledger preventing silent duplicate mutations on timeout/retry."""

    def __init__(self, *, max_entries: int = 1024) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._by_idempotency_key: OrderedDict[tuple[str, str], CommitRecord] = OrderedDict()
        self._by_request_id: OrderedDict[str, CommitRecord] = OrderedDict()

    def _evict_if_needed(self) -> None:
        while len(self._by_idempotency_key) > self._max_entries:
            self._by_idempotency_key.popitem(last=False)
        while len(self._by_request_id) > self._max_entries:
            self._by_request_id.popitem(last=False)

    def begin(
        self,
        request_id: str,
        method: str,
        idempotency_key: str | None = None,
    ) -> tuple[bool, CommitRecord]:
        """Register an operation start or replay an already-committed idempotent result.

        Returns ``(replayed, record)``. When ``replayed`` is True, callers should return
        ``record.result`` without re-executing the mutation. Raises ``CommitConflictError``
        if a matching ``(method, idempotency_key)`` is currently ``in_flight``.
        """
        clean_key = idempotency_key if isinstance(idempotency_key, str) and idempotency_key else None
        now = time.monotonic()
        with self._lock:
            if clean_key is not None:
                composite = (method, clean_key)
                existing = self._by_idempotency_key.get(composite)
                if existing is not None:
                    if existing.state == CommitState.COMMITTED:
                        self._by_idempotency_key.move_to_end(composite)
                        return True, existing
                    if existing.state == CommitState.IN_FLIGHT:
                        raise CommitConflictError(
                            f"Operation {method} with idempotency_key={clean_key!r} is already in flight"
                        )
            record = CommitRecord(
                request_id=request_id,
                method=method,
                idempotency_key=clean_key,
                state=CommitState.IN_FLIGHT,
                result=None,
                error_code=None,
                created_at=now,
                updated_at=now,
            )
            self._by_request_id[request_id] = record
            self._by_request_id.move_to_end(request_id)
            if clean_key is not None:
                composite = (method, clean_key)
                self._by_idempotency_key[composite] = record
                self._by_idempotency_key.move_to_end(composite)
            self._evict_if_needed()
            return False, record

    def mark_committed(
        self,
        request_id: str,
        method: str,
        idempotency_key: str | None,
        result: dict[str, Any],
    ) -> CommitRecord:
        clean_key = idempotency_key if isinstance(idempotency_key, str) and idempotency_key else None
        now = time.monotonic()
        cached_result = copy.deepcopy(result)
        with self._lock:
            previous = self._by_request_id.get(request_id)
            created_at = previous.created_at if previous is not None else now
            record = CommitRecord(
                request_id=request_id,
                method=method,
                idempotency_key=clean_key,
                state=CommitState.COMMITTED,
                result=cached_result,
                error_code=None,
                created_at=created_at,
                updated_at=now,
            )
            self._by_request_id[request_id] = record
            self._by_request_id.move_to_end(request_id)
            if clean_key is not None:
                composite = (method, clean_key)
                self._by_idempotency_key[composite] = record
                self._by_idempotency_key.move_to_end(composite)
            self._evict_if_needed()
            return record

    def mark_failed(
        self,
        request_id: str,
        method: str,
        idempotency_key: str | None,
        error_code: str,
    ) -> CommitRecord:
        clean_key = idempotency_key if isinstance(idempotency_key, str) and idempotency_key else None
        now = time.monotonic()
        with self._lock:
            previous = self._by_request_id.get(request_id)
            created_at = previous.created_at if previous is not None else now
            record = CommitRecord(
                request_id=request_id,
                method=method,
                idempotency_key=clean_key,
                state=CommitState.FAILED,
                result=None,
                error_code=error_code,
                created_at=created_at,
                updated_at=now,
            )
            self._by_request_id[request_id] = record
            self._by_request_id.move_to_end(request_id)
            if clean_key is not None:
                composite = (method, clean_key)
                self._by_idempotency_key[composite] = record
                self._by_idempotency_key.move_to_end(composite)
            self._evict_if_needed()
            return record

    def lookup(
        self,
        request_id: str | None = None,
        *,
        method: str | None = None,
        idempotency_key: str | None = None,
    ) -> CommitRecord | None:
        with self._lock:
            if request_id is not None:
                return self._by_request_id.get(request_id)
            if method is not None and idempotency_key:
                return self._by_idempotency_key.get((method, idempotency_key))
            return None


__all__ = [
    "CommitConflictError",
    "CommitLedger",
    "CommitRecord",
    "CommitState",
]
