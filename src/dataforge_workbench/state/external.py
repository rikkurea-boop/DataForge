from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, Self

from dataforge_workbench.domain.external_job import ExternalJob, ExternalJobState

from .repository import SQLiteStateRepository, StateError, canonical_json, utc_now

_STATES = {state.value for state in ExternalJobState}
_TERMINAL = {ExternalJobState.IMPORTED, ExternalJobState.INVALID, ExternalJobState.FAILED}
_ALLOWED: dict[ExternalJobState, set[ExternalJobState]] = {
    ExternalJobState.PREPARED: {
        ExternalJobState.PENDING,
        ExternalJobState.READY,
        ExternalJobState.FAILED,
    },
    ExternalJobState.PENDING: {
        ExternalJobState.PARTIAL,
        ExternalJobState.READY,
        ExternalJobState.FAILED,
    },
    ExternalJobState.PARTIAL: {
        ExternalJobState.PARTIAL,
        ExternalJobState.READY,
        ExternalJobState.FAILED,
    },
    ExternalJobState.READY: {ExternalJobState.IMPORTED, ExternalJobState.INVALID},
    ExternalJobState.IMPORTED: set(),
    ExternalJobState.INVALID: set(),
    ExternalJobState.FAILED: set(),
}
_SECRET_KEY = re.compile(
    r"(?:password|passwd|secret|token|api[_-]?key|authorization|cookie|credential|private[_-]?key|access[_-]?key)",
    re.IGNORECASE,
)
_PAYLOAD_KEY = re.compile(r"(?:payload|content|output|response|transcript)", re.IGNORECASE)


class ExternalJobError(StateError):
    def __init__(self, diagnostic_code: str, message: str):
        self.diagnostic_code = diagnostic_code
        super().__init__(message)


@dataclass(frozen=True)
class RequestCacheEntry:
    request_signature: str
    provider_id: str
    model_id: str
    prompt_id: str
    prompt_version: str
    result_artifact_id: str
    result_artifact_hash: str
    result_request_id: str
    result_ordinal: int
    created_at: str

class ExternalJobRepository(Protocol):
    def create_attempt(self, **kwargs: Any) -> ExternalJob: ...

    def get_job(self, job_id: str) -> ExternalJob: ...

    def get_latest_attempt(self, batch_identity: str) -> ExternalJob | None: ...

    def list_attempts(self, batch_identity: str) -> tuple[ExternalJob, ...]: ...

    def record_submission_intent(self, job_id: str, **kwargs: Any) -> ExternalJob: ...

    def transition(self, job_id: str, **kwargs: Any) -> ExternalJob: ...

    def create_retry(self, job_id: str) -> ExternalJob: ...

    def lookup_request_cache(self, request_signature: str): ...

    def register_request_cache(self, entries: Sequence[RequestCacheEntry]) -> None: ...


class TemporaryExternalIndex:
    """Ephemeral ID/offset index for bounded M6 Artifact validation."""

    def __init__(self) -> None:
        self._connection = sqlite3.connect(":memory:")
        self._connection.execute("CREATE TABLE seen (value TEXT PRIMARY KEY)")
        self._connection.execute(
            "CREATE TABLE expected(value TEXT PRIMARY KEY, source_id TEXT NOT NULL, ordinal INTEGER NOT NULL UNIQUE)"
        )
        self._connection.execute(
            "CREATE TABLE received(value TEXT PRIMARY KEY, offset INTEGER NOT NULL, length INTEGER NOT NULL)"
        )

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def add_seen(self, value: str) -> bool:
        try:
            self._connection.execute("INSERT INTO seen(value) VALUES (?)", (value,))
        except sqlite3.IntegrityError:
            return False
        return True

    def add_expected(self, value: str, source_id: str, ordinal: int) -> bool:
        try:
            self._connection.execute(
                "INSERT INTO expected(value, source_id, ordinal) VALUES (?, ?, ?)",
                (value, source_id, ordinal),
            )
        except sqlite3.IntegrityError:
            return False
        return True

    def add_received(self, value: str, offset: int, length: int) -> bool:
        try:
            self._connection.execute(
                "INSERT INTO received(value, offset, length) VALUES (?, ?, ?)",
                (value, offset, length),
            )
        except sqlite3.IntegrityError:
            return False
        return True

    def received_location(self, value: str) -> tuple[int, int] | None:
        row = self._connection.execute(
            "SELECT offset, length FROM received WHERE value = ?", (value,)
        ).fetchone()
        return None if row is None else (int(row[0]), int(row[1]))

    def expected_count(self) -> int:
        return int(self._connection.execute("SELECT COUNT(*) FROM expected").fetchone()[0])

    def received_count(self) -> int:
        return int(self._connection.execute("SELECT COUNT(*) FROM received").fetchone()[0])

    def has_unknown_received(self) -> bool:
        row = self._connection.execute(
            """
            SELECT 1 FROM received AS r
            LEFT JOIN expected AS e ON e.value = r.value
            WHERE e.value IS NULL LIMIT 1
            """
        ).fetchone()
        return row is not None


def _safe_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(metadata, Mapping):
        raise ExternalJobError("DF325", "ExternalJob metadata must be an object")
    def validate_keys(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                name = str(key)
                if _SECRET_KEY.search(name) or _PAYLOAD_KEY.search(name):
                    raise ExternalJobError("DF325", "ExternalJob metadata contains forbidden data")
                validate_keys(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                validate_keys(child)

    validate_keys(metadata)
    try:
        value = json.loads(canonical_json(dict(metadata)))
    except (TypeError, ValueError) as exc:
        raise ExternalJobError("DF325", "ExternalJob metadata is not JSON-safe") from exc
    if not isinstance(value, dict) or len(canonical_json(value).encode("utf-8")) > 16 * 1024:
        raise ExternalJobError("DF325", "ExternalJob metadata is too large")
    return value


def _required_text(name: str, value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ExternalJobError("DF325", f"ExternalJob {name} is missing")
    return value


class SQLiteExternalJobRepository:
    """Durable M6 control-plane repository; it never reads or writes payload bytes."""

    def __init__(self, state: SQLiteStateRepository):
        self.state = state

    def create_attempt(
        self,
        *,
        batch_identity: str,
        stage_id: str,
        provider_adapter_id: str,
        provider_id: str,
        model_id: str,
        request_artifact_id: str,
        request_artifact_hash: str,
        expected_records: int,
        metadata: Mapping[str, Any] | None = None,
        attempt: int | None = None,
        created_at: str | None = None,
    ) -> ExternalJob:
        _required_text("batch_identity", batch_identity)
        _required_text("stage_id", stage_id)
        _required_text("provider_adapter_id", provider_adapter_id)
        _required_text("provider_id", provider_id)
        _required_text("model_id", model_id)
        _required_text("request_artifact_id", request_artifact_id)
        if not request_artifact_hash.startswith("sha256:") or expected_records < 0:
            raise ExternalJobError("DF325", "ExternalJob request evidence is invalid")
        safe_metadata = _safe_metadata(metadata or {})
        now = created_at or utc_now()
        job_id = f"external-job:{__import__('uuid').uuid4().hex}"
        with self.state.transaction():
            artifact = self.state._connection.execute(
                "SELECT content_hash FROM artifacts WHERE artifact_id = ?",
                (request_artifact_id,),
            ).fetchone()
            if artifact is None or artifact["content_hash"] != request_artifact_hash:
                raise ExternalJobError("DF327", "request Artifact binding is invalid")
            if attempt is None:
                row = self.state._connection.execute(
                    "SELECT COALESCE(MAX(attempt), 0) + 1 FROM external_jobs WHERE batch_identity = ?",
                    (batch_identity,),
                ).fetchone()
                attempt = int(row[0])
            if attempt < 1:
                raise ExternalJobError("DF328", "attempt must be positive")
            try:
                self.state._connection.execute(
                    """
                    INSERT INTO external_jobs(
                        job_id, stage_id, batch_identity, attempt,
                        provider_adapter_id, provider_id, model_id, provider_job_id,
                        status, request_artifact_id, request_artifact_hash,
                        response_artifact_id, response_artifact_hash,
                        expected_records, received_records,
                        submission_intent_id, submission_started_at,
                        metadata_json, created_at, updated_at, version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, 'PREPARED', ?, ?, NULL, NULL,
                              ?, 0, NULL, NULL, ?, ?, ?, 1)
                    """,
                    (
                        job_id,
                        stage_id,
                        batch_identity,
                        attempt,
                        provider_adapter_id,
                        provider_id,
                        model_id,
                        request_artifact_id,
                        request_artifact_hash,
                        expected_records,
                        canonical_json(safe_metadata),
                        now,
                        now,
                    ),
                )
            except Exception as exc:
                if "UNIQUE" in str(exc).upper():
                    raise ExternalJobError("DF328", "attempt already exists") from exc
                raise
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> ExternalJob:
        row = self.state._connection.execute(
            "SELECT * FROM external_jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
        if row is None:
            raise ExternalJobError("DF320", "ExternalJob was not found")
        return self._from_row(row)

    def get_latest_attempt(self, batch_identity: str) -> ExternalJob | None:
        row = self.state._connection.execute(
            "SELECT * FROM external_jobs WHERE batch_identity = ? ORDER BY attempt DESC LIMIT 1",
            (batch_identity,),
        ).fetchone()
        return None if row is None else self._from_row(row)

    def list_attempts(self, batch_identity: str) -> tuple[ExternalJob, ...]:
        rows = self.state._connection.execute(
            "SELECT * FROM external_jobs WHERE batch_identity = ? ORDER BY attempt",
            (batch_identity,),
        ).fetchall()
        return tuple(self._from_row(row) for row in rows)

    def record_submission_intent(
        self,
        job_id: str,
        *,
        expected_status: ExternalJobState = ExternalJobState.PREPARED,
        expected_version: int,
        submission_intent_id: str,
        submission_started_at: str | None = None,
    ) -> ExternalJob:
        _required_text("submission_intent_id", submission_intent_id)
        with self.state.transaction():
            row = self.state._connection.execute(
                "SELECT status, version, submission_intent_id FROM external_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            self._check_expected(row, expected_status, expected_version)
            if row["submission_intent_id"] not in (None, submission_intent_id):
                raise ExternalJobError("DF323", "submission intent conflicts")
            cursor = self.state._connection.execute(
                """
                UPDATE external_jobs
                SET submission_intent_id = ?, submission_started_at = ?,
                    updated_at = ?, version = version + 1
                WHERE job_id = ? AND status = ? AND version = ?
                """,
                (
                    submission_intent_id,
                    submission_started_at or utc_now(),
                    utc_now(),
                    job_id,
                    expected_status.value,
                    expected_version,
                ),
            )
            if cursor.rowcount != 1:
                raise ExternalJobError("DF323", "ExternalJob transition conflict")
        return self.get_job(job_id)

    def transition(
        self,
        job_id: str,
        *,
        expected_status: ExternalJobState | None = None,
        expected_state: ExternalJobState | None = None,
        expected_version: int,
        target_status: ExternalJobState | None = None,
        target_state: ExternalJobState | None = None,
        provider_job_id: str | None = None,
        response_artifact_id: str | None = None,
        response_artifact_hash: str | None = None,
        received_records: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ExternalJob:
        expected = expected_status or expected_state
        target = target_status or target_state
        if expected is None or target is None:
            raise ExternalJobError("DF321", "ExternalJob transition state is missing")
        with self.state.transaction():
            row = self.state._connection.execute(
                "SELECT * FROM external_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            self._check_expected(row, expected, expected_version)
            current = self._from_row(row)
            if target not in _ALLOWED[expected]:
                raise ExternalJobError("DF322", "illegal ExternalJob transition")
            if expected in _TERMINAL:
                raise ExternalJobError("DF322", "terminal ExternalJob is immutable")
            if provider_job_id is not None and current.provider_job_id not in (None, provider_job_id):
                raise ExternalJobError("DF323", "provider job identity changed")
            next_received = current.received_records if received_records is None else received_records
            if not 0 <= next_received <= current.expected_records:
                raise ExternalJobError("DF327", "received record count is invalid")
            next_response_id = (
                current.response_artifact_id
                if response_artifact_id is None
                else response_artifact_id
            )
            next_response_hash = (
                current.response_artifact_hash
                if response_artifact_hash is None
                else response_artifact_hash
            )
            if (next_response_id is None) != (next_response_hash is None):
                raise ExternalJobError("DF327", "response Artifact binding is incomplete")
            if next_response_id is not None:
                artifact = self.state._connection.execute(
                    "SELECT content_hash FROM artifacts WHERE artifact_id = ?",
                    (next_response_id,),
                ).fetchone()
                if artifact is None or artifact["content_hash"] != next_response_hash:
                    raise ExternalJobError("DF327", "response Artifact binding is invalid")
            if target in {ExternalJobState.PREPARED, ExternalJobState.PENDING} and (
                next_received != 0 or next_response_id is not None
            ):
                raise ExternalJobError("DF327", "pending ExternalJob has response data")
            if target == ExternalJobState.PARTIAL and not (
                next_response_id is not None and 0 < next_received < current.expected_records
            ):
                raise ExternalJobError("DF327", "partial ExternalJob evidence is invalid")
            if target == ExternalJobState.READY and not (
                next_response_id is not None and next_received == current.expected_records
            ):
                raise ExternalJobError("DF327", "ready ExternalJob evidence is invalid")
            if target == ExternalJobState.PARTIAL and next_received < current.received_records:
                raise ExternalJobError("DF327", "partial response shrank")
            if target in {ExternalJobState.IMPORTED, ExternalJobState.INVALID} and expected != ExternalJobState.READY:
                raise ExternalJobError("DF322", "only READY can be finalized")
            if (
                target in {ExternalJobState.IMPORTED, ExternalJobState.INVALID}
                and expected == ExternalJobState.READY
                and (
                    next_response_id != current.response_artifact_id
                    or next_response_hash != current.response_artifact_hash
                    or next_received != current.received_records
                )
            ):
                raise ExternalJobError(
                    "DF327", "terminal ExternalJob response binding changed"
                )
            safe_metadata = current.metadata if metadata is None else _safe_metadata(metadata)
            cursor = self.state._connection.execute(
                """
                UPDATE external_jobs
                SET status = ?, provider_job_id = ?, response_artifact_id = ?,
                    response_artifact_hash = ?, received_records = ?, metadata_json = ?,
                    updated_at = ?, version = version + 1
                WHERE job_id = ? AND status = ? AND version = ?
                """,
                (
                    target.value,
                    provider_job_id if provider_job_id is not None else current.provider_job_id,
                    next_response_id,
                    next_response_hash,
                    next_received,
                    canonical_json(dict(safe_metadata)),
                    utc_now(),
                    job_id,
                    expected.value,
                    expected_version,
                ),
            )
            if cursor.rowcount != 1:
                raise ExternalJobError("DF323", "ExternalJob transition conflict")
        return self.get_job(job_id)

    def create_retry(self, job_id: str) -> ExternalJob:
        with self.state.transaction():
            row = self.state._connection.execute(
                "SELECT * FROM external_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                raise ExternalJobError("DF320", "ExternalJob was not found")
            current = self._from_row(row)
            if current.status not in {ExternalJobState.FAILED, ExternalJobState.INVALID}:
                raise ExternalJobError("DF324", "retry is only allowed from FAILED or INVALID")
            next_attempt = current.attempt + 1
            new_id = f"external-job:{__import__('uuid').uuid4().hex}"
            now = utc_now()
            self.state._connection.execute(
                """
                INSERT INTO external_jobs(
                    job_id, stage_id, batch_identity, attempt,
                    provider_adapter_id, provider_id, model_id, provider_job_id,
                    status, request_artifact_id, request_artifact_hash,
                    response_artifact_id, response_artifact_hash,
                    expected_records, received_records,
                    submission_intent_id, submission_started_at,
                    metadata_json, created_at, updated_at, version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, 'PREPARED', ?, ?, NULL, NULL,
                          ?, 0, NULL, NULL, ?, ?, ?, 1)
                """,
                (
                    new_id,
                    current.stage_id,
                    current.batch_identity,
                    next_attempt,
                    current.provider_adapter_id,
                    current.provider,
                    current.model_id,
                    current.request_artifact_id,
                    current.request_artifact_hash,
                    current.expected_records,
                    canonical_json(dict(current.metadata)),
                    now,
                    now,
                ),
            )
        return self.get_job(new_id)

    def lookup_request_cache(self, request_signature: str) -> RequestCacheEntry | None:
        row = self.state._connection.execute(
            "SELECT * FROM external_request_cache_entries WHERE request_signature = ?",
            (request_signature,),
        ).fetchone()
        return None if row is None else self._cache_from_row(row)

    def register_request_cache(self, entries: Sequence[RequestCacheEntry]) -> None:
        with self.state.transaction():
            for entry in entries:
                values = (
                    entry.request_signature,
                    entry.provider_id,
                    entry.model_id,
                    entry.prompt_id,
                    entry.prompt_version,
                    entry.result_artifact_id,
                    entry.result_artifact_hash,
                    entry.result_request_id,
                    entry.result_ordinal,
                    entry.created_at,
                )
                existing = self.state._connection.execute(
                    "SELECT * FROM external_request_cache_entries WHERE request_signature = ?",
                    (entry.request_signature,),
                ).fetchone()
                if existing is not None:
                    if tuple(existing)[:9] != values[:9]:
                        raise ExternalJobError("DF305", "request cache binding conflicts")
                    continue
                artifact = self.state._connection.execute(
                    "SELECT content_hash FROM artifacts WHERE artifact_id = ?",
                    (entry.result_artifact_id,),
                ).fetchone()
                if artifact is None or artifact["content_hash"] != entry.result_artifact_hash:
                    raise ExternalJobError("DF304", "request cache Artifact is invalid")
                self.state._connection.execute(
                    """
                    INSERT INTO external_request_cache_entries(
                        request_signature, provider_id, model_id, prompt_id,
                        prompt_version, result_artifact_id, result_artifact_hash,
                        result_request_id, result_ordinal, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    values,
                )

    @staticmethod
    def _check_expected(row: Any, expected: ExternalJobState, version: int) -> None:
        if row is None:
            raise ExternalJobError("DF320", "ExternalJob was not found")
        try:
            status = ExternalJobState(row["status"])
        except ValueError as exc:
            raise ExternalJobError("DF321", "ExternalJob state is invalid") from exc
        if status != expected or int(row["version"]) != version:
            raise ExternalJobError("DF323", "ExternalJob transition conflict")

    @staticmethod
    def _from_row(row: Any) -> ExternalJob:
        try:
            metadata = json.loads(row["metadata_json"])
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ExternalJobError("DF321", "ExternalJob metadata is invalid") from exc
        if not isinstance(metadata, dict):
            raise ExternalJobError("DF321", "ExternalJob metadata is invalid")
        try:
            status = ExternalJobState(row["status"])
        except ValueError as exc:
            raise ExternalJobError("DF321", "ExternalJob state is invalid") from exc
        return ExternalJob(
            id=str(row["batch_identity"]),
            job_id=str(row["job_id"]),
            stage_id=str(row["stage_id"]),
            provider=str(row["provider_id"]),
            batch_identity=str(row["batch_identity"]),
            request_artifact_id=str(row["request_artifact_id"]),
            response_artifact_id=row["response_artifact_id"],
            provider_job_id=row["provider_job_id"],
            expected_records=int(row["expected_records"]),
            received_records=int(row["received_records"]),
            attempt=int(row["attempt"]),
            status=status,
            metadata=metadata,
            request_artifact_hash=str(row["request_artifact_hash"]),
            response_artifact_hash=row["response_artifact_hash"],
            provider_adapter_id=str(row["provider_adapter_id"]),
            model_id=str(row["model_id"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            version=int(row["version"]),
            submission_intent_id=row["submission_intent_id"],
            submission_started_at=row["submission_started_at"],
        )

    @staticmethod
    def _cache_from_row(row: Any) -> RequestCacheEntry:
        return RequestCacheEntry(
            request_signature=str(row["request_signature"]),
            provider_id=str(row["provider_id"]),
            model_id=str(row["model_id"]),
            prompt_id=str(row["prompt_id"]),
            prompt_version=str(row["prompt_version"]),
            result_artifact_id=str(row["result_artifact_id"]),
            result_artifact_hash=str(row["result_artifact_hash"]),
            result_request_id=str(row["result_request_id"]),
            result_ordinal=int(row["result_ordinal"]),
            created_at=str(row["created_at"]),
        )
