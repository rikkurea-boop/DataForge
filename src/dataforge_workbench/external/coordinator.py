from __future__ import annotations

import hashlib
import json
import tempfile
import uuid
from collections.abc import Iterable, Mapping
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.external_job import ExternalJob, ExternalJobState
from dataforge_workbench.state.external import (
    ExternalJobError,
    ExternalJobRepository,
    RequestCacheEntry,
    TemporaryExternalIndex,
)
from dataforge_workbench.state.repository import (
    SQLiteStateRepository,
    StateError,
    canonical_json,
    utc_now,
)
from dataforge_workbench.teachers.models import (
    AdapterAmbiguous,
    AdapterFailure,
    AdapterPartial,
    AdapterPending,
    AdapterReady,
    ExternalTeacherAdapter,
    TeacherImportInput,
    TeacherRequestArtifact,
    TeacherResponseArtifact,
    TeacherResultArtifact,
)
from dataforge_workbench.teachers.stages import TeacherImportStage
from dataforge_workbench.teachers.wire import (
    MEDIA_TYPE,
    RESPONSE_SCHEMA,
    RESULT_SCHEMA,
    iter_json_lines,
    iter_request_sections,
    iter_response_rows,
)


def submission_id(batch_identity: str, attempt: int, adapter_id: str) -> str:
    payload = {
        "schema": "dataforge.teacher-submit.v1",
        "batch_identity": batch_identity,
        "attempt": attempt,
        "provider_adapter_id": adapter_id,
    }
    return "teacher-submit:sha256:" + hashlib.sha256(
        canonical_json(payload).encode("utf-8")
    ).hexdigest()


class ExternalJobCoordinator:
    """Execution-owned M6 orchestration around the narrow state repository."""

    def __init__(
        self,
        repository: ExternalJobRepository,
        store: ArtifactStore,
        adapter: ExternalTeacherAdapter,
        *,
        state: SQLiteStateRepository | None = None,
    ):
        self.repository = repository
        self.store = store
        self.adapter = adapter
        self.state = state or getattr(repository, "state", None)
        if self.state is None:
            raise TypeError("ExternalJobCoordinator requires a state repository")
        if hasattr(adapter, "store"):
            adapter.store = store

    @staticmethod
    def _safe_adapter_call(code: str, message: str, callback):
        try:
            return callback()
        except ExternalJobError:
            raise
        except Exception:  # noqa: BLE001 - provider boundary must not leak raw errors
            raise ExternalJobError(code, message) from None

    def prepare(self, request: TeacherRequestArtifact, *, stage_id: str = "dataforge.teachers.ExternalTeacherStage@1") -> ExternalJob:
        metadata = {
            "prompt_id": request.prompt_id,
            "prompt_version": request.prompt_version,
            "request_config": request.artifact.metadata.get("request_config", {}),
        }
        return self.repository.create_attempt(
            batch_identity=request.batch_identity,
            stage_id=stage_id,
            provider_adapter_id=self.adapter.adapter_id,
            provider_id=self.adapter.provider_id,
            model_id=self.adapter.model_id,
            request_artifact_id=request.artifact.artifact_id,
            request_artifact_hash=request.ref.content_hash,
            expected_records=request.expected_count,
            metadata=metadata,
        )

    def run_once(
        self,
        request: TeacherRequestArtifact,
        job: ExternalJob | None = None,
    ) -> ExternalJob | TeacherResponseArtifact:
        current = job or self.repository.get_latest_attempt(request.batch_identity)
        if current is None:
            current = self.prepare(request)
        else:
            current = self.repository.get_job(current.job_id)

        if (
            current.batch_identity != request.batch_identity
            or current.request_artifact_id != request.artifact.artifact_id
            or current.request_artifact_hash != request.ref.content_hash
            or current.expected_records != request.expected_count
        ):
            raise ExternalJobError(
                "DF324",
                "ExternalJob does not match current teacher request",
            )

        if current.status == ExternalJobState.READY:
            return self.response_for_job(current)
        if current.status == ExternalJobState.IMPORTED:
            return current
        if current.status in {ExternalJobState.FAILED, ExternalJobState.INVALID}:
            raise ExternalJobError("DF324", "terminal ExternalJob requires explicit retry")

        if current.status == ExternalJobState.PREPARED:
            cached = self._all_cache_hit_response(request, current)
            if cached is not None:
                response = cached
                self.repository.transition(
                    current.job_id,
                    expected_status=current.status,
                    expected_version=current.version,
                    target_status=ExternalJobState.READY,
                    response_artifact_id=response.artifact.artifact_id,
                    response_artifact_hash=response.ref.content_hash,
                    received_records=response.received_count,
                    metadata=dict(current.metadata),
                )
                return self.repository.get_job(current.job_id)

        availability = self._safe_adapter_call(
            "DF350",
            "teacher adapter availability check failed",
            self.adapter.availability,
        )
        if not availability.available:
            raise ExternalJobError("DF350", "teacher adapter is unavailable")

        if current.status == ExternalJobState.PREPARED:
            key = submission_id(current.batch_identity, current.attempt, self.adapter.adapter_id)
            if current.submission_intent_id is None:
                if self.adapter.idempotency_mode == "none":
                    raise ExternalJobError(
                        "DF326", "submission is ambiguous and not reconcilable"
                    )
                current = self.repository.record_submission_intent(
                    current.job_id,
                    expected_status=current.status,
                    expected_version=current.version,
                    submission_intent_id=key,
                )
                outcome = self._safe_adapter_call(
                    "DF351",
                    "teacher adapter submission failed",
                    lambda: self.adapter.submit(
                        request,
                        batch_identity=current.batch_identity,
                        attempt=current.attempt,
                        idempotency_key=key,
                    ),
                )
            elif self.adapter.idempotency_mode == "guaranteed":
                outcome = self._safe_adapter_call(
                    "DF351",
                    "teacher adapter submission failed",
                    lambda: self.adapter.submit(
                        request,
                        batch_identity=current.batch_identity,
                        attempt=current.attempt,
                        idempotency_key=key,
                    ),
                )
            elif self.adapter.idempotency_mode == "reconcilable":
                outcome = self._safe_adapter_call(
                    "DF352",
                    "teacher adapter resume failed",
                    lambda: self.adapter.resume_submission(
                        current, idempotency_key=key
                    ),
                )
            else:
                raise ExternalJobError("DF326", "submission is ambiguous and not reconcilable")
        else:
            outcome = self._safe_adapter_call(
                "DF352",
                "teacher adapter poll failed",
                lambda: self.adapter.poll(current),
            )
        return self._apply_outcome(request, current, outcome)

    def import_ready(
        self,
        request: TeacherRequestArtifact,
        job: ExternalJob | None = None,
    ) -> TeacherResultArtifact | ExternalJob:
        current = job or self.repository.get_latest_attempt(request.batch_identity)
        if current is None:
            raise ExternalJobError("DF320", "ExternalJob was not found")
        current = self.repository.get_job(current.job_id)
        if current.status == ExternalJobState.IMPORTED:
            return current
        if current.status != ExternalJobState.READY:
            raise ExternalJobError("DF389", "only READY ExternalJob can be imported")
        response = self.response_for_job(current)
        result = next(
            TeacherImportStage(self.store).process(
                [TeacherImportInput(request=request, response=response, job=current)],
                __import__("dataforge_workbench.pipeline.stage", fromlist=["StageContext"]).StageContext(),
            )
        )
        self.state.register_artifact(result.artifact)
        imported = self.repository.transition(
            current.job_id,
            expected_status=ExternalJobState.READY,
            expected_version=current.version,
            target_status=ExternalJobState.IMPORTED,
            metadata=dict(current.metadata),
        )
        self._register_result_cache(request, imported, result)
        return result

    def retry(self, job_id: str) -> ExternalJob:
        return self.repository.create_retry(job_id)

    def response_for_job(self, job: ExternalJob) -> TeacherResponseArtifact:
        if job.response_artifact_id is None or job.response_artifact_hash is None:
            raise ExternalJobError("DF327", "ExternalJob has no response Artifact")
        artifact = self.state.get_artifact(job.response_artifact_id)
        if artifact.content_hash != job.response_artifact_hash or not self.store.exists(
            ArtifactRef(job.response_artifact_id, job.response_artifact_hash)
        ):
            raise ExternalJobError("DF327", "response Artifact is unavailable")
        provenance = dict(artifact.provenance)
        metadata = dict(artifact.metadata)
        return TeacherResponseArtifact(
            artifact=artifact,
            ref=ArtifactRef(artifact.artifact_id, artifact.content_hash),
            batch_identity=job.batch_identity,
            attempt=job.attempt,
            received_count=job.received_records,
            provider_adapter_id=job.provider_adapter_id,
            provider_id=job.provider,
            model_id=job.model_id,
            prompt_id=str(metadata.get("prompt_id", provenance.get("prompt_id", ""))),
            prompt_version=str(metadata.get("prompt_version", provenance.get("prompt_version", ""))),
        )

    def _apply_outcome(self, request: TeacherRequestArtifact, job: ExternalJob, outcome: Any) -> ExternalJob:
        if isinstance(outcome, AdapterAmbiguous):
            return self.repository.get_job(job.job_id)
        if isinstance(outcome, AdapterFailure):
            return self.repository.transition(
                job.job_id,
                expected_status=job.status,
                expected_version=job.version,
                target_status=ExternalJobState.FAILED,
                metadata=dict(job.metadata),
            )
        if isinstance(outcome, AdapterPending):
            target = ExternalJobState.PENDING
            if job.status == target:
                return self.repository.get_job(job.job_id)
            return self.repository.transition(
                job.job_id,
                expected_status=job.status,
                expected_version=job.version,
                target_status=target,
                provider_job_id=outcome.provider_job_id,
                metadata=dict(job.metadata),
            )
        if not isinstance(outcome, (AdapterPartial, AdapterReady)):
            raise ExternalJobError("DF399", "adapter returned an unsupported outcome")
        response = self._publish_response(request, job, outcome.rows)
        if job.status == ExternalJobState.PARTIAL and not self._is_cumulative(job, response):
            raise ExternalJobError("DF353", "partial response is not cumulative")
        complete = response.received_count == job.expected_records
        if job.status == ExternalJobState.PREPARED and not complete:
            # A submit action may acknowledge a remote partial response only as
            # durable pending; the next invocation polls and binds the snapshot.
            return self.repository.transition(
                job.job_id,
                expected_status=job.status,
                expected_version=job.version,
                target_status=ExternalJobState.PENDING,
                provider_job_id=outcome.provider_job_id,
                metadata=dict(job.metadata),
            )
        target = ExternalJobState.READY if complete else ExternalJobState.PARTIAL
        return self.repository.transition(
            job.job_id,
            expected_status=job.status,
            expected_version=job.version,
            target_status=target,
            provider_job_id=outcome.provider_job_id,
            response_artifact_id=response.artifact.artifact_id,
            response_artifact_hash=response.ref.content_hash,
            received_records=response.received_count,
            metadata=dict(job.metadata),
        )

    def _publish_response(
        self,
        request: TeacherRequestArtifact,
        job: ExternalJob,
        rows: Iterable[Mapping[str, Any]],
    ) -> TeacherResponseArtifact:
        with tempfile.TemporaryFile(mode="w+b") as temp_spool:
            count = 0
            with TemporaryExternalIndex() as index:
                expected_ordinal = 0
                for section, line in iter_request_sections(self.store, request.ref):
                    if section != "expected":
                        continue
                    if not index.add_expected(
                        str(line["request_id"]),
                        str(line["source_record_id"]),
                        expected_ordinal,
                    ):
                        raise ExternalJobError("DF301", "request expected IDs are invalid")
                    expected_ordinal += 1
                for row in rows:
                    if not isinstance(row, Mapping) or not isinstance(row.get("request_id"), str):
                        raise ExternalJobError("DF353", "adapter response row is invalid")
                    request_id = row["request_id"]
                    try:
                        output = json.loads(canonical_json(row.get("output")))
                        metadata = json.loads(canonical_json(row.get("metadata", {})))
                    except (TypeError, ValueError) as exc:
                        raise ExternalJobError("DF353", "adapter response is not JSON-safe") from exc
                    if not isinstance(metadata, dict):
                        raise ExternalJobError("DF353", "adapter response metadata is invalid")
                    raw = (
                        canonical_json(
                            {
                                "kind": "response",
                                "response": {
                                    "request_id": request_id,
                                    "output": output,
                                    "metadata": metadata,
                                },
                            }
                        )
                        + "\n"
                    ).encode("utf-8")
                    if not index.add_seen(request_id):
                        raise ExternalJobError("DF353", "adapter response has duplicate IDs")
                    temp_spool.write(raw)
                    if not index.add_received(request_id, temp_spool.tell() - len(raw), len(raw)):
                        raise ExternalJobError("DF353", "adapter response has duplicate IDs")
                    if index.has_unknown_received():
                        raise ExternalJobError("DF353", "adapter response has an unknown ID")
                    count += 1
                if count > job.expected_records:
                    raise ExternalJobError("DF353", "adapter response count is too large")
            temp = self.store.put_temp()
            manifest = {
                "batch_identity": job.batch_identity,
                "attempt": job.attempt,
                "provider_adapter_id": self.adapter.adapter_id,
                "provider_id": request.provider_id,
                "model_id": request.model_id,
                "prompt_id": request.prompt_id,
                "prompt_version": request.prompt_version,
                "request_artifact_id": request.artifact.artifact_id,
                "request_artifact_hash": request.ref.content_hash,
                "received_count": count,
            }
            temp.write((canonical_json({"kind": "response_manifest", "manifest": manifest}) + "\n").encode("utf-8"))
            temp_spool.seek(0)
            while True:
                chunk = temp_spool.read(1024 * 1024)
                if not chunk:
                    break
                temp.write(chunk)
            temp.close()
            artifact_id = f"teacher-response-artifact:{uuid.uuid4()}"
            ref = self.store.publish_atomic(temp, artifact_id=artifact_id)
        artifact = Artifact(
            artifact_id=ref.artifact_id,
            content_hash=ref.content_hash,
            size_bytes=self.store.stat(ref).size_bytes,
            media_type=MEDIA_TYPE,
            schema_id=RESPONSE_SCHEMA,
            schema_version="1",
            metadata={
                "batch_identity": job.batch_identity,
                "attempt": job.attempt,
                "received_count": count,
                "provider_id": request.provider_id,
                "model_id": request.model_id,
                "prompt_id": request.prompt_id,
                "prompt_version": request.prompt_version,
            },
            provenance={
                "request_artifact_id": request.artifact.artifact_id,
                "request_artifact_hash": request.ref.content_hash,
                "provider_adapter_id": self.adapter.adapter_id,
                "contract": "m6-teacher-response-v1",
            },
        )
        self.state.register_artifact(artifact)
        response = TeacherResponseArtifact(
                artifact=artifact,
                ref=ref,
                batch_identity=job.batch_identity,
                attempt=job.attempt,
                received_count=count,
                provider_adapter_id=self.adapter.adapter_id,
                provider_id=request.provider_id,
                model_id=request.model_id,
                prompt_id=request.prompt_id,
                prompt_version=request.prompt_version,
            )
        return response

    def _all_cache_hit_response(self, request: TeacherRequestArtifact, job: ExternalJob):
        expected: list[tuple[str, str]] = []
        for section, line in iter_request_sections(self.store, request.ref):
            if section == "expected":
                expected.append((str(line["request_id"]), str(line["request_signature"])))
        cached: dict[str, Mapping[str, Any]] = {}
        for request_key, signature in expected:
            entry = self.repository.lookup_request_cache(signature)
            if entry is None or not self._cache_artifact_valid(entry):
                return None
            for ordinal, line in enumerate(
                iter_json_lines(self.store, ArtifactRef(entry.result_artifact_id, entry.result_artifact_hash))
            ):
                if (
                    line.get("request_id") == request_key
                    and ordinal == entry.result_ordinal
                    and line.get("provider_id") == request.provider_id
                    and line.get("model_id") == request.model_id
                    and line.get("prompt_id") == request.prompt_id
                    and line.get("prompt_version") == request.prompt_version
                ):
                    cached[request_key] = line
                    break
            if request_key not in cached:
                return None
        rows = (
            {
                "request_id": request_key,
                "output": cached[request_key].get("output"),
                "metadata": cached[request_key].get("metadata", {}),
            }
            for request_key, _signature in expected
        )
        return self._publish_response(request, job, rows)

    def _is_cumulative(self, job: ExternalJob, response: TeacherResponseArtifact) -> bool:
        if job.response_artifact_id is None or job.response_artifact_hash is None:
            return True
        try:
            old_rows = iter_response_rows(
                self.store,
                ArtifactRef(job.response_artifact_id, job.response_artifact_hash),
            )[1]
            new_rows = iter_response_rows(self.store, response.ref)[1]
            old = {
                str(row["request_id"]): canonical_json(dict(row))
                for row in old_rows
            }
            new = {
                str(row["request_id"]): canonical_json(dict(row))
                for row in new_rows
            }
            return all(request_key in new and new[request_key] == value for request_key, value in old.items())
        except (OSError, TypeError, ValueError, KeyError):
            return False

    def _cache_artifact_valid(self, entry: RequestCacheEntry) -> bool:
        ref = ArtifactRef(entry.result_artifact_id, entry.result_artifact_hash)
        try:
            artifact = self.state.get_artifact(entry.result_artifact_id)
            return (
                artifact.content_hash == entry.result_artifact_hash
                and artifact.schema_id == RESULT_SCHEMA
                and artifact.schema_version == "1"
                and self.store.exists(ref)
                and self.store.hash(ref) == ref.content_hash
            )
        except (OSError, StateError, ValueError):
            return False

    def _register_result_cache(self, request: TeacherRequestArtifact, job: ExternalJob, result: TeacherResultArtifact) -> None:
        entries: list[RequestCacheEntry] = []
        for ordinal, line in enumerate(iter_json_lines(self.store, result.ref)):
            request_key = line.get("request_id")
            if not isinstance(request_key, str):
                raise ExternalJobError("DF386", "result Artifact request ID is invalid")
            signature = None
            for section, expected in iter_request_sections(self.store, request.ref):
                if section == "expected" and expected.get("request_id") == request_key:
                    signature = expected.get("request_signature")
                    break
            if not isinstance(signature, str):
                raise ExternalJobError("DF386", "result Artifact request binding is invalid")
            entries.append(
                RequestCacheEntry(
                    request_signature=signature,
                    provider_id=job.provider,
                    model_id=job.model_id,
                    prompt_id=request.prompt_id,
                    prompt_version=request.prompt_version,
                    result_artifact_id=result.artifact.artifact_id,
                    result_artifact_hash=result.ref.content_hash,
                    result_request_id=request_key,
                    result_ordinal=ordinal,
                    created_at=utc_now(),
                )
            )
        self.repository.register_request_cache(entries)
