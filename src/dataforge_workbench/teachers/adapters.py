from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.external_job import ExternalJob

from .models import (
    AdapterAvailability,
    AdapterFailure,
    AdapterPending,
    AdapterReady,
    TeacherRequestArtifact,
)


def _file_rows(path: Path) -> Iterator[Mapping[str, Any]]:
    with path.open("rb") as stream:
        first = stream.readline()
        if not first:
            raise ValueError("response manifest is missing")
        manifest_line = json.loads(first.decode("utf-8"))
        if manifest_line.get("kind") != "response_manifest":
            raise ValueError("response manifest is invalid")
        for raw in stream:
            if not raw.endswith(b"\n") or raw.endswith(b"\r\n"):
                raise ValueError("response file is not canonical NDJSON")
            value = json.loads(raw[:-1].decode("utf-8"))
            if not isinstance(value, dict) or value.get("kind") != "response":
                raise ValueError("response row is invalid")
            response = value.get("response")
            if not isinstance(response, dict):
                raise TypeError("response row is invalid")
            yield response


class ManualFileTeacherAdapter:
    adapter_id = "manual-file"
    provider_id = "manual"
    model_id = "manual"
    network_required = False
    synchronous = False
    idempotency_mode = "guaranteed"

    def __init__(self, response_path: str | Path | None = None):
        self.response_path = None if response_path is None else Path(response_path)
        self.submit_calls = 0
        self.poll_calls = 0

    def availability(self) -> AdapterAvailability:
        return AdapterAvailability(True)

    def submit(self, request: TeacherRequestArtifact, *, batch_identity: str, attempt: int, idempotency_key: str):
        del request, batch_identity, attempt, idempotency_key
        self.submit_calls += 1
        return AdapterPending(metadata={"handoff": "manual-file"})

    def resume_submission(self, job: ExternalJob, *, idempotency_key: str):
        del idempotency_key
        return self.poll(job)

    def poll(self, job: ExternalJob):
        del job
        self.poll_calls += 1
        if self.response_path is None or not self.response_path.is_file():
            return AdapterPending(metadata={"handoff": "manual-file"})
        try:
            return AdapterReady(rows=_file_rows(self.response_path))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return AdapterFailure("DF353")


class LocalTeacherAdapter:
    adapter_id = "local-reference"
    provider_id = "local"
    model_id = "reference-v1"
    network_required = False
    synchronous = True
    idempotency_mode = "guaranteed"

    def __init__(self, store: ArtifactStore | None = None):
        self.store = store

    def availability(self) -> AdapterAvailability:
        return AdapterAvailability(True)

    def _rows(self, request: TeacherRequestArtifact):
        from .wire import iter_request_sections

        if self.store is None:
            raise ValueError("LocalTeacherAdapter requires an ArtifactStore")
        for section, line in iter_request_sections(self.store, request.ref):
            if section != "request":
                continue
            payload = line["request"]["payload"]
            yield {
                "request_id": line["request"]["request_id"],
                "output": payload["content"],
                "metadata": {},
            }

    def submit(self, request: TeacherRequestArtifact, *, batch_identity: str, attempt: int, idempotency_key: str):
        del batch_identity, attempt, idempotency_key
        # The stage attaches the store on the immutable DTO at coordinator boundary.
        return AdapterReady(rows=self._rows(request))

    def resume_submission(self, job: ExternalJob, *, idempotency_key: str):
        del job, idempotency_key
        return AdapterFailure("DF352")

    def poll(self, job: ExternalJob):
        del job
        return AdapterFailure("DF352")
