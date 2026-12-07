from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.diagnostic import JsonValue
from dataforge_workbench.domain.external_job import ExternalJob
from dataforge_workbench.media.models import RecordArtifact


@dataclass(frozen=True)
class TeacherRequestConfig:
    provider_id: str
    model_id: str
    prompt_id: str
    prompt_version: str
    request_config: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("provider_id", "model_id", "prompt_id", "prompt_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.request_config, Mapping):
            raise TypeError("request_config must be a mapping")
        try:
            json.dumps(self.request_config, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("request_config must be JSON-safe") from exc
        self._reject_secret_keys(self.request_config)

    @staticmethod
    def _reject_secret_keys(value: object) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                if re.search(
                    r"(?:password|secret|token|api[_-]?key|authorization|cookie|credential)",
                    str(key),
                    re.IGNORECASE,
                ):
                    raise ValueError("request_config cannot contain secret fields")
                TeacherRequestConfig._reject_secret_keys(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                TeacherRequestConfig._reject_secret_keys(child)


@dataclass(frozen=True)
class TeacherImportConfig:
    strict: bool = True


@dataclass(frozen=True)
class TeacherRequestArtifact:
    artifact: Artifact
    ref: ArtifactRef
    batch_identity: str
    expected_count: int
    provider_id: str
    model_id: str
    prompt_id: str
    prompt_version: str


@dataclass(frozen=True)
class TeacherResponseArtifact:
    artifact: Artifact
    ref: ArtifactRef
    batch_identity: str
    attempt: int
    received_count: int
    provider_adapter_id: str
    provider_id: str
    model_id: str
    prompt_id: str
    prompt_version: str


@dataclass(frozen=True)
class TeacherResult:
    request_id: str
    source_record_id: str
    output: JsonValue
    provider_id: str
    model_id: str
    prompt_id: str
    prompt_version: str
    request_artifact_id: str
    request_artifact_hash: str
    response_artifact_id: str
    response_artifact_hash: str
    batch_identity: str
    attempt: int
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class TeacherResultArtifact:
    artifact: Artifact
    ref: ArtifactRef
    result_count: int
    batch_identity: str
    attempt: int


@dataclass(frozen=True)
class TeacherImportInput:
    request: TeacherRequestArtifact
    response: TeacherResponseArtifact
    job: ExternalJob


@dataclass(frozen=True)
class AdapterAvailability:
    available: bool
    reason: str | None = None


@dataclass(frozen=True)
class AdapterPending:
    provider_job_id: str | None = None
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class AdapterPartial:
    rows: Iterable[Mapping[str, Any]]
    provider_job_id: str | None = None
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class AdapterReady:
    rows: Iterable[Mapping[str, Any]]
    provider_job_id: str | None = None
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class AdapterFailure:
    diagnostic_code: str = "DF351"
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class AdapterAmbiguous:
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)


AdapterSubmitResult = AdapterPending | AdapterPartial | AdapterReady | AdapterFailure | AdapterAmbiguous
AdapterProgressResult = AdapterPartial | AdapterReady | AdapterFailure | AdapterAmbiguous | AdapterPending


class ExternalTeacherAdapter(Protocol):
    adapter_id: str
    provider_id: str
    model_id: str
    network_required: bool
    synchronous: bool
    idempotency_mode: Literal["guaranteed", "reconcilable", "none"]

    def availability(self) -> AdapterAvailability: ...

    def submit(
        self,
        request: TeacherRequestArtifact,
        *,
        batch_identity: str,
        attempt: int,
        idempotency_key: str,
    ) -> AdapterSubmitResult: ...

    def resume_submission(
        self,
        job: ExternalJob,
        *,
        idempotency_key: str,
    ) -> AdapterSubmitResult: ...

    def poll(self, job: ExternalJob) -> AdapterProgressResult: ...


@dataclass(frozen=True)
class ExternalTeacherInput:
    request: TeacherRequestArtifact
    job: ExternalJob


def artifact_for_request(value: TeacherRequestArtifact | RecordArtifact) -> Artifact:
    return value.artifact


def artifact_ref_for_request(value: TeacherRequestArtifact | RecordArtifact) -> ArtifactRef:
    return value.ref


def response_path(value: str | Path | None) -> Path | None:
    return None if value is None else Path(value)
