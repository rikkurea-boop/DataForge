from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any


class ExternalJobState(str, Enum):
    PREPARED = "PREPARED"
    PENDING = "PENDING"
    PARTIAL = "PARTIAL"
    READY = "READY"
    IMPORTED = "IMPORTED"
    INVALID = "INVALID"
    FAILED = "FAILED"


@dataclass
class ExternalJob:
    id: str
    job_id: str
    stage_id: str
    provider: str
    batch_identity: str
    request_artifact_id: str
    response_artifact_id: str | None
    provider_job_id: str | None
    expected_records: int
    received_records: int
    attempt: int
    status: ExternalJobState
    metadata: Mapping[str, Any]
    request_artifact_hash: str = ""
    response_artifact_hash: str | None = None
    provider_adapter_id: str = ""
    model_id: str = ""
    created_at: str = ""
    updated_at: str = ""
    version: int = 1
    submission_intent_id: str | None = None
    submission_started_at: str | None = None
