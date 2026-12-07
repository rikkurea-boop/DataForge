from enum import StrEnum


class ConnectorErrorKind(StrEnum):
    UNSUPPORTED_CONNECTOR = "UNSUPPORTED_CONNECTOR"
    DUPLICATE_CONNECTOR = "DUPLICATE_CONNECTOR"
    OPTIONAL_DEPENDENCY_MISSING = "OPTIONAL_DEPENDENCY_MISSING"
    SOURCE_NOT_FOUND = "SOURCE_NOT_FOUND"
    SOURCE_UNSUPPORTED = "SOURCE_UNSUPPORTED"
    ENTRY_SKIPPED = "ENTRY_SKIPPED"
    MATERIALIZATION_FAILED = "MATERIALIZATION_FAILED"
    SOURCE_CHANGED = "SOURCE_CHANGED"
    SOURCE_ARTIFACT_INVALID = "SOURCE_ARTIFACT_INVALID"
    SOURCE_HISTORY_CONFLICT = "SOURCE_HISTORY_CONFLICT"
    SOURCE_LOCK_BUSY = "SOURCE_LOCK_BUSY"
    SOURCE_STATE_INVALID = "SOURCE_STATE_INVALID"
    SOURCE_IDENTITY_COLLISION = "SOURCE_IDENTITY_COLLISION"
    VERSION_CONTENT_MISMATCH = "VERSION_CONTENT_MISMATCH"
    INTERNAL = "INTERNAL"


class ConnectorError(RuntimeError):
    def __init__(
        self,
        kind: ConnectorErrorKind,
        safe_summary: str,
        *,
        diagnostic_code: str | None = None,
    ):
        self.kind = kind
        self.safe_summary = safe_summary
        self.diagnostic_code = diagnostic_code
        super().__init__(safe_summary)

    def __repr__(self) -> str:
        return f"ConnectorError(kind={self.kind.value!r}, safe_summary={self.safe_summary!r})"

    def __str__(self) -> str:
        return f"{self.kind.value}: {self.safe_summary}"
