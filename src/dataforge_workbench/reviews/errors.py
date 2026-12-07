from enum import Enum


class ReviewErrorKind(str, Enum):
    ADAPTER_UNAVAILABLE = "ADAPTER_UNAVAILABLE"
    CONFIG_INVALID = "CONFIG_INVALID"
    AUTH_FAILED = "AUTH_FAILED"
    PUSH_FAILED = "PUSH_FAILED"
    PUSH_OUTCOME_UNCERTAIN = "PUSH_OUTCOME_UNCERTAIN"
    PULL_FAILED = "PULL_FAILED"
    UNKNOWN_IDENTITY = "UNKNOWN_IDENTITY"
    RESPONSE_STALE = "RESPONSE_STALE"
    RESPONSE_DUPLICATE = "RESPONSE_DUPLICATE"
    INVALID_RESPONSE = "INVALID_RESPONSE"
    MISSING_IDS = "MISSING_IDS"
    DUPLICATE_IDS = "DUPLICATE_IDS"
    UNKNOWN_IDS = "UNKNOWN_IDS"
    DECISION_CONFLICT = "DECISION_CONFLICT"


class ReviewError(ValueError):
    def __init__(self, kind: ReviewErrorKind, safe_summary: str):
        self.kind = kind
        self.safe_summary = safe_summary
        super().__init__(safe_summary)

    @property
    def diagnostic_code(self) -> str:
        return {
            ReviewErrorKind.ADAPTER_UNAVAILABLE: "DF482",
            ReviewErrorKind.CONFIG_INVALID: "DF483",
            ReviewErrorKind.AUTH_FAILED: "DF484",
            ReviewErrorKind.PUSH_FAILED: "DF485",
            ReviewErrorKind.PUSH_OUTCOME_UNCERTAIN: "DF486",
            ReviewErrorKind.INVALID_RESPONSE: "DF487",
            ReviewErrorKind.MISSING_IDS: "DF487",
            ReviewErrorKind.UNKNOWN_IDENTITY: "DF488",
            ReviewErrorKind.UNKNOWN_IDS: "DF488",
            ReviewErrorKind.RESPONSE_STALE: "DF489",
            ReviewErrorKind.RESPONSE_DUPLICATE: "DF490",
            ReviewErrorKind.DUPLICATE_IDS: "DF490",
            ReviewErrorKind.PULL_FAILED: "DF491",
            ReviewErrorKind.DECISION_CONFLICT: "DF489",
        }[self.kind]

    def __repr__(self) -> str:
        return f"ReviewError(kind={self.kind.value!r}, safe_summary={self.safe_summary!r})"

    def __str__(self) -> str:
        return f"{self.kind.value}: {self.safe_summary}"
