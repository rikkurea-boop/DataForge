"""Suite-wide and per-sample work budgets for JSON Schema evaluation."""

from __future__ import annotations

from .models import StudioError


class SchemaWorkBudget:
    """Bounding counter preventing adversarial JSON Schema nesting/array blowups across a suite."""

    def __init__(self, *, max_suite_ops: int = 500_000, max_sample_ops: int = 10_000) -> None:
        self.max_suite_ops = max_suite_ops
        self.max_sample_ops = max_sample_ops
        self.suite_remaining = max_suite_ops
        self.sample_remaining = max_sample_ops

    def begin_sample(self) -> None:
        """Reset the per-sample budget while preserving suite-wide remaining work."""
        self.sample_remaining = self.max_sample_ops

    def charge(self, ops: int = 1) -> None:
        """Consume *ops* work units and fail closed with DF618 if either budget is exhausted."""
        self.sample_remaining -= ops
        self.suite_remaining -= ops
        if self.sample_remaining < 0 or self.suite_remaining < 0:
            raise StudioError("DF618", "JSON schema evaluation exceeds the work limit")
