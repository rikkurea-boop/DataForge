"""Budget-capped automatic optimization loop with history export (DF-054)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataforge_workbench.security.paths import atomic_write_text


@dataclass(frozen=True)
class BudgetCap:
    max_wall_seconds: float
    max_memory_mb: float
    max_trials: int

    def __post_init__(self) -> None:
        if self.max_wall_seconds <= 0:
            raise ValueError("max_wall_seconds must be > 0")
        if self.max_memory_mb <= 0:
            raise ValueError("max_memory_mb must be > 0")
        if self.max_trials <= 0:
            raise ValueError("max_trials must be > 0")


class BudgetOptimizer:
    """Runs trials until completion or the first configured cap triggers."""

    def __init__(self, cap: BudgetCap) -> None:
        self.cap = cap
        self.history: list[dict[str, Any]] = []
        self.stop_reason: str = "not_run"
        self.best_trial: dict[str, Any] | None = None

    def run(
        self,
        candidates: Sequence[dict[str, Any]],
        evaluate_fn: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> dict[str, Any]:
        start_time = clock_fn()
        self.history = []
        self.best_trial = None
        self.stop_reason = "completed"

        for idx, candidate in enumerate(candidates):
            if idx >= self.cap.max_trials:
                self.stop_reason = "max_trials"
                break
            elapsed = clock_fn() - start_time
            if elapsed >= self.cap.max_wall_seconds:
                self.stop_reason = "max_wall_seconds"
                break

            outcome = evaluate_fn(candidate)
            peak_memory_mb = float(outcome.get("peak_memory_mb", 0.0))
            score = float(outcome["score"])
            elapsed_after = clock_fn() - start_time
            within_memory = peak_memory_mb <= self.cap.max_memory_mb

            record = {
                "trial_index": idx,
                "candidate": dict(candidate),
                "score": score,
                "peak_memory_mb": peak_memory_mb,
                "elapsed_seconds": round(elapsed_after, 6),
                "accepted": within_memory,
            }
            self.history.append(record)

            if not within_memory:
                self.stop_reason = "max_memory_mb"
                break
            if self.best_trial is None or score > self.best_trial["score"]:
                self.best_trial = record
            if elapsed_after >= self.cap.max_wall_seconds and idx + 1 < len(candidates):
                self.stop_reason = "max_wall_seconds"
                break

        return {
            "schema_version": 1,
            "stop_reason": self.stop_reason,
            "trials_run": len(self.history),
            "best_trial": self.best_trial,
            "history": list(self.history),
            "caps": {
                "max_wall_seconds": self.cap.max_wall_seconds,
                "max_memory_mb": self.cap.max_memory_mb,
                "max_trials": self.cap.max_trials,
            },
        }

    def export_history(self, path: Path | str) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "stop_reason": self.stop_reason,
            "trials_run": len(self.history),
            "best_trial": self.best_trial,
            "history": self.history,
            "caps": {
                "max_wall_seconds": self.cap.max_wall_seconds,
                "max_memory_mb": self.cap.max_memory_mb,
                "max_trials": self.cap.max_trials,
            },
        }
        atomic_write_text(out_path, json.dumps(payload, indent=2, sort_keys=True))
        return out_path
