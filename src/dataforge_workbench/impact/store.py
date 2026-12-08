"""Workspace SQLite persistence for Forge Impact records."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from dataforge_workbench.state.repository import (
    DatabaseConnection,
    DatabaseRow,
    SQLiteStateRepository,
)
from dataforge_workbench.studio.models import _workspace_dir

from .models import (
    ImpactArtifact,
    ImpactComparison,
    ImpactError,
    ImpactEvalRun,
    ImpactEvalSample,
    LoraSweepRecord,
)

IMPACT_MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def _record_json(record: Any, *columns: str) -> str:
    payload = record.to_dict()
    for column in columns:
        del payload[column]
    return json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _validate_scale(scale: float) -> float:
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise ImpactError("DF701", "LoRA scale must be finite and non-negative")
    try:
        if math.isfinite(scale) and scale >= 0:
            return float(scale)
    except OverflowError:
        pass
    raise ImpactError("DF701", "LoRA scale must be finite and non-negative")


def _artifact_from_row(row: DatabaseRow) -> ImpactArtifact:
    return ImpactArtifact.from_dict({
        **json.loads(row["record_json"]),
        "lora_scale": row["lora_scale"],
        "adapter_enabled": bool(row["adapter_enabled"]),
    })


def _eval_from_row(row: DatabaseRow) -> ImpactEvalRun:
    return ImpactEvalRun.from_dict({
        **json.loads(row["record_json"]),
        "stale": bool(row["stale"]),
        "stale_reason": row["stale_reason"],
    })


class ImpactStore:
    """Persist impact records and invalidate evaluations beside state changes."""

    def __init__(self, state_repo: SQLiteStateRepository, *, owns_repo: bool = False) -> None:
        self.state_repo = state_repo
        self._owns_repo = owns_repo
        self._connection = state_repo._connection

    @classmethod
    def for_workspace(cls, workspace: str | Path) -> Self:
        repo = SQLiteStateRepository(
            _workspace_dir(workspace) / "studio" / "impact.sqlite", migrations_dir=IMPACT_MIGRATIONS_DIR,
        )
        return cls(repo, owns_repo=True)

    def close(self) -> None:
        if self._owns_repo:
            self.state_repo.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Iterator[DatabaseConnection]:
        # A sweep publishes all of its transitions and its record in one write.
        if self._connection.in_transaction:
            yield self._connection
        else:
            with self.state_repo.transaction() as connection:
                yield connection

    def register_artifact(self, artifact: ImpactArtifact) -> ImpactArtifact:
        with self.state_repo.transaction() as connection:
            registered = self.find_artifact_by_digest(artifact.content_digest)
            if registered is None:
                connection.execute(
                    "INSERT INTO impact_artifacts VALUES (?, ?, ?, ?, ?, ?)",
                    (artifact.artifact_id, artifact.content_digest, artifact.lora_scale, artifact.adapter_enabled,
                     artifact.created_at, _record_json(artifact, "lora_scale", "adapter_enabled")),
                )
                registered = artifact
            elif (
                registered.artifact_kind != artifact.artifact_kind
                or registered.model_family != artifact.model_family
                or (artifact.base_artifact_id and registered.base_artifact_id not in (None, artifact.base_artifact_id))
            ):
                raise ImpactError("DF701", "Artifact content is already registered with a different kind, family, or base")
            elif artifact.base_artifact_id and registered.base_artifact_id is None:
                registered = replace(registered, base_artifact_id=artifact.base_artifact_id)
                connection.execute(
                    "UPDATE impact_artifacts SET record_json = ? WHERE artifact_id = ?",
                    (_record_json(registered, "lora_scale", "adapter_enabled"), registered.artifact_id),
                )
                self.mark_eval_runs_stale(registered.artifact_id, "base_artifact_changed")

            source = connection.execute(
                "SELECT artifact_id FROM impact_artifact_sources WHERE source_path = ?", (artifact.source_path,),
            ).fetchone()
            if source is not None and source["artifact_id"] != registered.artifact_id:
                self.mark_eval_runs_stale(source["artifact_id"], "artifact_content_changed")
            connection.execute(
                """INSERT INTO impact_artifact_sources(source_path, artifact_id) VALUES (?, ?)
                   ON CONFLICT(source_path) DO UPDATE SET artifact_id = excluded.artifact_id""",
                (artifact.source_path, registered.artifact_id),
            )
            return registered

    def get_artifact(self, artifact_id: str) -> ImpactArtifact | None:
        row = self._connection.execute(
            "SELECT * FROM impact_artifacts WHERE artifact_id = ?", (artifact_id,),
        ).fetchone()
        return None if row is None else _artifact_from_row(row)

    def find_artifact_by_digest(self, content_digest: str) -> ImpactArtifact | None:
        row = self._connection.execute(
            "SELECT * FROM impact_artifacts WHERE content_digest = ?", (content_digest,),
        ).fetchone()
        return None if row is None else _artifact_from_row(row)

    def list_artifacts(self) -> list[ImpactArtifact]:
        rows = self._connection.execute("SELECT * FROM impact_artifacts ORDER BY created_at DESC, artifact_id")
        return [_artifact_from_row(row) for row in rows]

    def update_artifact_lora_state(
        self, artifact_id: str, *, lora_scale: float, adapter_enabled: bool,
    ) -> ImpactArtifact:
        scale = _validate_scale(lora_scale)
        if not isinstance(adapter_enabled, bool):
            raise ImpactError("DF701", "adapter_enabled must be a boolean")
        with self._transaction() as connection:
            artifact = self.get_artifact(artifact_id)
            if artifact is None:
                raise ImpactError("DF701", f"Unknown impact artifact {artifact_id}")
            if artifact.artifact_kind != "peft_lora_adapter":
                raise ImpactError("DF701", "LoRA state requires a PEFT LoRA adapter")
            if (artifact.lora_scale, artifact.adapter_enabled) == (scale, adapter_enabled):
                return artifact
            connection.execute(
                "UPDATE impact_artifacts SET lora_scale = ?, adapter_enabled = ? WHERE artifact_id = ?",
                (scale, adapter_enabled, artifact_id),
            )
            self.mark_eval_runs_stale(artifact_id, "lora_parameter_changed")
            return replace(artifact, lora_scale=scale, adapter_enabled=adapter_enabled)

    def save_eval_run(self, run: ImpactEvalRun, samples: Iterable[ImpactEvalSample] = ()) -> ImpactEvalRun:
        with self.state_repo.transaction() as connection:
            connection.execute(
                "INSERT INTO impact_eval_runs VALUES (?, ?, ?, ?, ?, ?)",
                (run.eval_id, run.artifact_id, run.stale, run.stale_reason, run.created_at,
                 _record_json(run, "stale", "stale_reason")),
            )
            connection.executemany(
                "INSERT INTO impact_eval_samples VALUES (?, ?, ?, ?)",
                ((run.eval_id, sample.sample_id, position, _record_json(sample))
                 for position, sample in enumerate(samples)),
            )
        return run

    def get_eval_run(self, eval_id: str) -> ImpactEvalRun | None:
        row = self._connection.execute("SELECT * FROM impact_eval_runs WHERE eval_id = ?", (eval_id,)).fetchone()
        return None if row is None else _eval_from_row(row)

    def get_eval_samples(self, eval_id: str) -> list[ImpactEvalSample]:
        rows = self._connection.execute(
            "SELECT record_json FROM impact_eval_samples WHERE eval_id = ? ORDER BY position", (eval_id,),
        )
        return [ImpactEvalSample.from_dict(json.loads(row["record_json"])) for row in rows]

    def list_eval_runs(self, artifact_id: str | None = None) -> list[ImpactEvalRun]:
        rows = self._connection.execute(
            "SELECT * FROM impact_eval_runs WHERE :id IS NULL OR artifact_id = :id ORDER BY created_at DESC, eval_id",
            {"id": artifact_id},
        )
        return [_eval_from_row(row) for row in rows]

    def mark_eval_runs_stale(self, artifact_id: str, reason: str) -> int:
        return self._connection.execute(
            "UPDATE impact_eval_runs SET stale = 1, stale_reason = ? WHERE artifact_id = ?",
            (reason, artifact_id),
        ).rowcount

    def save_comparison(self, comparison: ImpactComparison) -> ImpactComparison:
        self._connection.execute(
            "INSERT INTO impact_comparisons VALUES (?, ?, ?, ?, ?)",
            (comparison.comparison_id, comparison.baseline_eval_id, comparison.candidate_eval_id,
             comparison.created_at, _record_json(comparison)),
        )
        return comparison

    def get_comparison(self, comparison_id: str) -> ImpactComparison | None:
        row = self._connection.execute(
            "SELECT record_json FROM impact_comparisons WHERE comparison_id = ?", (comparison_id,),
        ).fetchone()
        return None if row is None else ImpactComparison.from_dict(json.loads(row["record_json"]))

    def list_comparisons(
        self, baseline_eval_id: str | None = None, candidate_eval_id: str | None = None,
    ) -> list[ImpactComparison]:
        rows = self._connection.execute(
            """SELECT record_json FROM impact_comparisons
               WHERE (:baseline IS NULL OR baseline_eval_id = :baseline)
                 AND (:candidate IS NULL OR candidate_eval_id = :candidate)
               ORDER BY created_at DESC, comparison_id""",
            {"baseline": baseline_eval_id, "candidate": candidate_eval_id},
        )
        return [ImpactComparison.from_dict(json.loads(row["record_json"])) for row in rows]

    def save_lora_sweep(self, sweep: LoraSweepRecord) -> LoraSweepRecord:
        self._connection.execute(
            "INSERT INTO impact_lora_sweeps VALUES (?, ?, ?, ?)",
            (sweep.sweep_id, sweep.artifact_id, sweep.created_at, _record_json(sweep)),
        )
        return sweep

    def list_lora_sweeps(self, artifact_id: str | None = None) -> list[LoraSweepRecord]:
        rows = self._connection.execute(
            """SELECT record_json FROM impact_lora_sweeps WHERE :id IS NULL OR artifact_id = :id
               ORDER BY created_at DESC, sweep_id""",
            {"id": artifact_id},
        )
        return [LoraSweepRecord.from_dict(json.loads(row["record_json"])) for row in rows]
