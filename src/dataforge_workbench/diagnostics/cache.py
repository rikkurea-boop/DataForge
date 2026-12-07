from __future__ import annotations

from dataclasses import dataclass

from dataforge_workbench.domain.diagnostic import DiagnosticFinding
from dataforge_workbench.state.models import StageExecutionState

from .artifacts import ArtifactVerifier
from .catalog import make_finding
from .state import SQLiteStateInspector


@dataclass(frozen=True)
class CacheExplanation:
    status: str | None
    data: dict[str, object]
    findings: tuple[DiagnosticFinding, ...]


class CacheExplainer:
    """Read-only interpretation of the six-table M1 cache evidence."""

    def __init__(self, state: SQLiteStateInspector, artifacts: ArtifactVerifier):
        self.state = state
        self.artifacts = artifacts

    def _outputs(self, stage_execution_id: str) -> tuple[list[dict[str, object]], bool]:
        rows = self.state.stage_output_rows(stage_execution_id)
        outputs: list[dict[str, object]] = []
        structurally_valid = True
        for row in rows:
            indexed_hash = row["indexed_content_hash"]
            if indexed_hash is None:
                structurally_valid = False
            outputs.append(
                {
                    "ordinal": int(row["ordinal"]),
                    "artifact_id": str(row["artifact_id"]),
                    "content_hash": indexed_hash,
                }
            )
        return outputs, structurally_valid

    def _fingerprint(self, stage_execution_id: str) -> tuple[tuple[object, object], ...]:
        outputs, _ = self._outputs(stage_execution_id)
        return tuple((item["artifact_id"], item["content_hash"]) for item in outputs)

    def _conflict(self, signature: str) -> tuple[bool, list[str]]:
        producers = [
            row
            for row in self.state.stage_signature_rows(signature)
            if row["state"] == StageExecutionState.SUCCEEDED.value and not bool(row["cache_hit"])
        ]
        fingerprints: dict[tuple[tuple[object, object], ...], list[str]] = {}
        for row in producers:
            fingerprints.setdefault(self._fingerprint(row["stage_execution_id"]), []).append(
                str(row["stage_execution_id"])
            )
        return len(fingerprints) > 1, [
            producer_id for ids in fingerprints.values() for producer_id in ids
        ]

    def explain(self, signature: str, *, verify_physical: bool = True) -> CacheExplanation:
        conflict, conflict_producers = self._conflict(signature)
        data: dict[str, object] = {
            "stage_signature": signature,
            "status": "MISS",
            "producer_stage_execution_id": None,
            "outputs": [],
        }
        if conflict:
            data.update({"status": "CONFLICT", "conflict_producers": conflict_producers})
            return CacheExplanation(
                "CONFLICT",
                data,
                (
                    make_finding(
                        "DF016",
                        evidence={
                            "stage_signature": signature,
                            "producer_count": len(conflict_producers),
                            "producer_stage_execution_ids": conflict_producers,
                        },
                    ),
                ),
            )

        mappings = self.state.cache_rows(signature)
        if not mappings:
            return CacheExplanation("MISS", data, ())

        mapping = mappings[0]
        producer_id = str(mapping["producer_stage_execution_id"])
        data.update(
            {
                "producer_stage_execution_id": producer_id,
                "cache_created_at": str(mapping["created_at"]),
            }
        )
        producers = [
            row
            for row in self.state.stage_rows()
            if row["stage_execution_id"] == producer_id
        ]
        if not producers:
            data["status"] = "STALE"
            return CacheExplanation(
                "STALE",
                data,
                (
                    make_finding(
                        "DF017",
                        evidence={
                            "stage_signature": signature,
                            "producer_stage_execution_id": producer_id,
                            "cache_created_at": str(mapping["created_at"]),
                            "reason": "PRODUCER_MISSING",
                        },
                    ),
                ),
            )

        producer = producers[0]
        outputs, structurally_valid = self._outputs(producer_id)
        data["outputs"] = outputs
        stale_reason: str | None = None
        if producer["state"] != StageExecutionState.SUCCEEDED.value:
            stale_reason = "PRODUCER_NOT_SUCCEEDED"
        elif bool(producer["cache_hit"]):
            stale_reason = "PRODUCER_IS_CACHE_HIT"
        elif producer["stage_signature"] != signature:
            stale_reason = "PRODUCER_SIGNATURE_MISMATCH"
        elif not structurally_valid:
            stale_reason = "OUTPUT_ARTIFACT_INDEX_MISSING"
        if stale_reason is not None:
            data["status"] = "STALE"
            return CacheExplanation(
                "STALE",
                data,
                (
                    make_finding(
                        "DF017" if stale_reason != "OUTPUT_ARTIFACT_INDEX_MISSING" else "DF014",
                        stage=producer_id,
                        evidence={
                            "stage_signature": signature,
                            "producer_stage_execution_id": producer_id,
                            "cache_created_at": str(mapping["created_at"]),
                            "reason": stale_reason,
                        },
                    ),
                ),
            )

        if not verify_physical:
            data["status"] = "HIT"
            return CacheExplanation("HIT", data, ())

        if outputs and not self.artifacts.physical_available():
            data["status"] = None
            data["physical_verification_available"] = False
            return CacheExplanation(
                None,
                data,
                (
                    make_finding(
                        "DF009",
                        evidence={
                            **self.artifacts.root_status(),
                            "reason": "ARTIFACT_ROOT_UNAVAILABLE",
                        },
                    ),
                ),
            )

        corrupt_artifacts: list[str] = []
        for output in outputs:
            artifact_rows = self.state.artifact_rows(str(output["artifact_id"]))
            if not artifact_rows:
                corrupt_artifacts.append(str(output["artifact_id"]))
                continue
            artifact_findings, _ = self.artifacts.verify_row(artifact_rows[0])
            if artifact_findings:
                corrupt_artifacts.append(str(output["artifact_id"]))
        if corrupt_artifacts:
            data["status"] = "CORRUPT"
            return CacheExplanation(
                "CORRUPT",
                data,
                (
                    make_finding(
                        "DF015",
                        stage=producer_id,
                        evidence={
                            "stage_signature": signature,
                            "producer_stage_execution_id": producer_id,
                            "artifact_ids": corrupt_artifacts,
                        },
                    ),
                ),
            )

        data["status"] = "HIT"
        return CacheExplanation("HIT", data, ())

    def explain_all(self, *, verify_physical: bool = True) -> list[CacheExplanation]:
        signatures = [str(row["stage_signature"]) for row in self.state.cache_rows()]
        return [
            self.explain(signature, verify_physical=verify_physical)
            for signature in signatures
        ]
