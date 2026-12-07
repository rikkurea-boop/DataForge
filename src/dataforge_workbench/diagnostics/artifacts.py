from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.domain.artifact import ArtifactRef

from .catalog import make_finding


class ArtifactVerifier:
    """Streams published Artifact bytes without changing the store."""

    def __init__(self, root: Path | None):
        self.root = Path(root) if root is not None else None
        self.store = (
            LocalArtifactStore(self.root, create=False)
            if self.root is not None
            else None
        )

    def root_status(self) -> dict[str, object]:
        if self.root is None:
            return {"configured": False, "exists": False, "layout": False}
        layout = all(
            (self.root / name).is_dir() for name in ("tmp", "objects", "locks")
        )
        return {"configured": True, "exists": self.root.is_dir(), "layout": layout}

    def physical_available(self) -> bool:
        status = self.root_status()
        return bool(status["exists"] and status["layout"])

    def verify_row(self, row) -> tuple[tuple[object, ...], dict[str, object]]:
        artifact_id = str(row["artifact_id"])
        expected_hash = str(row["content_hash"])
        expected_size = int(row["size_bytes"])
        data: dict[str, object] = {
            "artifact_id": artifact_id,
            "indexed_size_bytes": expected_size,
            "indexed_content_hash": expected_hash,
            "physical_present": False,
        }
        if not self.physical_available():
            data["physical_verification_available"] = False
            return (), data
        if self.store is None or not self.store.exists(
            ArtifactRef(artifact_id=artifact_id, content_hash=expected_hash)
        ):
            return (
                (make_finding("DF010", artifact=artifact_id),),
                data,
            )

        ref = ArtifactRef(artifact_id=artifact_id, content_hash=expected_hash)
        try:
            actual_size = self.store.stat(ref).size_bytes
            actual_hash = self.store.hash(ref)
        except OSError:
            return (make_finding("DF010", artifact=artifact_id),), data

        data.update(
            {
                "physical_present": True,
                "actual_size_bytes": actual_size,
                "actual_content_hash": actual_hash,
            }
        )
        findings: list[object] = []
        if actual_size != expected_size:
            findings.append(
                make_finding(
                    "DF012",
                    artifact=artifact_id,
                    evidence={
                        "expected_size_bytes": expected_size,
                        "actual_size_bytes": actual_size,
                    },
                )
            )
        if actual_hash != expected_hash:
            findings.append(
                make_finding(
                    "DF011",
                    artifact=artifact_id,
                    evidence={
                        "expected_hash": expected_hash,
                        "actual_hash": actual_hash,
                    },
                )
            )
        return tuple(findings), data

    def verify_rows(self, rows: Iterable) -> tuple[tuple[object, ...], list[dict[str, object]]]:
        findings: list[object] = []
        data: list[dict[str, object]] = []
        for row in rows:
            row_findings, row_data = self.verify_row(row)
            findings.extend(row_findings)
            data.append(row_data)
        return tuple(findings), data
