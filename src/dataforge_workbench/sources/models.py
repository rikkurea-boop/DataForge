from __future__ import annotations

from dataclasses import dataclass, field

from dataforge_workbench.connectors.base import MaterializedSource
from dataforge_workbench.domain.diagnostic import DiagnosticFinding


@dataclass(frozen=True)
class SourceIngestionResult:
    materialized: MaterializedSource
    materialization_id: str
    reused: bool
    diagnostics: tuple[DiagnosticFinding, ...] = field(default_factory=tuple)
