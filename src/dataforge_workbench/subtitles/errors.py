from __future__ import annotations

from dataclasses import dataclass

from dataforge_workbench.domain.diagnostic import DiagnosticFinding


@dataclass
class SubtitleFailure(Exception):
    code: str
    safe_evidence: dict[str, object]

    def __post_init__(self) -> None:
        Exception.__init__(self, self.code)

    def finding(
        self,
        *,
        stage: str | None = None,
        artifact: str | None = None,
    ) -> DiagnosticFinding:
        from dataforge_workbench.diagnostics.catalog import make_finding

        return make_finding(
            self.code,
            stage=stage,
            artifact=artifact,
            evidence=self.safe_evidence,
        )
