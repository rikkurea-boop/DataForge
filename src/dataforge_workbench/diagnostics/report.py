from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from dataforge_workbench.domain.diagnostic import DiagnosticFinding, DiagnosticSeverity

SCHEMA_VERSION = "dataforge.diagnostics.v1"


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _finding_sort_key(finding: DiagnosticFinding) -> tuple[object, ...]:
    return (
        -int(finding.severity),
        finding.code,
        finding.stage or "",
        finding.artifact or "",
        finding.safe_summary,
        canonical_json(dict(finding.evidence)),
    )


@dataclass(frozen=True)
class DiagnosticReport:
    command: str
    ok: bool
    summary: dict[str, int]
    data: dict[str, Any]
    findings: tuple[DiagnosticFinding, ...]

    @classmethod
    def build(
        cls,
        command: str,
        *,
        data: dict[str, Any] | None = None,
        findings: tuple[DiagnosticFinding, ...] = (),
    ) -> DiagnosticReport:
        ordered = tuple(sorted(findings, key=_finding_sort_key))
        counts = {severity.name.casefold(): 0 for severity in DiagnosticSeverity}
        highest = DiagnosticSeverity.INFO
        for finding in ordered:
            counts[finding.severity.name.casefold()] += 1
            highest = max(highest, finding.severity)
        summary = {"highest_severity": int(highest), **counts}
        ok = not any(
            finding.severity >= DiagnosticSeverity.ERROR for finding in ordered
        )
        return cls(command, ok, summary, data or {}, ordered)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "command": self.command,
            "ok": self.ok,
            "summary": self.summary,
            "data": self.data,
            "findings": [
                {
                    "code": finding.code,
                    "severity": int(finding.severity),
                    "stage": finding.stage,
                    "artifact": finding.artifact,
                    "safe_summary": finding.safe_summary,
                    "evidence": dict(finding.evidence),
                    "suggested_action": finding.suggested_action,
                    "auto_fixable": finding.auto_fixable,
                    "redacted_fields": list(finding.redacted_fields),
                }
                for finding in self.findings
            ],
        }

    def as_json(self) -> str:
        return canonical_json(self.as_dict())

    @property
    def exit_code(self) -> int:
        return 0 if self.ok else 1
