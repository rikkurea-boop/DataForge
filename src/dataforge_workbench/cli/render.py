from __future__ import annotations

from dataforge_workbench.diagnostics.report import DiagnosticReport


def render_human(report: DiagnosticReport) -> str:
    status = "HEALTHY" if report.ok else "UNHEALTHY"
    counts = report.summary
    count_text = ", ".join(
        f"{counts[name]} {name}"
        for name in ("critical", "error", "warning", "info")
        if counts[name]
    ) or "0 findings"
    lines = [
        f"DataForge {report.command}",
        f"Status: {status}",
        f"Findings: {count_text}",
    ]
    def add_values(data: dict, prefix: str = "") -> None:
        for key, value in data.items():
            label = f"{prefix}{key}"
            if isinstance(value, dict) and key in {"run", "artifacts", "export", "result", "dataset", "bundle"}:
                add_values(value, f"{label}.")
            elif key in {"run_id", "job_id", "manifest_artifact_id", "manifest_id", "dataset_id", "state", "status", "output_path", "output_dir", "destination", "export_path", "exported_model_path", "sft_jsonl_path", "modelfile_path", "notebook_path", "runtime_preserved", "runtime_name", "download_skipped_reason", "remote_artifact_path"} and isinstance(value, (str, int, float, bool)):
                lines.append(f"{label}: {value}")
    add_values(report.data)
    for finding in report.findings:
        severity = finding.severity.name
        lines.append(f"\n[{finding.code}][{severity}] {finding.safe_summary}")
        if finding.stage is not None:
            lines.append(f"  stage: {finding.stage}")
        if finding.artifact is not None:
            lines.append(f"  artifact: {finding.artifact}")
        for key, value in finding.evidence.items():
            lines.append(f"  {key}: {value}")
        if finding.suggested_action is not None:
            lines.append(f"  action: {finding.suggested_action}")
    return "\n".join(lines)
