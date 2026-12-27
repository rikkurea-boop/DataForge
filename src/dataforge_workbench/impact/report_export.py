"""Export a redacted Forge Impact report in JSON and offline HTML."""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path
from typing import Any

from dataforge_workbench.studio.models import atomic_write_text

from .eval_contract import redact_provenance
from .gate import _flatten_comparison
from .models import IMPACT_REPORT_SCHEMA

_STEM = re.compile(r"[A-Za-z0-9._-]+")
_WEB_URL = re.compile(r"https?://[^\s<>'\"\\]*", re.IGNORECASE)


def _report_value(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    if isinstance(value, dict):
        return {key: _report_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_report_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


_ARTIFACT_PATH_FIELDS = (("source_path", "source_name"),)
_PROVENANCE_PATH_FIELDS = (
    ("report_path", "report_name"),
    ("results_path", "results_name"),
    ("reported_artifact_path", "reported_artifact_name"),
    ("reported_adapter_path", "reported_adapter_name"),
)
_EXPLICIT_PATH_FIELD_NAMES = dict(_ARTIFACT_PATH_FIELDS + _PROVENANCE_PATH_FIELDS)


_WIN_DRIVE_PATH = re.compile(r"^[A-Za-z]:[/\\]")


def _is_local_path(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    return bool(
        text.startswith(("/", "\\", "./", "../", "~"))
        or "\\" in text
        or _WIN_DRIVE_PATH.match(text)
    )


def _path_basename(value: Any) -> str | None:
    if not isinstance(value, str) or not (cleaned := value.strip()):
        return None
    return cleaned.rstrip("/\\").replace("\\", "/").rsplit("/", 1)[-1] or None


def _sanitize_value(value: Any) -> Any:
    """Recursively replace local filesystem paths with basenames across report metadata."""
    if isinstance(value, str):
        return _path_basename(value) if _is_local_path(value) else value
    if isinstance(value, (list, tuple)):
        return type(value)(_sanitize_value(item) for item in value)
    if not isinstance(value, dict):
        return value
    cleaned: dict[Any, Any] = {}
    deferred_names: dict[str, Any] = {}
    for raw_key, raw_val in value.items():
        if raw_key == "sample_paths":
            if isinstance(raw_val, list):
                deferred_names.setdefault(
                    "sample_names",
                    [name for item in raw_val if (name := _path_basename(item)) is not None],
                )
            continue
        if isinstance(raw_key, str):
            name_key = _EXPLICIT_PATH_FIELD_NAMES.get(raw_key)
            if name_key is None and raw_key.endswith("_path") and not raw_key.endswith("_or_path"):
                name_key = f"{raw_key[:-5]}_name"
            if name_key is not None:
                deferred_names.setdefault(name_key, _path_basename(raw_val))
                continue
        cleaned[raw_key] = _sanitize_value(raw_val)
    for name_key, derived_val in deferred_names.items():
        if name_key not in cleaned or cleaned.get(name_key) is None:
            cleaned[name_key] = derived_val
    return cleaned


def _sanitize_artifact_payload(artifact: Any) -> Any:
    return _sanitize_value(_report_value(artifact))


def _display(value: Any) -> str:
    if value is None:
        return "Unavailable"
    text = value if isinstance(value, str) else json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False)
    return html.escape(_WEB_URL.sub("[external URL]", text), quote=True)


def _tensor_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "<p>Unavailable</p>"
    body = "\n".join(
        f"<tr><td>{_display(row.get('name'))}</td><td>{_display(row.get('relative_delta'))}</td>"
        f"<td>{_display(row.get('max_abs_delta'))}</td></tr>"
        for row in rows
    )
    return f"""<table><thead><tr><th scope="col">Tensor</th><th scope="col">Relative delta</th>
<th scope="col">Max absolute delta</th></tr></thead><tbody>{body}</tbody></table>"""


def _render_html(report: dict[str, Any]) -> str:
    comparison = _flatten_comparison(report["comparison"])
    gate = report["gate"] or {}
    xray = report["xray"] or {}
    xray_summary = {key: value for key, value in xray.items() if key not in {
        "tensor_diffs", "tensors", "top_changed_tensors", "baseline", "candidate",
    }}
    for role in ("baseline", "candidate"):
        if isinstance(section := xray.get(role), dict):
            xray_summary[role] = {key: value for key, value in section.items() if key != "tensors"}
    matrix = comparison.get("matrix") or {}
    mcnemar = comparison.get("mcnemar") or {}
    bootstrap = comparison.get("bootstrap_pass_rate") or {}
    alpha = bootstrap.get("alpha")
    ci_level = f"{100 * (1 - alpha):g}" if isinstance(alpha, (int, float)) else "95"
    provenance = {
        "baseline": report["baseline_artifact"], "candidate": report["candidate_artifact"],
    }
    metadata = comparison.get("metadata") or {}
    if metadata.get("release_artifact_digest"):
        provenance["release_artifact_digest"] = metadata["release_artifact_digest"]
    verdict = gate.get("verdict", comparison.get("gate_verdict", "Unavailable"))
    verdict_class = {"PASS": "pass", "FAIL": "fail", "INCONCLUSIVE": "inconclusive"}.get(verdict, "")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Forge Impact report</title>
<style>
body {{ font: 1rem/1.5 system-ui, sans-serif; max-width: 62rem; margin: 2rem auto; padding: 0 1rem; color: #19212b; }}
pre {{ background: #f1f4f8; padding: 1rem; white-space: pre-wrap; overflow-wrap: anywhere; }}
.badge {{ display: inline-block; background: #e2e9f0; padding: .2rem .5rem; border-radius: .25rem; }}
.pass {{ background: #d8eee3; }} .fail {{ background: #f9dada; }} .inconclusive {{ background: #f7edcb; }}
table {{ border-collapse: collapse; }} th, td {{ border: 1px solid #8793a3; padding: .4rem .75rem; text-align: left; }}
</style>
</head>
<body>
<h1>Forge Impact report</h1>
<p>Verdict <strong class="badge {_display(verdict_class)}">{_display(verdict)}</strong></p>
<p>Comparison Status <strong class="badge">{_display(comparison.get("status"))}</strong></p>
<pre>{_display(gate.get("reasons") or comparison.get("status_reasons") or [])}</pre>
<h2>Paired 2×2 Matrix</h2>
<p>Paired samples {_display(comparison.get("n_paired"))} · Sources {_display(comparison.get("n_clusters"))}</p>
<p>Score source <strong class="badge">{_display(report.get("score_source") or comparison.get("score_source"))}</strong></p>
<p><strong>fail→pass (fixed) {_display(matrix.get("fail_to_pass"))}</strong> {_display(comparison.get("improvement_sample_ids"))}</p>
<p><strong>pass→fail (regressed) {_display(matrix.get("pass_to_fail"))}</strong> {_display(comparison.get("regression_sample_ids"))}</p>
<p><strong>unchecked {_display((report.get("unchecked") or {}).get("count"))}</strong> {_display((report.get("unchecked") or {}).get("sample_ids"))}</p>
<p>Coverage {_display(comparison.get("coverage_ratio"))} · A/A noise band {_display(report.get("aa_noise_band"))}</p>
<table>
<thead><tr><th scope="col">Baseline</th><th scope="col">Candidate pass</th>
<th scope="col">Candidate fail</th></tr></thead>
<tbody><tr><th scope="row">Pass</th><td>pass→pass {_display(matrix.get("pass_to_pass"))}</td>
<td>pass→fail {_display(matrix.get("pass_to_fail"))}</td></tr>
<tr><th scope="row">Fail</th><td>fail→pass {_display(matrix.get("fail_to_pass"))}</td>
<td>fail→fail {_display(matrix.get("fail_to_fail"))}</td></tr></tbody>
</table>
<p>McNemar p-value {_display(mcnemar.get("p_value"))}</p>
<p>Bootstrap {_display(ci_level)}% CI for the pass-rate change
[{_display(bootstrap.get("ci_low"))}, {_display(bootstrap.get("ci_high"))}]</p>
<h2>Artifact Digests &amp; Provenance</h2>
<pre>{_display(provenance)}</pre>
<h2>X-Ray Diff Summary</h2>
<pre>{_display(xray_summary or None)}</pre>
<h3>Top changed tensors</h3>
{_tensor_table(xray.get("top_changed_tensors") or [])}
</body>
</html>
"""


def export_impact_report(
    comparison: Any, *, gate_result: dict[str, Any] | None = None, xray: dict[str, Any] | None = None,
    baseline_artifact: Any = None, candidate_artifact: Any = None, output_dir: str | Path,
    stem: str = "impact_report",
) -> dict[str, Any]:
    if not isinstance(stem, str) or _STEM.fullmatch(stem) is None or ".." in stem:
        raise ValueError("Report stem must use only letters, digits, '.', '_', and '-' without '..'")
    report = redact_provenance(_sanitize_value(_report_value({
        "schema": IMPACT_REPORT_SCHEMA, "comparison": comparison, "gate": gate_result, "xray": xray,
        "baseline_artifact": _sanitize_artifact_payload(baseline_artifact),
        "candidate_artifact": _sanitize_artifact_payload(candidate_artifact),
    })))
    stored = report["comparison"]
    metrics = stored.get("metrics", stored)
    gate = report["gate"] or {}
    if "INSUFFICIENT_COVERAGE" in gate.get("reasons", []):
        metrics.pop("speed_delta", None)
    band = (gate.get("policy") or {}).get("aa_noise_band")
    report["aa_noise_band"] = metrics.get("aa_noise_band") if band is None else band
    matrix = metrics.get("matrix") or {}
    for direction, ids in (("pass_to_fail", "regression_sample_ids"), ("fail_to_pass", "improvement_sample_ids")):
        report[direction] = {"count": matrix.get(direction), "sample_ids": metrics.get(ids, [])}
    summary_counts = metrics.get("summary_counts") or {}
    report["unchecked"] = {
        "count": summary_counts.get(
            "unchecked",
            (metrics.get("unmatched_baseline_count") or 0) + (metrics.get("unmatched_candidate_count") or 0),
        ),
        "sample_ids": metrics.get("unchecked_sample_ids", []),
    }
    report["score_source"] = metrics.get("score_source") or gate.get("score_source") or "user_imported"
    json_text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    html_text = _render_html(report).encode("utf-8", errors="backslashreplace").decode("utf-8")
    output = Path(output_dir)
    json_path, html_path = output / f"{stem}.json", output / f"{stem}.html"
    atomic_write_text(json_path, json_text)
    atomic_write_text(html_path, html_text)
    return {"schema": IMPACT_REPORT_SCHEMA, "json_path": str(json_path), "html_path": str(html_path), "report": report}
