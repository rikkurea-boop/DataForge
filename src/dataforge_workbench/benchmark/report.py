"""Reproducible JSON exports. Impact pass/fail measures completion only."""

import json
from pathlib import Path

from ..studio.models import atomic_write_text, stable_digest


OPERATIONAL_COMPLETION_KIND = "operational_completion"


def _require_operational_purpose(purpose: str) -> None:
    if purpose != OPERATIONAL_COMPLETION_KIND:
        raise ValueError(
            "Benchmark completion scores measure operational completion only and "
            "cannot be exported as quality or accuracy scores"
        )


def to_impact_eval_rows(
    bundle: dict,
    *,
    purpose: str = OPERATIONAL_COMPLETION_KIND,
) -> list[dict]:
    _require_operational_purpose(purpose)
    spec = bundle["spec"]
    rows = []
    for run in bundle["all_runs"]:
        index = run["prompt_index"]
        prompt = spec["prompts"][index]
        identity = [bundle["params"], prompt, index, run["phase"], run["repeat"]]
        completed = bool(run["completed"]) and run.get("error") is None
        rows.append(
            {
                "sample_id": stable_digest("trial", identity),
                "prompt": prompt,
                "source_group_id": stable_digest("prompt", prompt),
                "metric_kind": OPERATIONAL_COMPLETION_KIND,
                "is_quality_score": False,
                "completion_passed": completed,
                "completion_score": float(completed),
                "quality_passed": None,
                "quality_score": None,
                "passed": completed,
                "score": float(completed),
                "metadata": {
                    "engine": spec["baseline_engine_label"],
                    **run,
                    "metric_kind": OPERATIONAL_COMPLETION_KIND,
                    "is_quality_score": False,
                    "quality_evaluated": False,
                    "score_semantics": "operational_completion_only",
                },
            }
        )
    return rows


def export_benchmark_bundle(
    bundle: dict,
    out=None,
    *,
    impact_out=None,
    purpose: str = OPERATIONAL_COMPLETION_KIND,
) -> dict:
    if impact_out is not None or purpose != OPERATIONAL_COMPLETION_KIND:
        _require_operational_purpose(purpose)
    if out and impact_out and Path(out).resolve() == Path(impact_out).resolve():
        raise ValueError("Use distinct output files")

    def encode(value):
        return (
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        )

    if out:
        atomic_write_text(out, encode(bundle))
    if impact_out:
        rows = to_impact_eval_rows(bundle, purpose=purpose)
        text = (
            "".join(map(encode, rows))
            if Path(impact_out).suffix.lower() == ".jsonl"
            else encode(rows)
        )
        atomic_write_text(impact_out, text)
    return bundle


def hardware_matrix(runs: list[dict]) -> list[dict]:
    """Keep observations tied to one trial, never pooled across phases or machines."""
    rows = []
    missing = {"M1 Pro 16GB", "RTX 2060 SUPER 8GB"}
    for index, run in enumerate(runs):
        if not run["completed"]:
            continue
        memory = {k: run[k] for k in ("peak_rss_mb", "peak_vram_mb")}
        prefill = {k: run[k] for k in ("prefill_tok_per_s", "ttft_ms")}
        if all(
            v is None
            for v in (
                *memory.values(),
                *prefill.values(),
                run["disk_bytes"],
                run["decode_tok_per_s"],
            )
        ):
            continue
        missing.discard(run["machine_profile"])
        rows.append(
            {
                "machine_profile": run["machine_profile"],
                "run_index": index,
                "kv_cache_requested": run["kv_cache_requested"],
                "kv_cache_effective": run["kv_cache_effective"],
                "status": "measured",
                "columns": {
                    "disk_bytes": run["disk_bytes"],
                    "peak_memory": memory,
                    "prefill_ttft": prefill,
                    "decode_tok_s": run["decode_tok_per_s"],
                },
            }
        )
    for profile in sorted(missing):
        rows.append(
            {
                "machine_profile": profile,
                "status": "not_measured",
                "columns": dict.fromkeys(
                    ("disk_bytes", "peak_memory", "prefill_ttft", "decode_tok_s")
                ),
            }
        )
    return rows
