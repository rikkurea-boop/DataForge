"""Reproduce published aggregate Pillar A Weight Surgery statistics offline.

This script operates strictly on the aggregate summary figures published in
``README.md`` and ``CHANGELOG.md``. Raw per-item model outputs for the
``Qwen/Qwen3-4B-Instruct-2507`` run are NOT stored in this repository, so this
script cannot recompute corpus-level vs. sentence-mean ``chrF++`` or bootstrap
confidence intervals from item-level predictions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from dataforge_workbench.impact.paired_stats import mcnemar_exact_test

DATASET_SIZE = 200
ANCHOR_BASE_PPL = 28.67  # CHANGELOG.md [1.3.0]

# Aggregate arm metrics transcribed from README.md (Pillar A 7-arm table)
# and CHANGELOG.md ([1.3.0] anchor perplexity table).
PUBLISHED_ARMS: dict[str, dict[str, float]] = {
    "M0_Base": {
        "ja_chrf_pp": 25.243,
        "ja_bleu": 7.834,
        "ja_ppl": 82.19,
        "sql_em_pct": 3.5,
        "sql_token_f1": 0.7749,
        "sql_ppl": 8.58,
        "joint_harmonic": 6.148,
        "joint_retention_pct": 0.00,
        "anchor_dppl_pct_readme": 0.00,
        "anchor_ppl_changelog": 28.67,
    },
    "M_Spec_JA2VI": {
        "ja_chrf_pp": 28.351,
        "ja_bleu": 11.205,
        "ja_ppl": 6.27,
        "sql_em_pct": 3.5,
        "sql_token_f1": 0.7802,
        "sql_ppl": 1.63,
        "joint_harmonic": 6.231,
        "joint_retention_pct": 50.00,
        "anchor_dppl_pct_readme": -15.14,
        "anchor_ppl_changelog": 24.33,
    },
    "M_Spec_SQL": {
        "ja_chrf_pp": 24.787,
        "ja_bleu": 6.843,
        "ja_ppl": 18.99,
        "sql_em_pct": 80.0,
        "sql_token_f1": 0.9807,
        "sql_ppl": 1.03,
        "joint_harmonic": 37.847,
        "joint_retention_pct": 42.66,
        "anchor_dppl_pct_readme": -9.29,
        "anchor_ppl_changelog": 26.01,
    },
    "M1_LLaMAFactory_LinearAvg": {
        "ja_chrf_pp": 27.990,
        "ja_bleu": 9.857,
        "ja_ppl": 7.03,
        "sql_em_pct": 72.0,
        "sql_token_f1": 0.9693,
        "sql_ppl": 1.05,
        "joint_harmonic": 40.309,
        "joint_retention_pct": 88.96,
        "anchor_dppl_pct_readme": -12.94,
        "anchor_ppl_changelog": 24.96,
    },
    "M1b_LLaMAFactory_LinearSum": {
        "ja_chrf_pp": 27.377,
        "ja_bleu": 8.922,
        "ja_ppl": 6.32,
        "sql_em_pct": 75.0,
        "sql_token_f1": 0.9750,
        "sql_ppl": 1.04,
        "joint_harmonic": 40.112,
        "joint_retention_pct": 81.06,
        "anchor_dppl_pct_readme": -17.05,
        "anchor_ppl_changelog": 23.78,
    },
    "M3_DataForge_TSV_Surgery": {
        "ja_chrf_pp": 28.404,
        "ja_bleu": 10.606,
        "ja_ppl": 6.43,
        "sql_em_pct": 80.5,
        "sql_token_f1": 0.9817,
        "sql_ppl": 1.03,
        "joint_harmonic": 41.992,
        "joint_retention_pct": 101.18,
        "anchor_dppl_pct_readme": -14.45,
        "anchor_ppl_changelog": 24.53,
    },
    "M3b_DataForge_TIES_Surgery": {
        "ja_chrf_pp": 27.821,
        "ja_bleu": 10.312,
        "ja_ppl": 6.27,
        "sql_em_pct": 75.5,
        "sql_token_f1": 0.9763,
        "sql_ppl": 1.04,
        "joint_harmonic": 40.660,
        "joint_retention_pct": 88.53,
        "anchor_dppl_pct_readme": -16.80,
        "anchor_ppl_changelog": 23.85,
    },
}

# Paired comparison counts and deltas transcribed from README.md §3.
PUBLISHED_PAIRED: tuple[dict[str, object], ...] = (
    {
        "candidate": "M3_DataForge_TSV_Surgery",
        "baseline": "M1_LLaMAFactory_LinearAvg",
        "sql_wins": 24,
        "sql_losses": 7,
        "reported_mcnemar_p": 0.003327,
        "reported_sql_f1_delta": 0.0124,
        "reported_ja_chrf_delta": 0.248,
        "reported_ja_chrf_ci95": [-1.945, 2.422],
    },
    {
        "candidate": "M3_DataForge_TSV_Surgery",
        "baseline": "M1b_LLaMAFactory_LinearSum",
        "sql_wins": 14,
        "sql_losses": 3,
        "reported_mcnemar_p": 0.012726,
        "reported_sql_f1_delta": 0.0067,
        "reported_ja_chrf_delta": 0.842,
        "reported_ja_chrf_ci95": [-1.502, 3.193],
    },
    {
        "candidate": "M3b_DataForge_TIES_Surgery",
        "baseline": "M1_LLaMAFactory_LinearAvg",
        "sql_wins": 11,
        "sql_losses": 4,
        "reported_mcnemar_p": 0.118469,
        "reported_sql_f1_delta": 0.0070,
        "reported_ja_chrf_delta": -0.165,
        "reported_ja_chrf_ci95": [-2.440, 1.930],
    },
    {
        "candidate": "M3b_DataForge_TIES_Surgery",
        "baseline": "M1b_LLaMAFactory_LinearSum",
        "sql_wins": 7,
        "sql_losses": 6,
        "reported_mcnemar_p": 1.0,
        "reported_sql_f1_delta": 0.0014,
        "reported_ja_chrf_delta": 0.430,
        "reported_ja_chrf_ci95": [-1.681, 2.567],
    },
)


def compute_report() -> dict[str, object]:
    """Recompute exact aggregate statistics and highlight unresolved discrepancies."""
    comparisons: list[dict[str, object]] = []
    for item in PUBLISHED_PAIRED:
        cand_name = str(item["candidate"])
        base_name = str(item["baseline"])
        cand = PUBLISHED_ARMS[cand_name]
        base = PUBLISHED_ARMS[base_name]
        wins = int(item["sql_wins"])
        losses = int(item["sql_losses"])

        mcnemar = mcnemar_exact_test(wins, losses)
        sql_em_diff_pp = round(cand["sql_em_pct"] - base["sql_em_pct"], 4)
        sql_em_diff_items = round(sql_em_diff_pp * DATASET_SIZE / 100, 4)
        sql_f1_diff = round(cand["sql_token_f1"] - base["sql_token_f1"], 4)
        chrf_table_diff = round(cand["ja_chrf_pp"] - base["ja_chrf_pp"], 3)
        chrf_reported_delta = float(item["reported_ja_chrf_delta"])
        ci_low, ci_high = item["reported_ja_chrf_ci95"]

        comparisons.append(
            {
                "candidate": cand_name,
                "baseline": base_name,
                "sql_wins": wins,
                "sql_losses": losses,
                "net_sql_items_from_discordant": wins - losses,
                "sql_em_diff_pp": sql_em_diff_pp,
                "sql_em_diff_items": sql_em_diff_items,
                "computed_mcnemar_p": mcnemar["p_value"],
                "computed_mcnemar_p_6dp": round(mcnemar["p_value"], 6),
                "reported_mcnemar_p": float(item["reported_mcnemar_p"]),
                "chi2_corrected": round(mcnemar["chi2_corrected"], 6),
                "sql_f1_table_diff": sql_f1_diff,
                "reported_sql_f1_delta": float(item["reported_sql_f1_delta"]),
                "ja_chrf_table_diff": chrf_table_diff,
                "reported_ja_chrf_delta": chrf_reported_delta,
                "ja_chrf_discrepancy": round(chrf_reported_delta - chrf_table_diff, 3),
                "ja_chrf_ci95_spans_zero": bool(ci_low <= 0.0 <= ci_high),
            }
        )

    anchor_checks: dict[str, dict[str, float]] = {}
    for arm_name, metrics in PUBLISHED_ARMS.items():
        computed_dppl = round(
            (metrics["anchor_ppl_changelog"] - ANCHOR_BASE_PPL) / ANCHOR_BASE_PPL * 100.0,
            2,
        )
        anchor_checks[arm_name] = {
            "readme_dppl_pct": metrics["anchor_dppl_pct_readme"],
            "changelog_derived_dppl_pct": computed_dppl,
            "diff_pp": round(computed_dppl - metrics["anchor_dppl_pct_readme"], 2),
        }

    tsv_em = PUBLISHED_ARMS["M3_DataForge_TSV_Surgery"]["sql_em_pct"]
    spec_sql_em = PUBLISHED_ARMS["M_Spec_SQL"]["sql_em_pct"]

    return {
        "schema": "dataforge.pillar_a.aggregate_repro.v1",
        "data_kind": "published_aggregate_summary",
        "raw_per_item_outputs_available": False,
        "generalization_scope": (
            "Single model (Qwen/Qwen3-4B-Instruct-2507), single run (n=200 per task), "
            "and specific merge methods tested; do not generalize to other models or "
            "entire external toolkits without separate evaluation."
        ),
        "n_per_task": DATASET_SIZE,
        "tsv_vs_sql_specialist_margin": {
            "sql_em_diff_pp": round(tsv_em - spec_sql_em, 4),
            "sql_em_diff_items": round((tsv_em - spec_sql_em) * DATASET_SIZE / 100, 4),
        },
        "comparisons": comparisons,
        "anchor_dppl_cross_check": anchor_checks,
        "chrf_discrepancy_note": (
            "Cannot be resolved without raw per-item outputs. Possible causes include "
            "corpus-level vs. mean sentence-level chrF++, paired-subset filtering, "
            "tokenization/normalization differences, or summary vs. paired tables "
            "originating from slightly different evaluation passes."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce aggregate Pillar A Weight Surgery statistics from published tables."
    )
    parser.add_argument("--compact", action="store_true", help="Emit single-line JSON.")
    args = parser.parse_args(argv)
    report = compute_report()
    print(json.dumps(report, indent=None if args.compact else 2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
