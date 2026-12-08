"""Public API for Forge Impact artifact evaluation and release gating."""

from .eval_contract import (
    EVAL_RUN_SCHEMA,
    MAX_SAMPLES,
    check_split_contamination,
    redact_provenance,
    validate_eval_run_payload,
)
from .gate import IMPACT_GATE_SCHEMA, ImpactGatePolicy, evaluate_impact_gate
from .importer import import_external_artifact
from .lm_eval_adapter import (
    build_lm_eval_command,
    detect_lm_eval_binary,
    parse_lm_eval_output,
    run_lm_eval_harness,
)
from .lora_sweep import run_lora_scale_sweep
from .models import (
    ARTIFACT_KINDS,
    COMPARISON_STATUSES,
    CONTAMINATION_STATUSES,
    GATE_VERDICTS,
    IMPACT_ARTIFACT_SCHEMA,
    IMPACT_COMPARISON_SCHEMA,
    IMPACT_EVAL_SCHEMA,
    IMPACT_REPORT_SCHEMA,
    IMPACT_SWEEP_SCHEMA,
    MODEL_FAMILIES,
    TRAINER_SOURCES,
    VERIFICATION_TIERS,
    ImpactArtifact,
    ImpactComparison,
    ImpactError,
    ImpactEvalRun,
    ImpactEvalSample,
    LoraSweepPoint,
    LoraSweepRecord,
    canonical_sha256_json,
)
from .paired_stats import compare_eval_runs, mcnemar_exact_test, paired_bootstrap_ci
from .report_export import export_impact_report
from .report_ingest import ingest_external_report
from .service import ImpactService
from .store import ImpactStore
from .xray import diff_model_xray, inspect_model_xray

__all__ = [
    "ARTIFACT_KINDS",
    "COMPARISON_STATUSES",
    "CONTAMINATION_STATUSES",
    "EVAL_RUN_SCHEMA",
    "GATE_VERDICTS",
    "IMPACT_ARTIFACT_SCHEMA",
    "IMPACT_COMPARISON_SCHEMA",
    "IMPACT_EVAL_SCHEMA",
    "IMPACT_GATE_SCHEMA",
    "IMPACT_REPORT_SCHEMA",
    "IMPACT_SWEEP_SCHEMA",
    "MAX_SAMPLES",
    "MODEL_FAMILIES",
    "TRAINER_SOURCES",
    "VERIFICATION_TIERS",
    "ImpactArtifact",
    "ImpactComparison",
    "ImpactError",
    "ImpactEvalRun",
    "ImpactEvalSample",
    "ImpactGatePolicy",
    "ImpactService",
    "ImpactStore",
    "LoraSweepPoint",
    "LoraSweepRecord",
    "build_lm_eval_command",
    "canonical_sha256_json",
    "check_split_contamination",
    "compare_eval_runs",
    "detect_lm_eval_binary",
    "diff_model_xray",
    "evaluate_impact_gate",
    "export_impact_report",
    "import_external_artifact",
    "ingest_external_report",
    "inspect_model_xray",
    "mcnemar_exact_test",
    "paired_bootstrap_ci",
    "parse_lm_eval_output",
    "redact_provenance",
    "run_lm_eval_harness",
    "run_lora_scale_sweep",
    "validate_eval_run_payload",
]
