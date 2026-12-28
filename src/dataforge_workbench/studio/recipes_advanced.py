"""Advanced consumer-scale (<= 70B) training recipes and evaluators (DF-069..073)."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from ..security.paths import atomic_write_text

MAX_CONSUMER_PARAMS_B = 70.0
_ADAPTER_METHODS = frozenset({"lora", "dora", "rslora"})
_PREFERENCE_METHODS = frozenset({"dpo", "kto", "simpo"})
_ALLOWED_CPT_LICENSES = frozenset({
    "apache-2.0",
    "mit",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc-by-4.0",
    "cc0-1.0",
    "odc-by",
})
_RESTRICTED_CPT_TOKENS = ("agpl", "gpl", "sspl", "non-commercial", "proprietary", "unknown")


def _check_params_b(params_b: float) -> float:
    value = float(params_b)
    if value <= 0 or value > MAX_CONSUMER_PARAMS_B:
        raise ValueError(f"params_b={value} exceeds <= {MAX_CONSUMER_PARAMS_B}B consumer scope")
    return value


def _hardware_support_matrix(method: str) -> dict[str, dict[str, Any]]:
    if method == "lora":
        return {
            "apple_silicon_mps": {"supported": True, "notes": "mlx-lm / PyTorch MPS"},
            "cuda_ampere_plus": {"supported": True, "notes": "fp16/bf16 PEFT"},
            "cpu_reference": {"supported": True, "notes": "small models / dry-run"},
        }
    if method == "dora":
        return {
            "apple_silicon_mps": {"supported": True, "notes": "higher memory overhead vs LoRA"},
            "cuda_ampere_plus": {"supported": True, "notes": "bf16 recommended"},
            "cpu_reference": {"supported": True, "notes": "reference verification only"},
        }
    return {
        "apple_silicon_mps": {"supported": True, "notes": "rank-stabilized scaling"},
        "cuda_ampere_plus": {"supported": True, "notes": "bf16/fp16 PEFT"},
        "cpu_reference": {"supported": True, "notes": "reference verification only"},
    }


def build_adapter_comparison_spec(
    *,
    base_model: str,
    params_b: float,
    dataset_sha256: str,
    rank: int = 16,
    alpha: int = 32,
    steps: int = 200,
    seed: int = 42,
    methods: tuple[str, ...] = ("lora", "dora", "rslora"),
) -> dict[str, Any]:
    """Build matched-budget DoRA / rsLoRA / LoRA comparison recipes (DF-069)."""
    _check_params_b(params_b)
    if not base_model.strip():
        raise ValueError("base_model is required")
    if len(dataset_sha256.strip()) != 64:
        raise ValueError("dataset_sha256 must be a 64-char SHA-256 hex digest")
    recipes: list[dict[str, Any]] = []
    for method in methods:
        norm = method.strip().lower()
        if norm not in _ADAPTER_METHODS:
            raise ValueError(f"Unsupported adapter method '{method}'")
        recipes.append(
            {
                "method": norm,
                "base_model": base_model.strip(),
                "params_b": float(params_b),
                "dataset_sha256": dataset_sha256.strip().lower(),
                "lora_r": rank,
                "lora_alpha": alpha,
                "use_dora": norm == "dora",
                "use_rslora": norm == "rslora",
                "max_steps": steps,
                "seed": seed,
                "hardware_support": _hardware_support_matrix(norm),
            }
        )
    return {
        "schema_version": 1,
        "kind": "adapter_comparison_spec",
        "matched_budget": {"max_steps": steps, "seed": seed, "lora_r": rank, "lora_alpha": alpha},
        "recipes": recipes,
    }


def save_and_reload_recipe(spec: dict[str, Any], path: Path | str) -> dict[str, Any]:
    """Atomically save a recipe JSON and reload it verifying exact structural equality."""
    out = Path(path)
    atomic_write_text(out, json.dumps(spec, indent=2, sort_keys=True))
    reloaded = json.loads(out.read_text(encoding="utf-8"))
    if reloaded != spec:
        raise ValueError("Recipe round-trip mismatch after reload")
    return reloaded


def mask_responses_only(
    turns: list[dict[str, str]],
    *,
    ignore_index: int = -100,
) -> dict[str, Any]:
    """Compute multi-turn response-only token loss masks (DF-070).

    Masks all ``system`` and ``user`` tokens with ``ignore_index`` (-100) and
    preserves token labels strictly on ``assistant`` responses across turns.
    """
    if not turns:
        raise ValueError("turns must be non-empty")

    tokens: list[str] = []
    labels: list[int | str] = []
    roles: list[str] = []
    assistant_token_count = 0
    masked_token_count = 0

    for idx, turn in enumerate(turns):
        role = str(turn.get("role", "")).strip().lower()
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"turns[{idx}].role must be system, user, or assistant")
        content = str(turn.get("content", ""))
        turn_tokens = re.findall(r"\S+", content)
        for tok in turn_tokens:
            tokens.append(tok)
            roles.append(role)
            if role == "assistant":
                labels.append(tok)
                assistant_token_count += 1
            else:
                labels.append(ignore_index)
                masked_token_count += 1

    return {
        "schema_version": 1,
        "ignore_index": ignore_index,
        "tokens": tokens,
        "labels": labels,
        "roles": roles,
        "assistant_token_count": assistant_token_count,
        "masked_token_count": masked_token_count,
    }


def _verify_sample_reward(sample: dict[str, Any]) -> tuple[bool, float, str]:
    checker = str(sample.get("checker", "exact")).strip().lower()
    output = sample.get("output", "")
    expected = sample.get("expected")

    if checker == "exact":
        ok = str(output).strip() == str(expected).strip()
        return ok, 1.0 if ok else 0.0, "exact_match"
    if checker == "json_keys":
        try:
            parsed = json.loads(str(output))
        except json.JSONDecodeError:
            return False, 0.0, "invalid_json"
        required = set(expected or [])
        ok = isinstance(parsed, dict) and required.issubset(parsed.keys())
        return ok, 1.0 if ok else 0.0, "json_keys_check"
    if checker == "numeric":
        try:
            ok = abs(float(output) - float(expected)) <= float(sample.get("tolerance", 1e-6))
        except (TypeError, ValueError):
            return False, 0.0, "invalid_number"
        return ok, 1.0 if ok else 0.0, "numeric_check"
    raise ValueError(f"Unsupported GRPO checker '{checker}'")


def evaluate_grpo_verifiable_rewards(
    samples: list[dict[str, Any]],
    *,
    resource_budget: dict[str, Any],
    baseline_pass_rate: float,
) -> dict[str, Any]:
    """Evaluate GRPO candidate outputs using deterministic verifiable rewards (DF-071)."""
    if not samples:
        raise ValueError("samples must be non-empty")
    params_b = _check_params_b(resource_budget["params_b"])
    max_steps = int(resource_budget["max_steps"])
    max_memory_gb = float(resource_budget["max_memory_gb"])
    observed_steps = int(resource_budget.get("observed_steps", 0))
    observed_memory_gb = float(resource_budget.get("observed_memory_gb", 0.0))

    within_budget = observed_steps <= max_steps and observed_memory_gb <= max_memory_gb
    details: list[dict[str, Any]] = []
    passed = 0
    for idx, sample in enumerate(samples):
        ok, reward, reason = _verify_sample_reward(sample)
        if ok:
            passed += 1
        details.append({"index": idx, "passed": ok, "reward": reward, "reason": reason})

    pass_rate = passed / len(samples)
    return {
        "schema_version": 1,
        "params_b": params_b,
        "sample_count": len(samples),
        "passed_count": passed,
        "candidate_pass_rate": round(pass_rate, 6),
        "baseline_pass_rate": round(float(baseline_pass_rate), 6),
        "delta_vs_baseline": round(pass_rate - float(baseline_pass_rate), 6),
        "within_resource_budget": within_budget,
        "details": details,
    }


def validate_preference_dataset(method: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate distinct dataset schemas required by DPO, KTO, and SimPO (DF-072)."""
    norm = method.strip().lower()
    if norm not in _PREFERENCE_METHODS:
        raise ValueError(f"Unsupported preference method '{method}'; expected one of {sorted(_PREFERENCE_METHODS)}")
    if not rows:
        raise ValueError("Preference dataset rows must be non-empty")

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise TypeError(f"rows[{idx}] must be a dict")
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError(f"rows[{idx}].prompt must be a non-empty string")
        if norm in {"dpo", "simpo"}:
            if not isinstance(row.get("chosen"), str) or not row["chosen"].strip():
                raise ValueError(f"rows[{idx}].chosen is required for {norm.upper()}")
            if not isinstance(row.get("rejected"), str) or not row["rejected"].strip():
                raise ValueError(f"rows[{idx}].rejected is required for {norm.upper()}")
        else:
            if not isinstance(row.get("completion"), str) or not row["completion"].strip():
                raise ValueError(f"rows[{idx}].completion is required for KTO")
            if not isinstance(row.get("label"), bool):
                raise TypeError(f"rows[{idx}].label must be bool for KTO")

    required_fields = ["prompt", "completion", "label"] if norm == "kto" else ["prompt", "chosen", "rejected"]
    return {
        "method": norm,
        "valid": True,
        "row_count": len(rows),
        "required_fields": required_fields,
    }


def compare_preference_methods(
    dpo_metrics: dict[str, Any],
    kto_metrics: dict[str, Any],
    simpo_metrics: dict[str, Any],
    *,
    budget: dict[str, Any],
) -> dict[str, Any]:
    """Compare DPO, KTO, and SimPO under matched budget constraints (DF-072)."""
    _check_params_b(budget["params_b"])
    entries = {"dpo": dpo_metrics, "kto": kto_metrics, "simpo": simpo_metrics}
    for name, metrics in entries.items():
        if metrics.get("max_steps") != budget.get("max_steps"):
            raise ValueError(f"{name.upper()} max_steps does not match shared budget")
        if metrics.get("dataset_rows") != budget.get("dataset_rows"):
            raise ValueError(f"{name.upper()} dataset_rows does not match shared budget")

    dpo_score = float(dpo_metrics["score"])
    return {
        "schema_version": 1,
        "budget": copy.deepcopy(budget),
        "comparison": {
            name: {
                "score": float(metrics["score"]),
                "delta_vs_dpo": round(float(metrics["score"]) - dpo_score, 6),
                "peak_memory_gb": metrics.get("peak_memory_gb"),
            }
            for name, metrics in entries.items()
        },
    }


def evaluate_cpt_run(
    corpus_meta: dict[str, Any],
    *,
    target_domain_before: float,
    target_domain_after: float,
    general_before: float,
    general_after: float,
    params_b: float,
    forgetting_threshold: float = 0.03,
) -> dict[str, Any]:
    """Gate CPT corpus licensing and report domain gain vs forgetting delta (DF-073)."""
    _check_params_b(params_b)
    if not corpus_meta.get("license_verified"):
        raise PermissionError("CPT corpus license_verified=True is required")
    license_id = str(corpus_meta.get("license", "")).strip().lower()
    if not license_id or any(tok in license_id for tok in _RESTRICTED_CPT_TOKENS):
        raise PermissionError(f"CPT corpus license not permitted: '{license_id}'")
    if license_id not in _ALLOWED_CPT_LICENSES:
        raise PermissionError(f"CPT corpus license not in allowlist: '{license_id}'")

    target_gain = round(float(target_domain_after) - float(target_domain_before), 6)
    forgetting_delta = round(float(general_after) - float(general_before), 6)
    forgetting_alert = forgetting_delta < -abs(forgetting_threshold)
    return {
        "schema_version": 1,
        "corpus_id": str(corpus_meta.get("corpus_id", "unnamed")),
        "license": license_id,
        "params_b": float(params_b),
        "target_gain": target_gain,
        "forgetting_delta": forgetting_delta,
        "forgetting_threshold": abs(forgetting_threshold),
        "forgetting_alert": forgetting_alert,
    }


__all__ = [
    "MAX_CONSUMER_PARAMS_B",
    "build_adapter_comparison_spec",
    "compare_preference_methods",
    "evaluate_cpt_run",
    "evaluate_grpo_verifiable_rewards",
    "mask_responses_only",
    "save_and_reload_recipe",
    "validate_preference_dataset",
]
