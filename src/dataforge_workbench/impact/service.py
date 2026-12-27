"""Workspace operations for importing, evaluating, and gating model artifacts."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from uuid import uuid4

from dataforge_workbench.studio.models import _workspace_dir

from .eval_contract import SCORE_SOURCES, redact_provenance, score_source_for_tier
from .gate import ImpactGatePolicy, evaluate_impact_gate
from .importer import artifact_content_issue, import_external_artifact
from .lm_eval_adapter import run_lm_eval_harness
from .lora_sweep import run_lora_scale_sweep
from .models import (
    ImpactArtifact,
    ImpactComparison,
    ImpactError,
    ImpactEvalRun,
    ImpactEvalSample,
)
from .paired_stats import compare_eval_runs
from .report_export import _sanitize_artifact_payload, export_impact_report
from .report_ingest import ingest_external_report
from .store import ImpactStore
from .xray import diff_model_xray, inspect_model_xray


def _public_report_artifact(artifact: ImpactArtifact, eval_provenance: Any) -> dict[str, Any]:
    payload = _sanitize_artifact_payload(artifact.to_dict())
    payload["evaluation_provenance"] = eval_provenance
    return payload


def _parse_model_args(model_args: Any) -> dict[str, str]:
    parsed: dict[str, str] = {}
    if isinstance(model_args, Mapping):
        for raw_key, raw_value in model_args.items():
            key = str(raw_key).strip().lower()
            value = str(raw_value).strip()
            if key in parsed and parsed[key] != value:
                raise ImpactError("DF702", f"Conflicting lm_eval model_args entries for '{key}'")
            parsed[key] = value
        return parsed
    if isinstance(model_args, str):
        for part in model_args.split(","):
            if "=" not in part:
                continue
            raw_key, raw_value = part.split("=", 1)
            key = raw_key.strip().lower()
            value = raw_value.strip()
            if key in parsed and parsed[key] != value:
                raise ImpactError("DF702", f"Conflicting lm_eval model_args entries for '{key}'")
            parsed[key] = value
    return parsed


def _resolve_binding_path(raw: str, label: str) -> Path:
    if not raw:
        raise ImpactError("DF702", f"lm_eval model_args '{label}' must reference the registered artifact path")
    try:
        return Path(raw).expanduser().resolve()
    except (OSError, ValueError) as exc:
        raise ImpactError("DF702", f"Invalid lm_eval model_args '{label}' path: {exc}") from exc


def _verify_lm_eval_artifact_binding(
    artifact: ImpactArtifact,
    model_args: Any,
    *,
    base_artifact: ImpactArtifact | None = None,
) -> None:
    parsed = _parse_model_args(model_args)
    expected = _resolve_binding_path(artifact.source_path, "source_path")
    if artifact.artifact_kind == "peft_lora_adapter":
        peft_raw = parsed.get("peft", "")
        if not peft_raw or _resolve_binding_path(peft_raw, "peft") != expected:
            raise ImpactError(
                "DF702",
                "lm_eval model_args 'peft' must match the registered adapter artifact path",
            )
        if base_artifact is not None and parsed.get("pretrained"):
            base_expected = _resolve_binding_path(base_artifact.source_path, "base_artifact")
            if _resolve_binding_path(parsed["pretrained"], "pretrained") != base_expected:
                raise ImpactError(
                    "DF702",
                    "lm_eval model_args 'pretrained' must match the linked base artifact path",
                )
        # The stock launcher binds files but cannot apply registry-only tuning.
        if not artifact.adapter_enabled or artifact.lora_scale != 1.0:
            raise ImpactError(
                "DF704",
                "lm_eval cannot apply this LoRA state. Evaluate the base artifact without peft "
                "for OFF, or enable the adapter at scale 1.0 before evaluating it.",
            )
        return

    target_key = "pretrained" if "pretrained" in parsed else ("model_path" if "model_path" in parsed else "")
    target_raw = parsed.get(target_key, "") if target_key else ""
    if not target_raw or _resolve_binding_path(target_raw, target_key or "pretrained") != expected:
        raise ImpactError(
            "DF702",
            "lm_eval model_args 'pretrained' or 'model_path' must match the registered artifact path",
        )


def _legacy_unapplied_lora(run: ImpactEvalRun, artifact: ImpactArtifact) -> bool:
    """Do not promote old HF results whose labels came from the registry, not inference."""
    meta = run.metadata
    if (artifact.artifact_kind != "peft_lora_adapter" or run.verification_tier != "VERIFIED_HARNESS"
            or run.harness != "lm_eval" or meta.get("source_kind") != "lm_eval_harness"):
        return False
    provenance = meta.get("provenance")
    config = provenance.get("config") if isinstance(provenance, Mapping) else None
    if not isinstance(config, Mapping) or config.get("model") not in ("hf", "hf-auto", "huggingface"):
        return False
    scale = meta.get("lora_scale")
    return meta.get("adapter_enabled") is False or (type(scale) in (int, float) and scale != 1.0)


def _paired_run(run: ImpactEvalRun) -> dict[str, Any]:
    raw_source = run.metadata.get("score_source")
    if run.verification_tier == "REPORT_ONLY_UNVERIFIED":
        score_source = "user_imported"
    elif isinstance(raw_source, str) and raw_source in SCORE_SOURCES:
        score_source = raw_source
    else:
        score_source = score_source_for_tier(run.verification_tier)
    return {
        "metrics": run.metrics,
        "eval_id": run.eval_id, "split": run.split, "verification_tier": run.verification_tier, "stale": run.stale,
        "score_source": score_source,
        "artifact_digest": run.metadata.get("artifact_digest"),
        "suite_digest": run.metadata.get("suite_digest", run.dataset_digest),
        "contamination_status": run.metadata.get("contamination_status"),
        "lora_scale": run.metadata.get("lora_scale"), "provenance": run.metadata.get("provenance"),
        "verified_clean_provenance": run.metadata.get("verified_clean_provenance"),
    }


def _contamination_status(baseline: dict[str, Any], candidate: dict[str, Any]) -> str:
    statuses = {baseline["contamination_status"], candidate["contamination_status"]}
    if "CONTAMINATED" in statuses:
        return "CONTAMINATED"
    return "CLEAN" if statuses == {"CLEAN"} else "CONTAMINATION_UNKNOWN"


class ImpactService:
    def __init__(self, workspace: str | Path) -> None:
        self.workspace = _workspace_dir(workspace)
        self.store = ImpactStore.for_workspace(self.workspace)

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _artifact(self, artifact_id: str) -> ImpactArtifact:
        artifact = self.store.get_artifact(artifact_id)
        if artifact is None:
            raise ImpactError("DF701", f"Unknown impact artifact {artifact_id}")
        return artifact

    def _eval(self, eval_id: str) -> ImpactEvalRun:
        run = self.store.get_eval_run(eval_id)
        if run is None:
            raise ImpactError("DF701", f"Unknown impact evaluation {eval_id}")
        return run

    def import_artifact(
        self, path: str | Path, *, artifact_kind: str | None = None, model_family: str = "text_llm",
        trainer_source: str = "unknown", base_artifact_id: str | None = None, allow_unpinned_base: bool = True,
    ) -> dict[str, Any]:
        artifact = import_external_artifact(
            self.store, path, artifact_kind=artifact_kind, model_family=model_family, trainer_source=trainer_source,
            base_artifact_id=base_artifact_id, allow_unpinned_base=allow_unpinned_base,
        )
        return {"artifact": artifact.to_dict()}

    def list_artifacts(self) -> dict[str, Any]:
        return {
            "artifacts": [artifact.to_dict() for artifact in self.store.list_artifacts()],
            **self.list_evals(), "comparisons": [item.to_dict() for item in self.store.list_comparisons()],
        }

    def _xray_path(self, target: str | Path) -> Path:
        artifact = self.store.get_artifact(target) if isinstance(target, str) else None
        return Path(artifact.source_path if artifact is not None else target).expanduser()

    def xray_artifact(
        self, artifact_id_or_path: str | Path, *, baseline_id_or_path: str | Path | None = None,
        chunk_bytes: int = 4 * 1024 * 1024,
    ) -> dict[str, Any]:
        path = self._xray_path(artifact_id_or_path)
        if baseline_id_or_path is None:
            return inspect_model_xray(path, chunk_bytes=chunk_bytes)
        return diff_model_xray(self._xray_path(baseline_id_or_path), path, chunk_bytes=chunk_bytes)

    def _source_issues(self, *roles: tuple[str, ImpactArtifact | None]) -> list[str]:
        # A release often IS the candidate, and an adapter can share its
        # baseline. Cache only within this operation, never between gates.
        checked: dict[str, str | None] = {}
        issues = []

        def check(role: str, artifact: ImpactArtifact) -> None:
            if artifact.artifact_id not in checked:
                checked[artifact.artifact_id] = artifact_content_issue(artifact)
            if issue := checked[artifact.artifact_id]:
                issues.append(f"{role} artifact {issue}")

        for role, artifact in roles:
            if artifact is None:
                continue
            check(role, artifact)
            if artifact.base_artifact_id:
                base = self.store.get_artifact(artifact.base_artifact_id)
                if base is None:
                    issues.append(f"{role} base artifact is unavailable")
                else:
                    check(f"{role} base", base)
        return issues

    def _require_current(self, artifact: ImpactArtifact) -> None:
        if issues := self._source_issues(("Evaluation", artifact)):
            raise ImpactError("DF701", f"{issues[0]}; re-import before evaluation")

    def _checked_metrics(
        self, metrics: dict[str, Any], before: ImpactEvalRun, after: ImpactEvalRun,
        baseline: ImpactArtifact, candidate: ImpactArtifact, release: ImpactArtifact | None,
    ) -> dict[str, Any]:
        stale = self._stale_reasons(before, baseline, "Baseline") + self._stale_reasons(after, candidate, "Candidate")
        issues = self._source_issues(("Baseline", baseline), ("Candidate", candidate), ("Release", release))
        if not stale and not issues:
            return metrics
        updated = dict(metrics)
        if metrics["status"] not in {"NOT_COMPARABLE", "CONTAMINATED"}:
            updated["status"] = "STALE"
        updated["status_reasons"] = list(dict.fromkeys([*metrics.get("status_reasons", []), *stale, *issues]))
        if issues:
            updated["artifact_issues"] = issues
        return updated

    def _save_eval(self, artifact: ImpactArtifact, payload: dict[str, Any]) -> dict[str, Any]:
        self._require_current(artifact)
        samples = [ImpactEvalSample(
            sample_id=row["sample_id"], passed=row["passed"], score=row["score"],
            source_group_id=redact_provenance(row.get("source_group_id")),
            metrics=redact_provenance(row["metrics"]) if isinstance(row.get("metrics"), dict) else {},
            metadata=redact_provenance({
                **(row["metadata"] if isinstance(row.get("metadata"), dict) else {}),
                **{key: value for key, value in row.items()
                   if key not in {"sample_id", "passed", "score", "metrics", "metadata", "source_group_id"}},
            }),
        ) for row in payload["samples"]]
        provenance = payload.get("provenance", {})
        run = ImpactEvalRun(
            eval_id=f"imp_eval_{uuid4().hex}", artifact_id=artifact.artifact_id,
            verification_tier=payload["verification_tier"], dataset_digest=payload["suite_digest"],
            split=payload["split"], harness="lm_eval" if provenance.get("report_format") == "lm_eval" else None,
            metrics=redact_provenance(payload["summary"]),
            metadata={
                "artifact_digest": artifact.content_digest, "suite_digest": payload["suite_digest"],
                "contamination_status": payload["contamination_status"], "lora_scale": artifact.lora_scale,
                "adapter_enabled": artifact.adapter_enabled, "provenance": provenance,
                "score_source": score_source_for_tier(payload["verification_tier"]),
                "verified_clean_provenance": provenance.get("verified_clean_provenance") is True,
                "source_eval_id": redact_provenance(payload["eval_id"]), "source_kind": payload["source_kind"],
                "source_platform": payload.get("source_platform"), "eval_params_digest": payload["eval_params_digest"],
                "contamination_reasons": payload.get("contamination_reasons", []),
            },
        )
        self.store.save_eval_run(run, samples)
        return {"eval_run": run.to_dict(), "sample_count": len(samples)}

    def ingest_eval(
        self, artifact_id: str, report_path: str | Path, *, source_platform: str = "external", split: str = "unknown",
        metric_name: str | None = None, pass_threshold: float = 0.5, train_sample_digests: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        artifact = self._artifact(artifact_id)
        return self._save_eval(artifact, ingest_external_report(
            report_path, source_platform=source_platform, split=split, metric_name=metric_name,
            pass_threshold=pass_threshold, train_sample_digests=train_sample_digests,
        ))

    def run_lm_eval(
        self, artifact_id: str, *, model: str, model_args: Any, tasks: str | list[str] | tuple[str, ...],
        output_path: str | Path, limit: float | None = None, batch_size: str | int = "auto", split: str = "held_out",
        metric_key: str | None = None, pass_threshold: float = 0.5, runner: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        artifact = self._artifact(artifact_id)
        base_artifact = self.store.get_artifact(artifact.base_artifact_id) if artifact.base_artifact_id else None
        _verify_lm_eval_artifact_binding(artifact, model_args, base_artifact=base_artifact)
        self._require_current(artifact)
        return self._save_eval(artifact, run_lm_eval_harness(
            model=model, model_args=model_args, tasks=tasks, output_path=output_path, limit=limit,
            batch_size=batch_size, split=split, metric_key=metric_key, pass_threshold=pass_threshold, runner=runner,
        ))

    def list_evals(self, artifact_id: str | None = None) -> dict[str, Any]:
        return {"eval_runs": [run.to_dict() for run in self.store.list_eval_runs(artifact_id)]}

    @staticmethod
    def _stale_reasons(run: ImpactEvalRun, artifact: ImpactArtifact, role: str) -> list[str]:
        if run.stale:
            return [f"{role} evaluation is marked stale"]
        reasons = []
        if not run.metadata.get("artifact_digest"):
            reasons.append(f"{role} artifact digest unavailable")
        for field, value in (("artifact_digest", artifact.content_digest), ("lora_scale", artifact.lora_scale),
                             ("adapter_enabled", artifact.adapter_enabled)):
            if field in run.metadata and run.metadata[field] != value:
                reasons.append(f"{role} {field} changed after evaluation")
        if _legacy_unapplied_lora(run, artifact):
            reasons.append(f"{role} HF evaluation did not verify the recorded LoRA state")
        return reasons

    def compare_evals(
        self, baseline_eval_id: str, candidate_eval_id: str, *, release_artifact_id: str | None = None,
        min_samples: int = 20, min_discordant: int = 5, alpha: float = 0.05, n_resamples: int = 2000,
        aa_noise_band: float | None = None, min_coverage_ratio: float | None = None,
    ) -> dict[str, Any]:
        before, after = self._eval(baseline_eval_id), self._eval(candidate_eval_id)
        baseline, candidate = _paired_run(before), _paired_run(after)
        current = self._artifact(after.artifact_id)
        release = self._artifact(release_artifact_id) if release_artifact_id is not None else None
        metrics = compare_eval_runs(
            baseline, self.store.get_eval_samples(baseline_eval_id), candidate, self.store.get_eval_samples(candidate_eval_id),
            current_candidate_digest=current.content_digest, current_lora_scale=current.lora_scale,
            release_artifact=release.content_digest if release else None, min_samples=min_samples,
            min_discordant=min_discordant, alpha=alpha, n_resamples=n_resamples,
            aa_noise_band=aa_noise_band, min_coverage_ratio=min_coverage_ratio,
        )
        metrics = self._checked_metrics(metrics, before, after, self._artifact(before.artifact_id), current, release)
        contamination = _contamination_status(baseline, candidate)
        comparison = self.store.save_comparison(ImpactComparison(
            comparison_id=f"imp_cmp_{uuid4().hex}", baseline_eval_id=baseline_eval_id,
            candidate_eval_id=candidate_eval_id, status=metrics["status"], contamination_status=contamination,
            metrics=metrics, metadata={"release_artifact_id": release_artifact_id},
        ))
        return {"comparison_id": comparison.comparison_id, "contamination_status": contamination, **metrics}

    def calibrate_aa(self, eval_id: str, *, min_samples: int = 20) -> dict[str, Any]:
        result = self.compare_evals(eval_id, eval_id, min_samples=min_samples)
        ci = result["bootstrap_pass_rate"]
        delta = result["pass_rate_delta"]
        observed = abs(delta) if delta is not None else None
        width = (ci["ci_high"] - ci["ci_low"]) / 2 if ci["ci_low"] is not None else None
        return {
            "schema": "dataforge.impact.aa_calibration.v1", "eval_id": eval_id,
            "comparison_id": result["comparison_id"], "sample_count": result["n_paired"],
            "status": result["status"], "status_reasons": result["status_reasons"],
            "observed_abs_delta": observed, "ci_half_width": width,
            "suggested_aa_noise_band": max(observed, width) if observed is not None and width is not None else None,
            "limitation": "Self-comparison cannot estimate variation across independent runs.",
        }

    def _gate_context(self, comparison_id: str, release_artifact_id: str | None) -> tuple[
        ImpactComparison, ImpactEvalRun, ImpactEvalRun, ImpactArtifact, ImpactArtifact, ImpactArtifact | None,
    ]:
        comparison = self.store.get_comparison(comparison_id)
        if comparison is None:
            raise ImpactError("DF701", f"Unknown impact comparison {comparison_id}")
        before = self._eval(comparison.baseline_eval_id)
        after = self._eval(comparison.candidate_eval_id)
        baseline = self._artifact(before.artifact_id)
        candidate = self._artifact(after.artifact_id)
        if release_artifact_id is None:
            release_artifact_id = comparison.metadata.get("release_artifact_id")
        release = self._artifact(release_artifact_id) if release_artifact_id is not None else None
        metrics = self._checked_metrics(
            {**comparison.metrics, "status": comparison.status}, before, after, baseline, candidate, release,
        )
        comparison = replace(comparison, status=metrics["status"], metrics=metrics)
        return comparison, before, after, baseline, candidate, release

    def run_gate(
        self, comparison_id: str, *, release_artifact_id: str | None = None, xray_baseline: str | Path | None = None,
        xray_candidate: str | Path | None = None, policy: ImpactGatePolicy | None = None,
    ) -> dict[str, Any]:
        xray = None
        if xray_baseline is not None and xray_candidate is not None:
            xray = self.xray_artifact(xray_candidate, baseline_id_or_path=xray_baseline)
            # Diff rows can contain null metrics even when a changed tensor contains NaN or infinity.
            xray.update(baseline=self.xray_artifact(xray_baseline), candidate=self.xray_artifact(xray_candidate))
        elif xray_baseline is not None or xray_candidate is not None:
            xray = self.xray_artifact(xray_baseline if xray_candidate is None else xray_candidate)
        comparison, _, after, _, _, release = self._gate_context(comparison_id, release_artifact_id)
        gate = evaluate_impact_gate(comparison.to_dict(), policy=policy, xray=xray, release_artifact=release, candidate_eval=after)
        return {**gate, "comparison_id": comparison_id}

    def export_report(
        self, comparison_id: str, *, output_dir: str | Path | None = None, stem: str = "impact_report",
        release_artifact_id: str | None = None, policy: ImpactGatePolicy | None = None, xray: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        comparison, before, after, baseline, candidate, release = self._gate_context(comparison_id, release_artifact_id)
        gate = evaluate_impact_gate(comparison.to_dict(), policy=policy, xray=xray, release_artifact=release, candidate_eval=after)
        comparison = replace(comparison, gate_verdict=gate["verdict"], metadata={
            **comparison.metadata, "release_artifact_id": release.artifact_id if release else None,
            "release_artifact_digest": release.content_digest if release else None,
        })
        return export_impact_report(
            comparison, gate_result=gate, xray=xray,
            baseline_artifact=_public_report_artifact(baseline, before.metadata.get("provenance")),
            candidate_artifact=_public_report_artifact(candidate, after.metadata.get("provenance")),
            output_dir=self.workspace / "studio" / "impact_reports" if output_dir is None else output_dir, stem=stem,
        )

    def sweep_lora(
        self, artifact_id: str, *, scales: Iterable[float], enabled: bool = True,
        evaluator: Callable[[ImpactArtifact, float, bool], Any] | None = None,
    ) -> dict[str, Any]:
        sweep = run_lora_scale_sweep(self.store, artifact_id, scales=scales, enabled=enabled, evaluator=evaluator)
        return {"sweep": sweep.to_dict(), "artifact": self._artifact(artifact_id).to_dict()}
