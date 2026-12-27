import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearBehaviorFlag, getPendingBehaviorFlag } from "./behaviorFlagStore";
import type {
  ImpactArtifact,
  ImpactComparison,
  ImpactEvalRun,
  ImpactGateResult,
  ImpactInventory,
  ImpactStoredComparison,
} from "./desktopIpc";
import { ForgeImpactPanel } from "./ForgeImpactPanel";
import { LanguageProvider, languageKey } from "./i18n";
import { impactStrings } from "./impactStrings";
import { EvalLabPage } from "./studio/EvalLabPage";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

const createdAt = "2026-12-27T00:00:00Z";
const baseArtifact: ImpactArtifact = {
  schema: "dataforge.impact.artifact.v1",
  artifact_id: "base-model",
  content_digest: "a".repeat(64),
  source_path: "/models/base",
  artifact_kind: "hf_checkpoint",
  model_family: "text_llm",
  trainer_source: "generic_hf",
  model_id: null,
  model_revision: null,
  base_artifact_id: null,
  base_model_name_or_path: null,
  base_revision: null,
  lora_r: null,
  lora_alpha: null,
  target_modules: [],
  lora_scale: 1,
  adapter_enabled: true,
  metadata: {},
  created_at: createdAt,
};
const candArtifact: ImpactArtifact = {
  ...baseArtifact,
  artifact_id: "cand-model",
  content_digest: "b".repeat(64),
  source_path: "/models/cand",
};

function makeEval(id: string, artifactId: string, tier: ImpactEvalRun["verification_tier"]): ImpactEvalRun {
  return {
    schema: "dataforge.impact.eval_run.v1",
    eval_id: id,
    artifact_id: artifactId,
    verification_tier: tier,
    dataset_digest: "ds-1",
    split: "held_out",
    harness: tier === "VERIFIED_HARNESS" ? "lm_eval" : "local",
    metrics: {},
    metadata: {},
    stale: false,
    stale_reason: null,
    created_at: createdAt,
  };
}

const ci = { mean_delta: 0.05, ci_low: -0.1, ci_high: 0.2, alpha: 0.05, n_resamples: 2000 };

function makeComparison(baseEvalId: string, candEvalId: string, scoreSource: "live_eval" | "machine_run" | "user_imported"): ImpactComparison {
  return {
    comparison_id: "cmp-df103",
    status: "COMPARABLE",
    status_reasons: [],
    baseline_eval_id: baseEvalId,
    candidate_eval_id: candEvalId,
    score_source: scoreSource,
    score_provenance: {
      baseline: scoreSource,
      candidate: scoreSource,
      effective: scoreSource,
      verified_live: scoreSource !== "user_imported",
    },
    summary_counts: { fixed: 2, regressed: 1, unchecked: 1 },
    n_paired: 10,
    unmatched_baseline_count: 1,
    unmatched_candidate_count: 0,
    matrix: { pass_to_pass: 6, fail_to_pass: 2, pass_to_fail: 1, fail_to_fail: 1 },
    baseline_pass_rate: 0.7,
    candidate_pass_rate: 0.8,
    pass_rate_delta: 0.1,
    regression_rate: 0.1,
    improvement_rate: 0.2,
    n_discordant: 3,
    insufficient_discordant: true,
    mcnemar: { n01: 2, n10: 1, p_value: 1, chi2_corrected: 0 },
    bootstrap_pass_rate: ci,
    bootstrap_score: ci,
    contamination_status: "CLEAN",
    regression_sample_ids: ["reg-case-1"],
    improvement_sample_ids: ["fix-case-1", "fix-case-2"],
    unchecked_sample_ids: ["miss-case-1"],
    sample_details: {
      "reg-case-1": {
        sample_id: "reg-case-1",
        bucket: "regressed",
        prompt: "Return JSON with status ok",
        baseline_output: '{"status":"ok"}',
        candidate_output: "not valid json",
        baseline_passed: true,
        candidate_passed: false,
      },
      "fix-case-1": {
        sample_id: "fix-case-1",
        bucket: "fixed",
        prompt: "Greet politely",
        baseline_passed: false,
        candidate_passed: true,
      },
      "fix-case-2": {
        sample_id: "fix-case-2",
        bucket: "fixed",
        prompt: "Summarize paragraph",
        baseline_passed: false,
        candidate_passed: true,
      },
      "miss-case-1": {
        sample_id: "miss-case-1",
        bucket: "unchecked",
        prompt: "Holdout translation",
        missing_side: "candidate",
      },
    },
  };
}

function makeStored(cmp: ImpactComparison): ImpactStoredComparison {
  return {
    schema: "dataforge.impact.comparison.v1",
    comparison_id: cmp.comparison_id,
    baseline_eval_id: cmp.baseline_eval_id,
    candidate_eval_id: cmp.candidate_eval_id,
    status: "COMPARABLE",
    contamination_status: "CLEAN",
    gate_verdict: "FAIL",
    metrics: cmp,
    metadata: {},
    created_at: createdAt,
  };
}

describe("DF-103 ForgeImpactPanel", () => {
  beforeEach(() => {
    const storage = new Map<string, string>();
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => storage.get(key) ?? null,
      setItem: (key: string, value: string) => storage.set(key, value),
    });
    clearBehaviorFlag();
    invokeMock.mockReset();
  });

  afterEach(() => {
    clearBehaviorFlag();
    cleanup();
    vi.unstubAllGlobals();
  });

  it("renders EN decision counters, provenance badge, drilldown, and sends regressed case to Behavior Lab", async () => {
    const baseEval = makeEval("ev-base", baseArtifact.artifact_id, "VERIFIED_LOCAL");
    const candEval = makeEval("ev-cand", candArtifact.artifact_id, "VERIFIED_LOCAL");
    const cmp = makeComparison(baseEval.eval_id, candEval.eval_id, "live_eval");
    const inventory: ImpactInventory = {
      artifacts: [baseArtifact, candArtifact],
      eval_runs: [baseEval, candEval],
      comparisons: [makeStored(cmp)],
    };
    const gate: ImpactGateResult = {
      schema: "dataforge.impact.gate.v1",
      verdict: "FAIL",
      exit_code: 1,
      reasons: ["regression_rate_outside_policy"],
      policy: {
        max_regression_rate: 0.02,
        max_pass_to_fail: null,
        min_pass_rate: 0,
        min_samples: 10,
        require_stat_sig_improvement: false,
        alpha: 0.05,
        require_exact_release_artifact: true,
        allow_contamination_unknown: false,
        allow_report_only: false,
        reject_xray_nan_inf: true,
        max_relative_weight_delta: null,
      },
      score_source: "live_eval",
      release_artifact_verified: true,
      comparison_id: cmp.comparison_id,
    };

    invokeMock.mockImplementation(async (command: string) => {
      if (command === "impact_list_artifacts") return inventory;
      if (command === "impact_gate") return gate;
      if (command === "behavior_list") return { cases: [] };
      throw new Error(`Unexpected command ${command}`);
    });

    window.localStorage.setItem(languageKey, "en");
    const copy = impactStrings("en");
    render(
      <LanguageProvider>
        <ForgeImpactPanel />
        <EvalLabPage ready />
      </LanguageProvider>,
    );

    await waitFor(() => expect(screen.getByLabelText(copy.savedComparison)).toBeEnabled());
    fireEvent.change(screen.getByLabelText(copy.savedComparison), { target: { value: cmp.comparison_id } });

    const group = await screen.findByRole("group", { name: copy.impactCountersLabel });
    expect(within(group).getByRole("button", { name: /Fixed 2/ })).toBeVisible();
    expect(within(group).getByRole("button", { name: /Regressed 1/ })).toBeVisible();
    expect(within(group).getByRole("button", { name: /Unchecked 1/ })).toBeVisible();
    expect(within(group).getByText(/live_eval/)).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: copy.runGate }));
    const verdict = (await screen.findByText(copy.gateTitle)).closest(".impact-verdict") as HTMLElement;
    expect(within(verdict).getByText(/live_eval/)).toBeVisible();

    // Open Regressed drilldown and send case back to Behavior Lab
    fireEvent.click(within(group).getByRole("button", { name: /Regressed 1/ }));
    const drilldown = (await screen.findByText(`${copy.drilldownTitle} — ${copy.regressedCount} (1)`)).closest("section")!;
    expect(within(drilldown).getByText("reg-case-1")).toBeVisible();
    expect(within(drilldown).getByText("Return JSON with status ok")).toBeVisible();
    fireEvent.click(within(drilldown).getByRole("button", { name: copy.sendToBehaviorLab }));

    const pending = getPendingBehaviorFlag();
    expect(pending?.origin).toBe("forge_impact");
    expect(pending?.task).toBe("reg-case-1");
    expect(pending?.runtimeAttestation.comparison_id).toBe(cmp.comparison_id);
    expect(pending?.runtimeAttestation.score_source).toBe("live_eval");
    expect(await screen.findByText("Flagged regression from Forge Impact")).toBeVisible();
  });

  it("renders VI labels and unverified note for user_imported reports", async () => {
    const baseEval = makeEval("ev-base-vi", baseArtifact.artifact_id, "REPORT_ONLY_UNVERIFIED");
    const candEval = makeEval("ev-cand-vi", candArtifact.artifact_id, "REPORT_ONLY_UNVERIFIED");
    const cmp = makeComparison(baseEval.eval_id, candEval.eval_id, "user_imported");
    const inventory: ImpactInventory = {
      artifacts: [baseArtifact, candArtifact],
      eval_runs: [baseEval, candEval],
      comparisons: [makeStored(cmp)],
    };
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "impact_list_artifacts") return inventory;
      throw new Error(`Unexpected command ${command}`);
    });

    window.localStorage.setItem(languageKey, "vi");
    const copy = impactStrings("vi");
    render(
      <LanguageProvider>
        <ForgeImpactPanel />
      </LanguageProvider>,
    );

    await waitFor(() => expect(screen.getByLabelText(copy.savedComparison)).toBeEnabled());
    fireEvent.change(screen.getByLabelText(copy.savedComparison), { target: { value: cmp.comparison_id } });

    const group = await screen.findByRole("group", { name: copy.impactCountersLabel });
    expect(within(group).getByRole("button", { name: /Sửa được 2/ })).toBeVisible();
    expect(within(group).getByRole("button", { name: /Hỏng thêm 1/ })).toBeVisible();
    expect(within(group).getByRole("button", { name: /Chưa kiểm tra 1/ })).toBeVisible();
    expect(within(group).getByText(/user_imported/)).toBeVisible();
    expect(screen.getByText(copy.scoreSourceNoteImported)).toBeVisible();
  });
});
