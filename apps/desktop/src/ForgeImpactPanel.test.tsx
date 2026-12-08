import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
  ImpactArtifact,
  ImpactComparison,
  ImpactEvalRun,
  ImpactGateResult,
  ImpactInventory,
  ImpactStoredComparison,
  ImpactSweepResult,
  ImpactXrayDiff,
  ImpactXrayInspection,
} from "./desktopIpc";
import { ForgeImpactPanel } from "./ForgeImpactPanel";
import { LanguageProvider, languageKey } from "./i18n";
import { impactStrings } from "./impactStrings";
import { EvalLabPage } from "./studio/EvalLabPage";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

const createdAt = "2026-12-08T00:00:00Z";
const base: ImpactArtifact = {
  schema: "dataforge.impact.artifact.v1", artifact_id: "base-model", content_digest: "base-sha256",
  source_path: "/models/base", artifact_kind: "hf_checkpoint", model_family: "text_llm", trainer_source: "generic_hf",
  model_id: null, model_revision: null, base_artifact_id: null, base_model_name_or_path: null,
  base_revision: null, lora_r: null, lora_alpha: null, target_modules: [], lora_scale: 1,
  adapter_enabled: true, metadata: {}, created_at: createdAt,
};
const adapter: ImpactArtifact = {
  ...base, artifact_id: "candidate-lora", content_digest: "candidate-sha256", source_path: "/models/new adapter",
  artifact_kind: "peft_lora_adapter", model_family: "vlm", trainer_source: "peft", base_artifact_id: base.artifact_id,
  lora_r: 4, lora_alpha: 8, lora_scale: 0.75,
};
const baseEval: ImpactEvalRun = {
  schema: "dataforge.impact.eval_run.v1", eval_id: "eval-base", artifact_id: base.artifact_id,
  verification_tier: "VERIFIED_HARNESS", dataset_digest: "dataset", split: "held_out", harness: "lm_eval",
  metrics: {}, metadata: {}, stale: false, stale_reason: null, created_at: createdAt,
};
const candidateEval: ImpactEvalRun = { ...baseEval, eval_id: "eval-candidate", artifact_id: adapter.artifact_id };
const ci = { mean_delta: 0.05, ci_low: -0.1, ci_high: 0.2, alpha: 0.05, n_resamples: 2000 };
const comparison: ImpactComparison = {
  comparison_id: "cmp-1", status: "COMPARABLE", status_reasons: [],
  baseline_eval_id: baseEval.eval_id, candidate_eval_id: candidateEval.eval_id,
  n_paired: 20, unmatched_baseline_count: 0, unmatched_candidate_count: 0,
  matrix: { pass_to_pass: 11, fail_to_pass: 4, pass_to_fail: 3, fail_to_fail: 2 },
  baseline_pass_rate: 0.7, candidate_pass_rate: 0.75, pass_rate_delta: 0.05,
  regression_rate: 0.15, improvement_rate: 0.2, n_discordant: 7, insufficient_discordant: false,
  mcnemar: { n01: 4, n10: 3, p_value: 1, chi2_corrected: 0 },
  bootstrap_pass_rate: ci, bootstrap_score: ci, contamination_status: "CLEAN",
  regression_sample_ids: ["sample-1"], improvement_sample_ids: ["sample-2"],
};
const stored: ImpactStoredComparison = {
  schema: "dataforge.impact.comparison.v1", comparison_id: comparison.comparison_id,
  baseline_eval_id: baseEval.eval_id, candidate_eval_id: candidateEval.eval_id, status: "COMPARABLE",
  contamination_status: "CLEAN", gate_verdict: "INCONCLUSIVE", metrics: comparison, metadata: {},
  created_at: createdAt,
};
const inspect: ImpactXrayInspection = {
  schema_version: "dataforge.impact.xray.v1", source_digest: "base-xray-digest", tensor_count: 18,
  nan_tensor_count: 0, inf_tensor_count: 0, zero_tensor_count: 0, total_parameters: 160, total_bytes: 640,
  dtype_histogram: { F32: 18 }, tensors: [], lora_summary: null, config_summary: null, tokenizer_summary: null,
};
const tensor = {
  name: "model.layers.0.weight", relative_delta: 0.5, delta_l2_norm: 1, cosine_similarity: 0.95,
  max_abs_delta: 0.25, changed: true,
};
const diff: ImpactXrayDiff = {
  schema_version: "dataforge.impact.xray.v1", baseline_digest: inspect.source_digest, candidate_digest: "candidate-xray-digest",
  changed_tensor_count: 8, max_relative_delta: 0.5, mean_relative_delta: 0.3, top_changed_tensors: [tensor],
  added_tensors: [], removed_tensors: [], shape_changed_tensors: [], dtype_changed_tensors: [], tensor_diffs: [tensor],
  adapter_compatibility: {
    compatible: false, matched_modules: [], missing_modules: [{ module_name: "o_proj" }],
    dimension_mismatches: [], unpaired_modules: [],
  },
  config_diff: { added: {}, removed: {}, changed: {} },
  tokenizer_diff: { vocab_size_delta: 0, chat_template_changed: false, added_special_tokens: [], removed_special_tokens: [] },
};
const policy: ImpactGateResult["policy"] = {
  max_regression_rate: 0.02, max_pass_to_fail: null, min_pass_rate: 0, min_samples: 20,
  require_stat_sig_improvement: false, alpha: 0.05, require_exact_release_artifact: true,
  allow_contamination_unknown: false, allow_report_only: false, reject_xray_nan_inf: true, max_relative_weight_delta: null,
};
let inventory: ImpactInventory;

function change(label: string, value: string) {
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
}

function click(name: string) {
  fireEvent.click(screen.getByRole("button", { name }));
}

async function open(language: "en" | "vi" = "en") {
  window.localStorage.setItem(languageKey, language);
  render(<LanguageProvider><ForgeImpactPanel /></LanguageProvider>);
  await waitFor(() => expect(screen.getByRole("button", { name: impactStrings(language).refresh })).toBeEnabled());
}

async function compareEvaluations() {
  change("Baseline evaluation", baseEval.eval_id);
  change("Candidate evaluation", candidateEval.eval_id);
  click("Compare evaluations");
  await screen.findByRole("table", { name: "Paired pass/fail matrix" });
}

beforeEach(() => {
  const storage = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, value),
  });
  inventory = { artifacts: [base, adapter], eval_runs: [baseEval, candidateEval], comparisons: [stored] };
  invokeMock.mockReset();
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "impact_list_artifacts") return inventory;
    throw new Error(`Unexpected command ${command}`);
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("Forge Impact", () => {
  it("opens Impact after the existing [5] Rubrics tab and retains inputs on tab switches", async () => {
    render(<LanguageProvider><EvalLabPage ready /></LanguageProvider>);
    const tabs = screen.getAllByRole("tab");
    const rubrics = screen.getByRole("tab", { name: "[5] Rubrics" });
    const impact = screen.getByRole("tab", { name: "[6] Forge Impact" });
    expect(tabs[tabs.indexOf(rubrics) + 1]).toBe(impact);
    expect(invokeMock).not.toHaveBeenCalledWith("impact_list_artifacts", undefined);

    fireEvent.click(impact);
    const panel = screen.getByRole("region", { name: "[6] Forge Impact" });
    await waitFor(() => expect(within(panel).getByRole("button", { name: "Refresh Impact data" })).toBeEnabled());
    change("Candidate checkpoint", "/models/candidate");
    fireEvent.click(screen.getByRole("tab", { name: "[1] Adapters" }));
    expect(panel).not.toBeVisible();
    fireEvent.click(impact);
    expect(within(panel).getByLabelText("Candidate checkpoint")).toHaveValue("/models/candidate");
    expect(invokeMock.mock.calls.filter(([command]) => command === "impact_list_artifacts")).toHaveLength(1);
  });

  it("provides complete English and Vietnamese catalogs and uses Vietnamese labels in the panel", async () => {
    const en = impactStrings("en");
    const viCopy = impactStrings("vi");
    expect(Object.keys(en).sort()).toEqual(Object.keys(viCopy).sort());
    expect(Object.values(en).every((label) => label.trim().length > 0)).toBe(true);
    expect(Object.values(viCopy).every((label) => label.trim().length > 0)).toBe(true);
    expect(viCopy.NOT_COMPARABLE).toBe("KHÔNG THỂ SO SÁNH");
    await open("vi");
    expect(screen.getByRole("heading", { name: viCopy.importTitle })).toBeVisible();
    await waitFor(() => expect(screen.getByLabelText(viCopy.xrayTarget)).toBeVisible());
    expect(await screen.findByRole("button", { name: viCopy.exportReport })).toBeVisible();
  });

  it("opens the later steps after the first artifact arrives and allows manual toggles", async () => {
    const copy = impactStrings("en");
    inventory = { artifacts: [], eval_runs: [], comparisons: [] };
    await open();

    const summaries = [copy.xrayTitle, copy.regressionTitle, copy.sweepTitle, copy.reportTitle]
      .map((title, index) => screen.getByText(`${index + 2}. ${title}`, { selector: "summary" }));
    const steps = summaries.map((summary) => summary.closest("details")!);
    expect(screen.getByRole("heading", { name: copy.importTitle })).toBeVisible();
    expect(screen.getAllByText(copy.artifactPrerequisite)).toHaveLength(4);
    for (const step of steps) expect(step.open).toBe(false);

    fireEvent.click(summaries[0]);
    expect(steps[0].open).toBe(true);
    fireEvent.click(summaries[0]);
    expect(steps[0].open).toBe(false);

    inventory = { ...inventory, artifacts: [base] };
    click(copy.refresh);
    await waitFor(() => { for (const step of steps) expect(step.open).toBe(true); });
    expect(screen.queryByText(copy.artifactPrerequisite)).not.toBeInTheDocument();

    fireEvent.click(summaries[0]);
    expect(steps[0].open).toBe(false);
    click(copy.refresh);
    await waitFor(() => expect(screen.getByRole("button", { name: copy.refresh })).toBeEnabled());
    expect(steps[0].open).toBe(false);
    fireEvent.click(summaries[0]);
    expect(steps[0].open).toBe(true);
  });

  it("registers external artifacts and lists digest, base link, scale and status", async () => {
    inventory.artifacts = [base];
    invokeMock.mockResolvedValueOnce(inventory).mockResolvedValueOnce({ artifact: adapter });
    await open();
    expect(invokeMock).toHaveBeenCalledWith("impact_list_artifacts", undefined);

    change("Local artifact path", adapter.source_path);
    change("Artifact kind", adapter.artifact_kind);
    change("Model family", adapter.model_family);
    change("Trainer", adapter.trainer_source);
    change("Base artifact", base.artifact_id);
    fireEvent.click(screen.getByRole("checkbox", { name: "Require a pinned base revision" }));
    click("Import artifact");
    expect(invokeMock).toHaveBeenCalledWith("impact_import_artifact", {
      path: adapter.source_path, kind: "peft_lora_adapter", family: "vlm",
      trainer: "peft", baseId: "base-model", strictPin: true,
    });
    const table = screen.getByRole("table", { name: "Registered artifacts" });
    const row = await within(table).findByRole("row", { name: /candidate-lora/ });
    for (const value of ["candidate-sha256", "base-model", "0.75", "Active"]) {
      expect(within(row).getByText(value, { exact: value !== "0.75" })).toBeVisible();
    }
  });

  it("shows X-Ray deltas, adapter compatibility and both checkpoints' non-finite tensor counts", async () => {
    invokeMock.mockResolvedValueOnce(inventory)
      .mockResolvedValueOnce(diff)
      .mockResolvedValueOnce(inspect)
      .mockResolvedValueOnce({ ...inspect, source_digest: diff.candidate_digest, nan_tensor_count: 2, inf_tensor_count: 1 });
    await open();
    change("Baseline checkpoint (optional)", base.artifact_id);
    change("Candidate checkpoint", adapter.artifact_id);
    click("Run X-Ray");

    expect(invokeMock).toHaveBeenCalledWith("impact_xray", { target: adapter.artifact_id, baseline: base.artifact_id });
    const top = await screen.findByRole("table", { name: "Top changed tensors" });
    expect(within(top).getByRole("row", { name: "model.layers.0.weight 0.5 0.25 0.95" })).toBeVisible();
    expect(screen.getByText("Changed tensors").nextElementSibling).toHaveTextContent("8");
    expect(screen.getByText("Maximum relative delta").nextElementSibling).toHaveTextContent("0.5");
    expect(screen.getByText("Incompatible")).toBeVisible();
    expect(await screen.findByRole("alert")).toHaveTextContent("X-Ray found NaN or infinity");
    expect(within(screen.getByRole("table", { name: "Tensors" })).getByRole("row", { name: "Candidate 18 2 1" })).toBeVisible();
    expect(invokeMock).toHaveBeenCalledWith("impact_xray", { target: base.artifact_id });
    expect(invokeMock).toHaveBeenCalledWith("impact_xray", { target: adapter.artifact_id });
  });

  it("ingests a report and adds the evaluation to both selectors", async () => {
    const ingested = { ...candidateEval, eval_id: "new-eval", verification_tier: "REPORT_ONLY_UNVERIFIED" };
    invokeMock.mockResolvedValueOnce(inventory).mockResolvedValueOnce({ eval_run: ingested, sample_count: 24 });
    await open();
    change("Artifact ID", adapter.artifact_id);
    change("Evaluation report path", "/local/eval report.jsonl");
    change("Evaluation platform (optional)", "custom");
    change("Evaluation split", "held_out");
    change("Score metric (optional)", "accuracy");
    change("Pass threshold (optional)", "0.8");
    change("Training sample digests path (optional)", "/local/train.json");
    click("Ingest evaluation");

    expect(invokeMock).toHaveBeenCalledWith("impact_ingest_eval", {
      artifactId: adapter.artifact_id, reportPath: "/local/eval report.jsonl", platform: "custom",
      split: "held_out", metric: "accuracy", threshold: 0.8, trainDigests: "/local/train.json",
    });
    expect(await screen.findByText("Samples ingested (24)")).toBeVisible();
    for (const label of ["Baseline evaluation", "Candidate evaluation"]) {
      expect(within(screen.getByLabelText(label)).getByRole("option", { name: /new-eval/ })).toHaveValue("new-eval");
    }
  });

  it("compares evaluations and shows paired counts, McNemar and bootstrap intervals", async () => {
    invokeMock.mockResolvedValueOnce(inventory).mockResolvedValueOnce(comparison);
    await open();
    change("Release artifact (optional)", adapter.artifact_id);
    await compareEvaluations();

    expect(invokeMock).toHaveBeenCalledWith("impact_compare", {
      baselineEvalId: baseEval.eval_id, candidateEvalId: candidateEval.eval_id, releaseArtifactId: adapter.artifact_id,
    });
    const matrix = within(screen.getByRole("table", { name: "Paired pass/fail matrix" }));
    expect(matrix.getByRole("cell", { name: "Pass → Pass 11" })).toHaveTextContent("11");
    expect(matrix.getByRole("cell", { name: "Fail → Pass 4" })).toHaveTextContent("4");
    expect(matrix.getByRole("cell", { name: "Pass → Fail 3" })).toHaveTextContent("3");
    expect(matrix.getByRole("cell", { name: "Fail → Fail 2" })).toHaveTextContent("2");
    expect(screen.getByText("McNemar exact p-value").nextElementSibling).toHaveTextContent("1");
    expect(screen.getByText("Paired Bootstrap 95% CI (pass-rate change)").nextElementSibling).toHaveTextContent("[-10%, 20%]");
    expect(screen.getByText("Paired Bootstrap 95% CI (score change)").nextElementSibling).toHaveTextContent("[-0.1, 0.2]");
    expect(screen.getByText("COMPARABLE")).toBeVisible();
  });

  it.each(["STALE", "NOT_COMPARABLE", "INCONCLUSIVE", "CONTAMINATION_UNKNOWN"] as const)(
    "shows the fail-closed %s status and its reason",
    async (status) => {
      invokeMock.mockResolvedValueOnce(inventory).mockResolvedValueOnce({ ...comparison, status, status_reasons: ["Backend reason"] });
      await open();
      await compareEvaluations();
      expect(screen.getByText(status)).toBeVisible();
      expect(screen.getByText("Backend reason")).toBeVisible();
      expect(screen.queryByText("COMPARABLE")).not.toBeInTheDocument();
      expect(screen.queryByText("PASS")).not.toBeInTheDocument();
    },
  );

  it.each([["PASS", 0, true], ["FAIL", 1, false], ["INCONCLUSIVE", 2, false]] as const)(
    "renders the %s CI verdict and release verification",
    async (verdict, exitCode, verified) => {
      const gate: ImpactGateResult = {
        schema: "dataforge.impact.gate.v1", comparison_id: stored.comparison_id,
        verdict, exit_code: exitCode, reasons: verified ? [] : ["Release policy reason"],
        policy, release_artifact_verified: verified,
      };
      invokeMock.mockResolvedValueOnce(inventory).mockResolvedValueOnce(gate);
      await open();
      change("Saved comparison", stored.comparison_id);
      change("Release artifact (optional)", adapter.artifact_id);
      click("Run CI gate");

      expect(invokeMock).toHaveBeenCalledWith("impact_gate", { comparisonId: stored.comparison_id, releaseArtifactId: adapter.artifact_id });
      const banner = within(await screen.findByText(verdict, { selector: ".d5-badge" }).then((badge) => badge.parentElement!));
      expect(banner.getByText(verified ? "Release artifact verified" : "Release artifact unverified")).toBeVisible();
      if (!verified) expect(banner.getByText("Release policy reason")).toBeVisible();
    },
  );

  it("does not display a verdict for an exit-1 CLI JSON error", async () => {
    invokeMock.mockResolvedValueOnce(inventory).mockResolvedValueOnce({ ok: false, error: "Backend error", code: "DF701" });
    await open();
    change("Saved comparison", stored.comparison_id);
    click("Run CI gate");
    expect(await screen.findByRole("alert")).toHaveTextContent("The CLI did not return a valid CI gate verdict.");
    expect(screen.queryByText("FAIL")).not.toBeInTheDocument();
    expect(screen.queryByText("PASS")).not.toBeInTheDocument();
  });

  it("runs a disabled LoRA sweep and refreshes stale comparisons", async () => {
    const result: ImpactSweepResult = {
      artifact: { ...adapter, adapter_enabled: false, lora_scale: 1 },
      sweep: {
        schema: "dataforge.impact.lora_sweep.v1", sweep_id: "sweep-1", artifact_id: adapter.artifact_id,
        enabled: false, created_at: createdAt, points: [
          { scale: 0, effective_scale: 0, result: null },
          { scale: 0.5, effective_scale: 0, result: null },
          { scale: 1, effective_scale: 0, result: null },
        ],
      },
    };
    invokeMock.mockResolvedValueOnce(inventory).mockResolvedValueOnce(result).mockResolvedValueOnce({
      ...inventory, artifacts: [base, result.artifact], eval_runs: [baseEval, { ...candidateEval, stale: true }],
    });
    await open();
    change("Saved comparison", stored.comparison_id);
    change("LoRA adapter", adapter.artifact_id);
    change("LoRA scales (comma-separated)", "0, 0.5, 1");
    fireEvent.click(screen.getByRole("checkbox", { name: "Enable LoRA adapter" }));
    click("Run LoRA sweep");

    expect(invokeMock).toHaveBeenCalledWith("impact_lora_sweep", { artifactId: adapter.artifact_id, scales: "0,0.5,1", disabled: true });
    const table = await screen.findByRole("table", { name: "Sweep points" });
    expect(within(table).getByRole("row", { name: "0.5 0" })).toBeVisible();
    expect(screen.getByText(/Changing LoRA scale or enablement marks previous evaluations STALE/)).toBeVisible();
    expect(screen.getByText("STALE")).toBeVisible();
    expect(screen.getByText("Has stale evaluations")).toBeVisible();
    await waitFor(() => expect(screen.getByRole("button", { name: "Run LoRA sweep" })).toBeEnabled());
  });

  it("rejects invalid sweep scales before invoking the CLI", async () => {
    await open();
    change("LoRA adapter", adapter.artifact_id);
    change("LoRA scales (comma-separated)", "0,,1");
    click("Run LoRA sweep");
    expect(await screen.findByRole("alert")).toHaveTextContent("Enter 1–32 finite, non-negative scales");
    expect(invokeMock.mock.calls.some(([command]) => command === "impact_lora_sweep")).toBe(false);
  });

  it("exports an offline report and displays the actual JSON and HTML paths", async () => {
    invokeMock.mockResolvedValueOnce(inventory).mockResolvedValueOnce({
      schema: "dataforge.impact.report.v1", json_path: "/local/reports/release.json", html_path: "/local/reports/release.html",
      report: { comparison_id: stored.comparison_id },
    });
    await open();
    change("Saved comparison", stored.comparison_id);
    change("Release artifact (optional)", adapter.artifact_id);
    change("Output directory (optional)", "/local/reports");
    change("Report filename stem (optional)", "release");
    click("Export JSON and HTML");

    expect(invokeMock).toHaveBeenCalledWith("impact_export_report", {
      comparisonId: stored.comparison_id, releaseArtifactId: adapter.artifact_id, outputDir: "/local/reports", stem: "release",
    });
    expect(await screen.findByText("/local/reports/release.html")).toBeVisible();
    expect(screen.getByText("/local/reports/release.json")).toBeVisible();
  });
});
