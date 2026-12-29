import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ProTrainingConfig } from "./desktopIpc";
import {
  AUTOFORGE_PRO_PARAM_KEYS,
  AUTOFORGE_STAGES,
  AutoForgeWizard,
  deriveAutoForgeStopReason,
  type AutoForgeWizardProps,
} from "./studio/AutoForgeWizard";
import { getAutoForgeCopy } from "./studio/autoForgeCopy";

function renderWizard(overrides: Partial<AutoForgeWizardProps> = {}) {
  const onChangeProParam = overrides.onChangeProParam ?? vi.fn();
  const props: AutoForgeWizardProps = {
    language: "en",
    projectId: "proj-1",
    projectName: "Demo Project",
    datasetLabel: "Demo DS (4)",
    trainingDataReady: true,
    baseModel: "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
    objective: "sft",
    executionMode: "local",
    gpuPowerOn: true,
    proOverrides: {},
    onChangeProParam,
    ...overrides,
  };
  return { ...render(<AutoForgeWizard {...props} />), onChangeProParam };
}

describe("DF-115 AutoForge One-Click Wizard", () => {
  afterEach(() => {
    window.location.hash = "";
    cleanup();
  });

  it("renders the 6-stage pipeline without gated_swap and exposes all 18 ProTrainingConfig params", () => {
    expect(AUTOFORGE_STAGES).toEqual([
      "dataset_audit",
      "hardware_preflight",
      "gpu_release",
      "train",
      "export_gguf",
      "forge_impact_eval",
    ]);
    expect(AUTOFORGE_STAGES).toHaveLength(6);
    expect(AUTOFORGE_STAGES).not.toContain("gated_swap");
    expect(AUTOFORGE_PRO_PARAM_KEYS).toHaveLength(18);
    expect(new Set(AUTOFORGE_PRO_PARAM_KEYS).size).toBe(18);
    expect(AUTOFORGE_PRO_PARAM_KEYS).toEqual(
      expect.arrayContaining([
        "lora_alpha",
        "lora_dropout",
        "target_modules",
        "gradient_accumulation_steps",
        "lr_scheduler_type",
        "warmup_ratio",
        "weight_decay",
        "max_grad_norm",
        "seed",
        "optim",
        "quantization_mode",
        "gradient_checkpointing",
        "neftune_noise_alpha",
        "packing",
        "eval_split_ratio",
        "eval_steps",
        "early_stopping_patience",
        "load_best_model_at_end",
      ]),
    );
  });

  it("defaults to Simple Mode with all 18 Pro parameters collapsed behind Advanced toggle", () => {
    renderWizard();
    const toggle = screen.getByTestId("autoforge-advanced-toggle");
    const panel = screen.getByTestId("autoforge-advanced-panel");

    expect(toggle).toHaveTextContent("Advanced Settings (18)");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(panel).toHaveAttribute("hidden");
    expect(screen.queryByLabelText("Quantization mode")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Run Auto Fine-Tune" })).toBeEnabled();

    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(panel).not.toHaveAttribute("hidden");

    const enCopy = getAutoForgeCopy("en");
    for (const key of AUTOFORGE_PRO_PARAM_KEYS) {
      expect(within(panel).getByLabelText(enCopy.proParams[key])).toBeInTheDocument();
    }
  });

  it("updates Pro overrides via the expanded drawer and supports reset", () => {
    function Harness() {
      const [overrides, setOverrides] = useState<ProTrainingConfig>({});
      return (
        <AutoForgeWizard
          language="en"
          projectId="proj-1"
          trainingDataReady={true}
          baseModel="Qwen/Qwen2.5-3B-Instruct"
          objective="sft"
          executionMode="local"
          gpuPowerOn={true}
          proOverrides={overrides}
          onChangeProParam={(key, value) =>
            setOverrides((prev) => {
              const next = { ...prev };
              if (value === undefined) delete next[key];
              else next[key] = value;
              return next;
            })
          }
          onResetProOverrides={() => setOverrides({})}
        />
      );
    }

    render(<Harness />);
    fireEvent.click(screen.getByTestId("autoforge-advanced-toggle"));
    const panel = screen.getByTestId("autoforge-advanced-panel");

    fireEvent.change(within(panel).getByLabelText("LoRA alpha"), { target: { value: "32" } });
    fireEvent.change(within(panel).getByLabelText("Quantization mode"), { target: { value: "4bit" } });
    fireEvent.change(within(panel).getByLabelText("Sequence packing"), { target: { value: "true" } });
    expect(screen.getByText("3 override(s) active")).toBeInTheDocument();

    fireEvent.click(within(panel).getByRole("button", { name: "Reset Pro overrides" }));
    expect(screen.queryByText("3 override(s) active")).not.toBeInTheDocument();
    expect(within(panel).getByLabelText("LoRA alpha")).toHaveValue(null);
  });

  it("fails closed with clear stop reason banner and never fakes pass on preflight failure", () => {
    expect(
      deriveAutoForgeStopReason({
        projectId: null,
        trainingDataReady: true,
        baseModel: "m",
        gpuPowerOn: true,
      }),
    ).toBe("missing_project_selection");

    expect(
      deriveAutoForgeStopReason({
        projectId: "p1",
        trainingDataReady: true,
        baseModel: "m",
        gpuPowerOn: true,
        vramEstimate: {
          status: "exceeds",
          min_gb: 28,
          max_gb: 32,
          available_vram_gb: 16,
          known_model_params_b: 7,
          warnings: [],
          assumptions: [],
        },
      }),
    ).toBe("vram_exceeds_budget");

    const onRun = vi.fn();
    renderWizard({
      projectId: null,
      onRunAutoForge: onRun,
    });

    expect(screen.getByRole("button", { name: "Run Auto Fine-Tune" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Preview Dry-Run Plan" }));

    const banner = screen.getByTestId("autoforge-stop-banner");
    expect(banner).toHaveTextContent("missing_project_selection");
    expect(banner).toHaveTextContent("No active project is selected");
    expect(document.querySelector('[data-stage="dataset_audit"]')).toHaveAttribute("data-status", "blocked");
    expect(document.querySelector('[data-stage="forge_impact_eval"]')).toHaveAttribute("data-status", "unverified");
    expect(document.querySelector('[data-stage="gated_swap"]')).toBeNull();
    expect(onRun).not.toHaveBeenCalled();
  });

  it("renders explicit stopReason banner even before preview click", () => {
    renderWizard({
      stopReason: "gpu_release_failed",
      stageStates: {
        dataset_audit: { status: "passed" },
        hardware_preflight: { status: "passed" },
        gpu_release: { status: "failed", reason: "gpu_release_failed" },
      },
    });
    expect(screen.getByTestId("autoforge-stop-banner")).toHaveTextContent("gpu_release_failed");
    expect(document.querySelector('[data-stage="gpu_release"]')).toHaveAttribute("data-status", "failed");
    expect(document.querySelector('[data-stage="train"]')).toHaveAttribute("data-status", "pending");
  });

  it("shows Forge Impact handoff and omits model swap / rollback controls from the AutoForge pipeline", () => {
    const onOpenForgeImpact = vi.fn();

    renderWizard({
      impactState: {
        status: "PASS",
        evidenceVerified: true,
        candidateSha256: "a".repeat(64),
        activeSha256: "b".repeat(64),
      },
      onOpenForgeImpact,
    });

    expect(screen.getByTestId("autoforge-impact-verdict")).toHaveTextContent("PASS");
    expect(screen.getByText("Evidence verified")).toBeInTheDocument();
    expect(screen.getByText("aaaaaaaaaaaa…")).toBeInTheDocument();
    expect(screen.getByText("bbbbbbbbbbbb…")).toBeInTheDocument();
    expect(screen.queryByTestId("autoforge-switch-alias-btn")).toBeNull();
    expect(screen.queryByTestId("autoforge-rollback-btn")).toBeNull();
    expect(document.querySelector('[data-stage="gated_swap"]')).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Open Forge Impact" }));
    expect(onOpenForgeImpact).toHaveBeenCalledTimes(1);
  });

  it("renders complete Vietnamese copy without 'bí danh', hardcoded English labels, or faint unverified contrast", () => {
    renderWizard({
      language: "vi",
      vramEstimate: {
        status: "fits",
        min_gb: 6,
        max_gb: 8,
        available_vram_gb: 16,
        known_model_params_b: 3,
        warnings: [],
        assumptions: [],
      },
    });
    expect(screen.getByText("AutoForge Tinh Chỉnh Một Chạm")).toBeInTheDocument();
    expect(screen.getByText("Kiểm định Forge Impact")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Chạy tự động tinh chỉnh" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Xem trước kế hoạch" })).toBeInTheDocument();
    expect(screen.getByTestId("autoforge-advanced-toggle")).toHaveTextContent("Cấu hình nâng cao (18)");
    expect(screen.getByRole("button", { name: "Mở Forge Impact" })).toBeInTheDocument();
    expect(screen.queryByTestId("autoforge-switch-alias-btn")).toBeNull();
    expect(screen.queryByTestId("autoforge-rollback-btn")).toBeNull();
    expect(screen.queryByText(/bí danh/i)).not.toBeInTheDocument();
    expect(screen.getByText("6–8 GiB (Đủ bộ nhớ)")).toBeInTheDocument();
    expect(screen.queryByText(/\(fits\)/i)).not.toBeInTheDocument();
    const hardwareStage = document.querySelector('[data-stage="hardware_preflight"]') as HTMLElement;
    const hardwareBadge = within(hardwareStage).getByText("Chờ");
    expect(hardwareBadge).toHaveStyle({ flexShrink: "0", whiteSpace: "nowrap" });
    const exportStage = document.querySelector('[data-stage="export_gguf"]') as HTMLElement;
    const unverifiedBadge = within(exportStage).getByText("Chưa xác minh");
    expect(unverifiedBadge.getAttribute("style")).toContain("--warning-strong");
  });

  it("uses wrapping overflow-safe styles for narrow desktop viewports", () => {
    renderWizard();
    const wizard = screen.getByTestId("autoforge-wizard");
    expect(wizard).toHaveStyle({ boxSizing: "border-box", maxWidth: "100%" });
    expect(wizard).toHaveStyle({ overflowWrap: "anywhere" });
  });
});
