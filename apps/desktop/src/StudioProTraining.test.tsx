import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ModelStudioPage } from "./StudioPages";
import { desktopIpc, type ProTrainingConfig, type StudioExecutionMode, type TrainingPresetImportResult, type VramEstimateResult } from "./desktopIpc";
import { LanguageProvider } from "./i18n";
import { clearStudioDrafts } from "./studioDrafts";
import { resetWorkbenchBus } from "./workbenchBus";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

const button = (name: string) => screen.getByRole("button", { name });
const edit = (name: string, value: string) => fireEvent.change(screen.getByLabelText(name, { exact: false }), { target: { value } });
const estimatorContextLabel = "Estimator context length (tokens, VRAM estimate only)";

function mockStudio(mode: StudioExecutionMode = "notebook_fallback") {
  invokeMock.mockImplementation(async (command: string) => {
    switch (command) {
      case "studio_overview":
        return {
          base_models: [], vectors: [], runs: [],
          counts: { datasets: 1, pairs: 0, vectors: 0, runs: 0 },
          colab: { connected: false, execution_mode: mode, default_spec: "gpu_t4", scopes: [] },
          datasets: [{ manifestArtifactId: "manifest-1", displayName: "Demo text", counts: { accepted: 4 } }],
        };
      case "studio_pairs_list": return { pairs: [], traits: [], total: 0 };
      case "studio_colab_specs": return { specs: [] };
      case "studio_runs_list": return { runs: [] };
      case "studio_finetune_launch": return { run: { run_id: "ft-text", status: "queued" } };
      case "studio_whisper_finetune_launch": return { run: { run_id: "ft-audio", status: "queued" } };
      case "studio_notebook_export":
        return { notebook_json: "{}", filename: "train.ipynb", relative_path: "studio/notebooks/train.ipynb" };
      default: return {};
    }
  });
}

function selectBaseModel() {
  fireEvent.change(screen.getByRole("combobox", { name: "Open-weight base model" }), { target: { value: "__custom__" } });
  fireEvent.change(screen.getByRole("textbox", { name: "Open-weight base model" }), { target: { value: "Qwen/Qwen2.5-3B-Instruct" } });
}

async function renderStudio() {
  const view = render(<LanguageProvider><ModelStudioPage ready vramSession={{ id: "fixture", objective: true }} /></LanguageProvider>);
  await screen.findByRole("option", { name: "Demo text (4)" });
  selectBaseModel();
  return view;
}

beforeEach(() => {
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
  const storage = new Map<string, string>();
  Object.defineProperty(window, "localStorage", {
    configurable: true,
    value: {
      getItem: (key: string) => storage.get(key) ?? null,
      setItem: (key: string, value: string) => storage.set(key, String(value)),
      removeItem: (key: string) => storage.delete(key),
    },
  });
  clearStudioDrafts();
  resetWorkbenchBus();
  window.sessionStorage.clear();
  window.location.hash = "#/studio";
  invokeMock.mockReset();
  mockStudio();
});

afterEach(() => {
  cleanup();
  resetWorkbenchBus();
});

describe("Studio Pro Training", () => {
  it("keeps Basic as the default and omits Pro config on a legacy launch", async () => {
    await renderStudio();
    expect(screen.getByRole("group", { name: "Basic" })).toBeVisible();
    expect(button("Advanced (Pro)")).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByLabelText("Quantization mode")).not.toBeInTheDocument();
    expect(invokeMock.mock.calls.some(([command]) => command === "studio_estimate_vram")).toBe(false);

    edit("Verified dataset", "manifest-1");
    fireEvent.click(button("Launch Unsloth Fine-Tune"));
    await screen.findByText(/Studio run prepared: ft-text/);
    const launch = invokeMock.mock.calls.find(([command]) => command === "studio_finetune_launch");
    expect(launch?.[1]).toMatchObject({ epochs: "1", manifestArtifactId: "manifest-1" });
    expect(launch?.[1]).not.toHaveProperty("proConfig");
  });

  it("forwards only explicitly configured overrides on launch and notebook export", async () => {
    await renderStudio();
    edit("Verified dataset", "manifest-1");
    fireEvent.click(button("Advanced (Pro)"));
    expect(button("Advanced (Pro)")).toHaveAttribute("aria-expanded", "true");
    edit("Learning rate scheduler", "cosine");
    edit("Quantization mode", "4bit");
    edit("Gradient accumulation steps", "8");
    edit("Target modules", "q_proj, v_proj");
    edit("Sequence packing", "false");
    const estimator = screen.getByRole("group", { name: "VRAM Preflight Estimator" });
    expect(within(estimator).getByLabelText(estimatorContextLabel)).toBeVisible();
    expect(screen.queryByLabelText("Precision")).not.toBeInTheDocument();
    edit(estimatorContextLabel, "1024");
    const proConfig: ProTrainingConfig = {
      lr_scheduler_type: "cosine", quantization_mode: "4bit",
      gradient_accumulation_steps: 8, target_modules: ["q_proj", "v_proj"], packing: false,
    };

    fireEvent.click(button("Launch Unsloth Fine-Tune"));
    await waitFor(() => expect(button("Export .ipynb")).toBeEnabled());
    fireEvent.click(button("Export .ipynb"));
    await screen.findByText("Exported Colab notebook to studio/notebooks/train.ipynb");
    for (const command of ["studio_finetune_launch", "studio_notebook_export"]) {
      const payload = invokeMock.mock.calls.find(([call]) => call === command)?.[1];
      expect(payload?.proConfig).toEqual(proConfig);
      expect(payload).not.toHaveProperty("maxSeqLength");
      expect(payload).not.toHaveProperty("max_seq_length");
    }
  });

  it("passes omitted defaults and object presets through the Desktop IPC client", async () => {
    await desktopIpc.studioEstimateVram({ baseModel: "model" });
    await desktopIpc.studioExportTrainingPreset({});
    const presetJson = { schema_version: "dataforge.training_preset.v1", pro_config: {} };
    await desktopIpc.studioImportTrainingPreset({ presetJson });

    expect(invokeMock).toHaveBeenCalledWith("studio_estimate_vram", { baseModel: "model" });
    expect(invokeMock).toHaveBeenCalledWith("studio_export_training_preset", {});
    expect(invokeMock).toHaveBeenCalledWith("studio_import_training_preset", { presetJson });
  });

  it.each([
    ["fits", "Fits", "8"], ["tight", "Tight", "4"], ["exceeds", "Exceeds", "2"], ["unknown", "Unknown", ""],
  ] as const)("renders the %s VRAM status and memory range", async (status, label, available) => {
    const estimate: VramEstimateResult = {
      status, min_gb: 3.25, max_gb: 5.5, known_model_params_b: 0.6,
      available_vram_gb: available ? Number(available) : null, warnings: [], assumptions: [],
    };
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((command, args) => command === "studio_estimate_vram" ? estimate : fallback(command, args));
    await renderStudio();
    fireEvent.click(button("Advanced (Pro)"));
    edit("Quantization mode", "4bit");
    edit("Gradient checkpointing", "standard");
    edit(estimatorContextLabel, "2048");
    edit("Available VRAM (GiB, optional)", available);
    fireEvent.click(button("Estimate VRAM"));
    expect(await screen.findByText(`VRAM: ${label} · 3.25–5.5 GiB`)).toBeVisible();
    expect(invokeMock).toHaveBeenCalledWith("studio_estimate_vram", expect.objectContaining({
      targetFamily: "text_causal", loraR: 16, maxSeqLength: 2048,
      ...(available ? { availableVramGb: Number(available) } : {}),
      proConfig: { quantization_mode: "4bit", gradient_checkpointing: "standard" },
    }));
    expect(invokeMock.mock.calls.some(([command]) => command === "studio_local_probe")).toBe(false);
  });

  it("refreshes each effective objective and ignores stale estimates without an SFT fallback", async () => {
    const estimate: VramEstimateResult = {
      status: "fits", min_gb: 6.99, max_gb: 15.22, known_model_params_b: 7,
      available_vram_gb: 16, warnings: [], assumptions: [],
    };
    let resolveLate!: (value: VramEstimateResult) => void;
    const late = new Promise<VramEstimateResult>((resolve) => { resolveLate = resolve; });
    const calculate = vi.fn()
      .mockResolvedValueOnce(estimate)
      .mockResolvedValueOnce({ ...estimate, status: "tight", min_gb: 9.78, max_gb: 23.72 })
      .mockResolvedValueOnce({ ...estimate, status: "tight", min_gb: 8.3, max_gb: 21.67 })
      .mockReturnValueOnce(late)
      .mockRejectedValueOnce({ code: "DF618" })
      .mockResolvedValueOnce(estimate);
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((command, args) => command === "studio_estimate_vram" ? calculate(args) : fallback(command, args));
    await renderStudio();
    fireEvent.click(button("Advanced (Pro)"));
    expect(calculate).not.toHaveBeenCalled();
    fireEvent.click(button("Estimate VRAM"));
    expect(await screen.findByText("VRAM: Fits · 6.99–15.22 GiB")).toBeVisible();

    edit("Training objective", "dpo");
    expect(screen.queryByText(/6.99–15.22 GiB/)).not.toBeInTheDocument();
    expect(await screen.findByText("VRAM: Tight · 9.78–23.72 GiB")).toBeVisible();
    edit("Training objective", "orpo");
    expect(await screen.findByText("VRAM: Tight · 8.3–21.67 GiB")).toBeVisible();

    edit("Training objective", "sft");
    edit("Training objective", "dpo");
    await waitFor(() => expect(button("Estimate VRAM")).toBeEnabled());
    expect(screen.getByText("VRAM: Unknown")).toBeVisible();
    expect(screen.queryByText(/GiB$/)).not.toBeInTheDocument();
    edit("Training objective", "sft");
    expect(await screen.findByText("VRAM: Fits · 6.99–15.22 GiB")).toBeVisible();
    await act(async () => { resolveLate({ ...estimate, min_gb: 1 }); await late; });
    expect(screen.getByText("VRAM: Fits · 6.99–15.22 GiB")).toBeVisible();
    expect(calculate.mock.calls.map(([args]) => args.objective))
      .toEqual(["sft", "dpo", "orpo", "sft", "dpo", "sft"]);
  });

  it.each(["dpo", "orpo"])("clears %s rather than estimating it on local MLX", async (objective) => {
    const fallback = invokeMock.getMockImplementation()!;
    const estimate = { status: "fits", min_gb: 1, max_gb: 2 };
    invokeMock.mockImplementation((command, args) => command === "studio_estimate_vram" ? estimate : fallback(command, args));
    await renderStudio();
    fireEvent.click(button("Advanced (Pro)"));
    edit("Training objective", objective);
    expect(await screen.findByText("VRAM: Fits · 1–2 GiB")).toBeVisible();
    fireEvent.click(screen.getByRole("tab", { name: "Fine-Tune Local" }));
    fireEvent.click(button("Use Apple MLX"));
    expect(button("Estimate VRAM")).toBeDisabled();
    expect(screen.queryByText(/1–2 GiB/)).not.toBeInTheDocument();
    expect(screen.getByText("VRAM estimate unavailable for " + objective.toUpperCase() + ".")).toBeVisible();
    expect(invokeMock.mock.calls.filter(([m]) => m === "studio_estimate_vram")).toHaveLength(1);
  });

  it("requests only SFT after switching a preference session to Seq2Seq", async () => {
    await renderStudio();
    fireEvent.click(button("Advanced (Pro)"));
    edit("Training objective", "orpo");
    fireEvent.change(screen.getByRole("textbox", { name: "Open-weight base model" }), {
      target: { value: "facebook/nllb-200-distilled-600M" },
    });
    await waitFor(() => expect(button("Estimate VRAM")).toBeEnabled());
    expect(invokeMock.mock.calls.filter(([m]) => m === "studio_estimate_vram")
      .map(([, p]) => [p.targetFamily, p.objective])).toEqual([["text_causal", "orpo"], ["text_seq2seq", "sft"]]);
  });

  it("retains preference training but never estimates it through an older host", async () => {
    const legacy = { id: "legacy:1.0", objective: false };
    render(<LanguageProvider><ModelStudioPage ready vramSession={legacy} /></LanguageProvider>);
    selectBaseModel();
    await screen.findByRole("option", { name: "Demo text (4)" });
    fireEvent.click(button("Advanced (Pro)"));
    for (const objective of ["dpo", "orpo"]) {
      edit("Training objective", objective);
      expect(screen.getByRole("combobox", { name: "Training objective" })).toHaveValue(objective);
      expect(screen.getByText("VRAM estimate unavailable for " + objective.toUpperCase() + ".")).toBeVisible();
      expect(button("Estimate VRAM")).toBeDisabled();
      fireEvent.click(button("Estimate VRAM"));
    }
    expect(invokeMock.mock.calls.some(([method]) => method === "studio_estimate_vram")).toBe(false);
    edit("Preference data source", "dataset");
    edit("Verified dataset", "manifest-1");
    fireEvent.click(button("Launch Unsloth Fine-Tune"));
    await screen.findByText(/Studio run prepared: ft-text/);
    expect(invokeMock).toHaveBeenCalledWith("studio_finetune_launch", expect.objectContaining({
      trainingObjective: "orpo", preferenceSource: "dataset",
    }));
  });

  it("keeps VRAM unknown when an older backend rejects the estimator", async () => {
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command, args) => {
      if (command === "studio_estimate_vram") throw { code: "DF619" };
      return fallback(command, args);
    });
    await renderStudio();
    fireEvent.click(button("Advanced (Pro)"));
    fireEvent.click(button("Estimate VRAM"));
    await waitFor(() => expect(button("Estimate VRAM")).toBeEnabled());
    expect(screen.getByText("VRAM: Unknown")).toBeVisible();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("keeps imported v1 metadata and non-form settings through re-export within a workspace", async () => {
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command, args) => {
      if (command === "studio_export_training_preset") {
        const preset: TrainingPresetImportResult = {
          schema_version: "dataforge.training_preset.v1", name: args.name ?? "", notes: args.notes ?? "",
          target_family: args.targetFamily, pro_config: args.proConfig ?? {}, hyperparameters: args.hyperparameters,
        };
        return { preset, preset_json: JSON.stringify(preset) };
      }
      if (command === "studio_import_training_preset") {
        if (args.presetJson === "{}") throw { code: "DF618" };
        return JSON.parse(args.presetJson);
      }
      return fallback(command, args);
    });
    const { rerender } = await renderStudio();
    fireEvent.click(button("Advanced (Pro)"));
    edit("Epochs", "3");
    edit("Quantization mode", "8bit");
    edit(estimatorContextLabel, "2048");
    fireEvent.click(button("Export Preset JSON"));
    const textarea = await screen.findByRole("textbox", { name: "Training preset JSON" }) as HTMLTextAreaElement;
    const exportedPreset = JSON.parse(textarea.value);
    expect(HTMLAnchorElement.prototype.click).toHaveBeenCalledOnce();
    expect(exportedPreset).toMatchObject({
      pro_config: { quantization_mode: "8bit" },
      hyperparameters: { epochs: "3" },
    });
    expect(exportedPreset.hyperparameters).not.toHaveProperty("max_seq_length");

    edit("Epochs", "1");
    edit("Quantization mode", "");
    edit("Training preset JSON", "{}");
    fireEvent.click(button("Apply preset"));
    expect(await screen.findByRole("alert")).toHaveTextContent("DF618");
    expect(screen.getByLabelText("Epochs")).toHaveValue(1);

    const presetJson = JSON.stringify({
      ...exportedPreset, name: "Imported v1 preset", notes: "Keep these training notes.",
      hyperparameters: { ...exportedPreset.hyperparameters, batch_size: 8, max_seq_length: 4096 },
    });
    edit("Training preset JSON", presetJson);
    fireEvent.click(button("Apply preset"));
    await waitFor(() => expect(screen.getByLabelText("Epochs")).toHaveValue(3));
    expect(screen.getByLabelText("Quantization mode")).toHaveValue("8bit");
    expect(screen.getByLabelText(estimatorContextLabel)).toHaveValue(2048);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(invokeMock).toHaveBeenCalledWith("studio_import_training_preset", { presetJson });

    edit("Epochs", "4");
    fireEvent.click(button("Export Preset JSON"));
    const reExport = await screen.findByRole<HTMLTextAreaElement>("textbox", { name: "Training preset JSON" });
    expect(JSON.parse(reExport.value)).toMatchObject({
      name: "Imported v1 preset", notes: "Keep these training notes.",
      hyperparameters: { epochs: "4", batch_size: 8, max_seq_length: 4096 },
    });

    rerender(<LanguageProvider><ModelStudioPage ready workspace={{ workspaceId: "other", state: "valid" }} /></LanguageProvider>);
    await screen.findByRole("option", { name: "Demo text (4)" });
    fireEvent.click(button("Advanced (Pro)"));
    fireEvent.click(button("Export Preset JSON"));
    const freshExport = await screen.findByRole<HTMLTextAreaElement>("textbox", { name: "Training preset JSON" });
    const freshPreset = JSON.parse(freshExport.value);
    expect(freshPreset).toMatchObject({ name: "", notes: "" });
    expect(freshPreset.hyperparameters).not.toHaveProperty("batch_size");
    expect(freshPreset.hyperparameters).not.toHaveProperty("max_seq_length");
  });

  it("launches Whisper LoRA on a verified audio bundle via its dedicated RPC", async () => {
    await renderStudio();
    expect(screen.getByText("CUDA Preview")).toBeVisible();
    fireEvent.click(button("Speech recognition with Whisper and LoRA"));
    expect(button("Start Whisper LoRA training")).toBeDisabled();
    edit("Verified audio bundle ID", " audio-1 ");
    edit("Spoken language (optional)", "vi");
    edit("Whisper task", "translate");
    edit("Max clip duration (ms)", "15000");
    fireEvent.click(button("Start Whisper LoRA training"));

    await screen.findByText(/Studio run prepared: ft-audio/);
    expect(invokeMock).toHaveBeenCalledWith("studio_whisper_finetune_launch", {
      bundleId: "audio-1", baseModel: "openai/whisper-small", language: "vi", task: "translate",
      maxDurationMs: 15000, executionMode: "notebook_fallback", runtimeSpec: "gpu_t4",
    });
  });

  it("warns and blocks Whisper on local MLX", async () => {
    mockStudio("local_mlx");
    await renderStudio();
    fireEvent.click(button("Speech recognition with Whisper and LoRA"));
    edit("Verified audio bundle ID", "audio-1");
    expect(screen.getByRole("alert")).toHaveTextContent("Whisper LoRA requires CUDA");
    expect(button("Start Whisper LoRA training")).toBeDisabled();
    expect(invokeMock.mock.calls.some(([command]) => command === "studio_whisper_finetune_launch")).toBe(false);
  });
});
