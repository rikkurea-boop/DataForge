import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ReviewPage } from "./DatasetReviewPages";
import { buildGpuTargetOptions, defaultGpuTargetKey } from "./ColabLiveView";
import { EvalLabPage, ModelStudioPage } from "./StudioPages";
import { analyzeWeightRegions, buildBehaviorPresetScales } from "./WeightVectorInspector";
import { clearStudioDrafts, loadEvalDraft, loadStudioDraft } from "./studioDrafts";
import { notifyAgentPageSubscribers, resetWorkbenchBus } from "./workbenchBus";
import { LanguageProvider, useI18n } from "./i18n";

const { invokeMock, listenMock } = vi.hoisted(() => ({ invokeMock: vi.fn(), listenMock: vi.fn() }));
vi.mock("@tauri-apps/api/event", () => ({ listen: listenMock }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

describe("DataForge v2 Studio & Eval Lab pages", () => {
  beforeEach(() => {
    const store = new Map<string, string>();
    Object.defineProperty(window, "localStorage", {
      configurable: true,
      value: {
        getItem: (key: string) => store.get(key) ?? null,
        setItem: (key: string, value: string) => store.set(key, String(value)),
        removeItem: (key: string) => store.delete(key),
        clear: () => store.clear(),
        key: (index: number) => [...store.keys()][index] ?? null,
        get length() { return store.size; },
      },
    });
    clearStudioDrafts();
    resetWorkbenchBus();
    window.sessionStorage.clear();
    invokeMock.mockReset();
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["unsloth/Qwen2.5-3B-Instruct-bnb-4bit"],
          colab: {
            client_id: "",
            default_spec: "gpu_t4",
            execution_mode: "notebook_fallback",
            byo_account_only: true,
            keep_alive: false,
            connected: false,
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
            oauth_ready: false,
            specs_count: 5,
          },
          datasets: [{ manifestArtifactId: "manifest-1", displayName: "Demo DS", counts: { accepted: 4 } }],
          counts: { datasets: 1, pairs: 1, vectors: 1, runs: 0 },
          vectors: [
            {
              vector_id: "vec-1",
              trait: "concise_technical",
              base_model: "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
              target_layers: [18],
              layer_fraction: 0.6,
              pair_count: 1,
              vector_dim: 4,
              top_neurons: [{ neuron_index: 1, weight: 0.95, polarity: "positive" }],
              vector_path: "/tmp/vec.json",
              notebook_path: "/tmp/steer.ipynb",
              source: "notebook_fallback_pending_gpu",
              created_at: "2026-11-28T00:00:00Z",
            },
          ],
          runs: [],
        };
      }
      if (command === "studio_colab_specs") {
        return {
          specs: [{ spec_id: "gpu_t4", accelerator_type: "NVIDIA_TESLA_T4", vram_gb: 16 }],
          source: "cached_catalog",
        };
      }
      if (command === "studio_pairs_list") {
        return { pairs: [], traits: [], total: 0 };
      }
      if (command === "studio_eval_results_list") {
        return { results: [] };
      }
      if (command === "hf_downloads_list") {
        return { downloads: [], pulled_models: [], pulled_datasets: [] };
      }
      if (command === "list_local_models") {
        return {
          models: [
            {
              source: "workspace",
              name: "Qwen2.5-3B-Instruct",
              path: "/tmp/models/Qwen2.5-3B-Instruct",
              size_bytes: 6 * 1024 ** 3,
              format: ".safetensors",
              quantization: null,
              runnable_gguf: false,
            },
          ],
          truncated: false,
          registered_paths: [],
        };
      }
      if (command === "studio_steering_compare") {
        return {
          comparison: {
            vector_id: "vec-1",
            prompt: "Explain LoRA",
            alpha: 1.0,
            bake_mode: "none",
            base_output: "Base text",
            steered_output: "Steered text",
            finetuned_output: null,
            trait_score_base: 0.0,
            trait_score_steered: 1.0,
            trait_score_delta: 1.0,
            top_neurons: [{ neuron_index: 1, weight: 0.95, polarity: "positive" }],
            execution_mode: "notebook_fallback",
            mode: "dry_run_preview",
            notebook_path: "/tmp/compare.ipynb",
            script_path: "/tmp/compare.py",
          },
          run: { run_id: "cmp-1" },
          requires_oauth_for_live_api: false,
        };
      }
      return {};
    });
  });

  afterEach(() => {
    window.location.hash = "";
    cleanup();
  });

  it("returns from Model Hub to Fine-Tune with the resource strip hidden while Colab is disconnected", async () => {
    const { container } = render(
      <LanguageProvider>
        <ModelStudioPage ready={true} />
      </LanguageProvider>,
    );
    await screen.findByRole("option", { name: "Demo DS (4)" });
    const fineTune = screen.getByRole("tab", { name: "Fine-tuning" });
    expect(fineTune).toHaveAttribute("aria-selected", "true");
    expect(screen.queryByTestId("colab-resource-strip")).not.toBeInTheDocument();
    const studioStack = container.querySelector(".studio-stack");
    expect(studioStack).not.toHaveClass("is-model-hub");
    fireEvent.click(screen.getByRole("button", { name: "Search Hugging Face Hub" }));
    expect(screen.getByRole("tab", { name: "Model hub" })).toHaveAttribute("aria-selected", "true");
    expect(studioStack).toHaveClass("is-model-hub");
    expect(screen.queryByTestId("colab-resource-strip")).not.toBeInTheDocument();
    await screen.findByTestId("hf-hub-search-pull");
    const runtimeButton = screen.getByRole("button", { name: "COLAB" });
    expect(runtimeButton).toBeVisible();
    fireEvent.click(runtimeButton);
    expect(fineTune).toHaveAttribute("aria-selected", "true");
    expect(studioStack).not.toHaveClass("is-model-hub");
    expect(screen.queryByTestId("colab-resource-strip")).not.toBeInTheDocument();
    expect(screen.queryByTestId("colab-setup-surface")).not.toBeInTheDocument();
    expect(screen.getByText("Not configured")).toBeVisible();
    fireEvent.click(screen.getByTestId("cloud-provider-colab"));
    expect(screen.getByTestId("colab-setup-surface")).toBeVisible();
    expect(screen.getByRole("button", { name: "Launch Unsloth Fine-Tune" })).toBeInTheDocument();
  });

  it("syncs the three Fine-Tune compute tabs and Execution mode and opens runtime settings inline", async () => {
    render(<LanguageProvider><ModelStudioPage ready /></LanguageProvider>);
    await screen.findByRole("option", { name: "Demo DS (4)" });

    const tabs = within(screen.getByRole("tablist", { name: "Compute runtime target" }));
    expect(tabs.getAllByRole("tab")).toHaveLength(3);
    const colab = tabs.getByRole("tab", { name: "Cloud GPU" });
    const ssh = tabs.getByRole("tab", { name: "SSH GPU" });
    const local = tabs.getByRole("tab", { name: "Fine-Tune Local" });
    const mode = screen.getByRole("combobox", { name: "Execution mode" });
    expect(colab).toHaveAttribute("aria-selected", "true");
    expect(mode).toHaveValue("notebook_fallback");
    expect(screen.queryByTestId("colab-connect-btn")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("cloud-provider-colab"));
    expect(screen.getByTestId("colab-connect-btn")).toBeVisible();

    fireEvent.click(ssh);
    expect(ssh).toHaveAttribute("aria-selected", "true");
    expect(mode).toHaveValue("ssh_remote");
    fireEvent.click(screen.getByRole("button", { name: "Configure SSH GPU" }));
    expect(screen.getByTestId("ssh-remote-panel")).toBeVisible();

    fireEvent.click(local);
    expect(local).toHaveAttribute("aria-selected", "true");
    expect(mode).toHaveValue("local");
    expect(screen.queryByTestId("ssh-remote-panel")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Use Apple MLX" }));
    fireEvent.click(local);
    expect(mode).toHaveValue("local_mlx");
    fireEvent.change(mode, { target: { value: "colab_api" } });
    expect(colab).toHaveAttribute("aria-selected", "true");
    fireEvent.keyDown(colab, { key: "ArrowLeft" });
    expect(ssh).toHaveFocus();
    expect(ssh).toHaveAttribute("aria-selected", "true");
    expect(mode).toHaveValue("ssh_remote");
    fireEvent.click(colab);
    expect(mode).toHaveValue("notebook_fallback");

    fireEvent.change(mode, { target: { value: "local" } });
    expect(screen.getByRole("tab", { name: "Fine-Tune Local" })).toHaveAttribute("aria-selected", "true");
  });

  it("toggles the Pro drawer from the Advanced controls row", async () => {
    const { container } = render(<LanguageProvider><ModelStudioPage ready /></LanguageProvider>);
    await screen.findByRole("option", { name: "Demo DS (4)" });
    const toggle = screen.getByRole("button", { name: "Advanced (Pro)" });
    expect(toggle.closest(".ft-pro-row")).toBeVisible();
    expect(toggle).toHaveClass("ft-pro-toggle-btn");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(container.querySelector(".ft-pro-drawer")).not.toBeInTheDocument();

    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(toggle).toHaveClass("is-open");
    expect(container.querySelector(".ft-pro-drawer")).toContainElement(screen.getByLabelText("Quantization mode"));
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(container.querySelector(".ft-pro-drawer")).not.toBeInTheDocument();
  });

  it("migrates the retired Impact tab without losing other Eval drafts", () => {
    window.sessionStorage.setItem("dataforge.desktop.evalDraft.v1:__default__", JSON.stringify({
      activeCell: "impact", collapsedCells: ["impact", "steering"], prompt: "Keep this",
    }));
    expect(loadEvalDraft("__default__")).toEqual({
      activeCell: "adapters", collapsedCells: ["steering"], prompt: "Keep this",
    });
  });

  it.each([ModelStudioPage, EvalLabPage])("refreshes the full overview on native run events and cleans up in %s", async Page => {
    vi.stubGlobal("__TAURI_INTERNALS__", {});
    const dispose = vi.fn();
    listenMock.mockReset().mockResolvedValue(dispose);
    try {
      const view = render(<Page ready />);
      await waitFor(() => expect(listenMock).toHaveBeenCalledWith("dataforge:studio-runs-changed", expect.any(Function)));
      const refresh = listenMock.mock.calls.find(([name]) => name === "dataforge:studio-runs-changed")![1];
      invokeMock.mockClear();
      await act(async () => { refresh(); });
      expect(invokeMock.mock.calls.some(([name]) => name === "studio_overview")).toBe(true);
      view.unmount();
      expect(dispose).toHaveBeenCalledOnce();
      invokeMock.mockClear();
      refresh();
      fireEvent.focus(window);
      expect(invokeMock).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("syncs CLI settings on focus without overwriting unrelated local edits", async () => {
    const original = invokeMock.getMockImplementation()!;
    const overview = await original("studio_overview");
    let colab = overview.colab;
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_local_probe") return { accelerator: "cpu", tier_recommendations: [] };
      return command === "studio_overview" ? { ...overview, colab } : original(command);
    });
    render(<ModelStudioPage ready />);
    await screen.findByRole("option", { name: "Demo DS (4)" });
    colab = { ...colab, execution_mode: "local", local_python: "/cli/python", local_device: "cpu" };
    fireEvent.focus(window);
    fireEvent.click(await screen.findByRole("button", { name: "Probe Local Hardware" }));
    const python = await screen.findByLabelText("Local Python executable (optional)");
    expect(python).toHaveValue("/cli/python");
    fireEvent.change(python, { target: { value: "/draft/python" } });
    colab = { ...colab, local_device: "mps" };
    fireEvent.focus(window);
    await waitFor(() => expect(screen.getByLabelText("Local accelerator")).toHaveValue("mps"));
    expect(python).toHaveValue("/draft/python");

    colab = { ...colab, execution_mode: "colab_api", active_runtime: { active: true, spec_id: "gpu_t4" } };
    fireEvent.focus(window);
    await waitFor(() => expect(loadStudioDraft("__default__")).toMatchObject({
      gpuPowerOn: true, preferredGpuTarget: "colab:gpu_t4",
    }));
    colab = { ...colab, active_runtime: undefined };
    fireEvent.focus(window);
    await waitFor(() => expect(loadStudioDraft("__default__")).toMatchObject({
      gpuPowerOn: false, preferredGpuTarget: "",
    }));
  });

  it("polls Eval after focus reveals a running job and stops after the adapter arrives", async () => {
    const original = invokeMock.getMockImplementation()!;
    const overview = await original("studio_overview");
    const run = { run_id: "cli-training", kind: "finetune", base_model: "demo", artifacts: {}, status: "running_training" };
    let calls = 0;
    invokeMock.mockImplementation(async (command: string) => {
      if (command !== "studio_overview") return original(command);
      if (++calls === 1) return overview;
      return { ...overview, runs: [calls === 2 ? run : {
        ...run, status: "completed", artifacts: { adapter_zip_path: "/cli/adapter.zip" },
      }] };
    });
    vi.useFakeTimers();
    try {
      render(<EvalLabPage ready />);
      await act(async () => {});
      await act(async () => { fireEvent.focus(window); });
      expect(calls).toBe(2);
      await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
      expect(screen.getByText("/cli/adapter.zip")).toBeVisible();
      await act(async () => { await vi.advanceTimersByTimeAsync(10000); });
      expect(calls).toBe(3);
    } finally {
      vi.useRealTimers();
    }
  });

  it("opens the Rubrics tab and preserves rules and samples when switching tabs", async () => {
    render(<LanguageProvider><EvalLabPage ready /></LanguageProvider>);

    expect(screen.getByRole("tab", { name: "Evaluate adapter" })).toHaveAttribute("aria-selected", "true");
    expect(invokeMock).not.toHaveBeenCalledWith("studio_eval_results_list", { limit: 20 });
    const rubrics = screen.getByRole("tab", { name: "Score with a rubric" });
    fireEvent.click(rubrics);
    const cell = screen.getByRole("region", { name: "Score with a rubric" });
    expect(await within(cell).findByRole("heading", { name: "Rubric & Adapter Eval" })).toBeVisible();
    expect(screen.getByText("No Studio runs are available.")).toBeVisible();
    expect(await screen.findByText("No saved evaluations.")).toBeVisible();
    const sampleEditor = screen.getByLabelText("Samples (JSON or JSON Lines)");
    const samples = '{"prompt":"Example","output":"ok"}';
    fireEvent.change(sampleEditor, { target: { value: samples } });
    fireEvent.change(screen.getByLabelText("Rule ID"), { target: { value: "my-rubric" } });
    fireEvent.click(screen.getByRole("tab", { name: "Evaluate adapter" }));
    expect(sampleEditor).not.toBeVisible();
    fireEvent.click(rubrics);
    expect(sampleEditor).toBeVisible();
    expect(sampleEditor).toHaveValue(samples);
    expect(screen.getByLabelText("Rule ID")).toHaveValue("my-rubric");
    expect(invokeMock.mock.calls.filter(([name]) => name === "studio_eval_results_list")).toHaveLength(1);
  });

  it("refreshes saved evaluations from the workbench and ignores an older overview response", async () => {
    const original = invokeMock.getMockImplementation()!;
    const overview = await original("studio_overview");
    let finishOld!: (value: typeof overview) => void;
    const old = new Promise<typeof overview>((resolve) => { finishOld = resolve; });
    const oldRun = { run_id: "stale-run", kind: "finetune", artifacts: {}, status: "failed" };
    const latestRun = { ...oldRun, run_id: "latest-run", status: "completed" };
    let calls = 0;
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") return ++calls === 1 ? old : { ...overview, runs: [latestRun] };
      return original(command);
    });
    render(<EvalLabPage ready />);
    fireEvent.click(screen.getByRole("tab", { name: "Score with a rubric" }));
    await screen.findByText("No saved evaluations.");

    await act(async () => notifyAgentPageSubscribers({
      opId: "eval-refresh", actor: "test", phase: "completed", method: "studio.eval.run_rubric",
      summary: "", refreshScopes: ["eval"], timestamp: new Date().toISOString(),
    }));
    expect(screen.getByRole("checkbox", { name: /latest-run/ })).toBeVisible();
    expect(invokeMock.mock.calls.filter(([name]) => name === "studio_eval_results_list")).toHaveLength(2);
    await act(async () => finishOld({ ...overview, runs: [oldRun] }));
    expect(screen.queryByRole("checkbox", { name: /stale-run/ })).not.toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: /latest-run/ })).toBeVisible();
  });

  it("clears the rubric output through the notebook toolbar without clearing its input", async () => {
    const original = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string) => command === "studio_eval_run_rubric" ? {
      eval_id: "new", overall_score: 88, pass_rate: 1, passed_count: 1, sample_count: 1, samples: [],
    } : original(command));
    render(<EvalLabPage ready />);
    fireEvent.click(screen.getByRole("tab", { name: "Score with a rubric" }));
    fireEvent.click(screen.getByRole("button", { name: "Load Sample Template" }));
    const samples = screen.getByLabelText<HTMLTextAreaElement>("Samples (JSON or JSON Lines)");
    const input = samples.value;
    fireEvent.click(screen.getByRole("button", { name: "Run Rubric Evaluation" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Confirm" }));
    expect(await screen.findByText("Overall score")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Clear outputs" }));
    expect(screen.queryByText("Overall score")).not.toBeInTheDocument();
    expect(samples).toHaveValue(input);
  });

  it("shows DPO controls and reports counts, checksum, and warnings from preference QA", async () => {
    const sha256 = "a".repeat(64);
    const defaultInvoke = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_pairs_export_preference") {
        return {
          path: "/tmp/preference.jsonl", trait: "concise", sha256,
          pair_count: 3, valid_count: 2, dropped_count: 1,
          qa: { identical_response_count: 1, empty_fields_count: 2, duplicate_prompt_count: 3, length_ratio_warnings: 4 },
        };
      }
      return defaultInvoke(command);
    });
    render(<LanguageProvider><ModelStudioPage ready /></LanguageProvider>);
    expect(screen.queryByRole("spinbutton", { name: "Beta" })).not.toBeInTheDocument();
    fireEvent.change(screen.getByRole("combobox", { name: "Training objective" }), { target: { value: "dpo" } });
    expect(screen.getByRole("spinbutton", { name: "Beta" })).toHaveValue(0.1);
    expect(screen.getByRole("combobox", { name: "Preference data source" })).toHaveValue("pairs");
    fireEvent.change(screen.getByRole("textbox", { name: "Pair trait filter" }), { target: { value: " concise " } });
    fireEvent.click(screen.getByRole("button", { name: "Export Preference JSONL & Run QA" }));

    expect(await screen.findByText("QA · 2 valid · 1 dropped")).toBeInTheDocument();
    expect(invokeMock).toHaveBeenCalledWith("studio_pairs_export_preference", { traitName: "concise" });
    expect(screen.getByText(sha256)).toBeInTheDocument();
    expect(screen.getByText("1 dropped due to identical responses")).toBeInTheDocument();
    expect(screen.getByText("2 pairs with empty fields")).toBeVisible();
    expect(screen.getByText("3 duplicate prompts")).toBeVisible();
    expect(screen.getByText("4 response length ratio warnings")).toBeVisible();
    const source = screen.getByRole("combobox", { name: "Preference data source" });
    fireEvent.change(source, { target: { value: "dataset" } });
    expect(screen.queryByRole("button", { name: "Export Preference JSONL & Run QA" })).not.toBeInTheDocument();
    expect(screen.queryByText(sha256)).not.toBeInTheDocument();
    fireEvent.change(source, { target: { value: "pairs" } });
    expect(screen.queryByText(sha256)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Export Preference JSONL & Run QA" }));
    await screen.findByText(sha256);
    fireEvent.change(screen.getByRole("textbox", { name: "Pair trait filter" }), { target: { value: "other" } });
    expect(screen.queryByText(sha256)).not.toBeInTheDocument();
  });

  it("requires a manifest for SFT and dataset preferences but launches DPO from stored pairs alone", async () => {
    const defaultInvoke = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") return { ...(await defaultInvoke(command)), datasets: [] };
      if (command === "studio_pairs_list") {
        return {
          pairs: [{
            pair_id: "pair-1", trait: "concise", prompt: "Say hello", positive_response: "Hi", negative_response: "Goodbye",
          }], traits: ["concise"], total: 1,
        };
      }
      if (command === "studio_finetune_launch") return { run: { run_id: "ft-dpo", status: "queued" } };
      return defaultInvoke(command);
    });
    render(<LanguageProvider><ModelStudioPage ready /></LanguageProvider>);
    await screen.findByText("No dataset ready yet");
    const launch = screen.getByRole("button", { name: "Launch Unsloth Fine-Tune" });
    const cellRun = screen.getByRole("button", { name: "Run cell: Unsloth LoRA Fine-Tune" });
    expect(launch).toBeDisabled();
    expect(cellRun).toBeDisabled();
    fireEvent.change(screen.getByRole("combobox", { name: "Training objective" }), { target: { value: "dpo" } });
    expect(launch).toBeEnabled();
    expect(cellRun).toBeEnabled();
    const source = screen.getByRole("combobox", { name: "Preference data source" });
    fireEvent.change(source, { target: { value: "dataset" } });
    expect(launch).toBeDisabled();
    fireEvent.change(source, { target: { value: "pairs" } });
    const beta = screen.getByRole("spinbutton", { name: "Beta" });
    fireEvent.change(beta, { target: { value: "5.01" } });
    expect(launch).toBeDisabled();
    fireEvent.change(beta, { target: { value: "0.1" } });
    fireEvent.click(launch);

    expect(await screen.findByText(/Studio run prepared: ft-dpo/)).toBeInTheDocument();
    expect(invokeMock).toHaveBeenCalledWith("studio_finetune_launch", expect.objectContaining({
      manifestArtifactId: "", trainingObjective: "dpo", beta: 0.1, preferenceSource: "pairs",
    }));
  });

  it("keeps Seq2Seq on SFT after switching from a preference objective", async () => {
    render(<LanguageProvider><ModelStudioPage ready /></LanguageProvider>);
    const objective = screen.getByRole("combobox", { name: "Training objective" });
    fireEvent.change(objective, { target: { value: "orpo" } });
    expect(screen.getByRole("spinbutton", { name: "Beta" })).toBeInTheDocument();
    fireEvent.change(screen.getByRole("combobox", { name: "Open-weight base model" }), {
      target: { value: "__custom__" },
    });
    fireEvent.change(screen.getByRole("textbox", { name: "Open-weight base model" }), {
      target: { value: "facebook/nllb-200-distilled-600M" },
    });
    expect(objective).toHaveValue("sft");
    expect(objective).toBeDisabled();
    expect(screen.getByText("Seq2Seq translation models use SFT.")).toBeInTheDocument();
    expect(screen.queryByRole("spinbutton", { name: "Beta" })).not.toBeInTheDocument();
  });

  it("blocks preference training and checkpoint resume in local MLX", async () => {
    render(<ModelStudioPage ready />);
    await screen.findByRole("option", { name: "Demo DS (4)" });
    const objective = screen.getByRole("combobox", { name: "Training objective" });
    fireEvent.change(objective, { target: { value: "dpo" } });
    fireEvent.change(screen.getByRole("combobox", { name: "Preference data source" }), { target: { value: "dataset" } });
    fireEvent.click(screen.getByText(/^Advanced training options/));
    const checkpoint = screen.getByRole("textbox", { name: "Resume from checkpoint" });
    fireEvent.change(checkpoint, { target: { value: "checkpoints/step-20" } });
    fireEvent.click(screen.getByRole("tab", { name: "Fine-Tune Local" }));
    fireEvent.click(screen.getByRole("button", { name: "Use Apple MLX" }));

    const launch = screen.getByRole("button", { name: "Launch Unsloth Fine-Tune" });
    expect(launch).toBeDisabled();
    expect(screen.getByRole("button", { name: "Run cell: Unsloth LoRA Fine-Tune" })).toBeDisabled();
    expect(screen.getByRole("alert")).toHaveTextContent("Local MLX supports only SFT without a checkpoint");
    expect(screen.getByRole("option", { name: "DPO" })).toBeDisabled();
    expect(screen.getByRole("option", { name: "ORPO" })).toBeDisabled();
    fireEvent.change(objective, { target: { value: "sft" } });
    expect(launch).toBeDisabled();
    fireEvent.change(checkpoint, { target: { value: "" } });
    expect(checkpoint).toBeDisabled();
    expect(launch).toBeEnabled();
    expect(invokeMock).not.toHaveBeenCalledWith("studio_finetune_launch", expect.anything());
  });

  it("uses the saved Colab order by inheritance and sends an explicit reset when saving default", async () => {
    const original = invokeMock.getMockImplementation()!;
    let workspaceOrder = ["G4", "T4"];
    invokeMock.mockImplementation(async (command: string, payload: { colabGpuFallbackOrder?: string[] }) => {
      if (command === "studio_colab_configure" && payload.colabGpuFallbackOrder) {
        workspaceOrder = payload.colabGpuFallbackOrder;
      }
      if (command === "studio_overview") {
        const overview = await original(command);
        return { ...overview, colab: {
          ...overview.colab, connected: true, execution_mode: "colab_api", colab_gpu_fallback_order: workspaceOrder,
        } };
      }
      return original(command);
    });
    render(<ModelStudioPage ready />);
    await screen.findByRole("option", { name: "Demo DS (4)" });
    fireEvent.click(screen.getByTestId("studio-colab-gear-btn"));
    const order = screen.getByRole("combobox", { name: "Colab GPU fallback order" });
    expect(order).toHaveValue("");
    expect(screen.getByText("Saved workspace order: G4 → T4")).toBeVisible();
    expect(loadStudioDraft("__default__").colabGpuFallbackOrder).toBeUndefined();
    fireEvent.change(order, { target: { value: "L4,T4" } });
    fireEvent.change(order, { target: { value: "" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Colab configuration" }));
    expect(invokeMock).toHaveBeenCalledWith("studio_colab_configure", expect.objectContaining({
      colabGpuFallbackOrder: ["A100", "L4", "T4"],
    }));
    expect(await screen.findByText("Saved workspace order: A100 → L4 → T4")).toBeVisible();
    expect(loadStudioDraft("__default__").colabGpuFallbackOrder).toBeUndefined();
  });

  it("debounces draft writes, skips unchanged data, and flushes on unmount", async () => {
    vi.useFakeTimers();
    const writes = vi.spyOn(Object.getPrototypeOf(window.sessionStorage), "setItem");
    const studioKey = "dataforge.desktop.studioDraft.v1:__default__";
    try {
      window.sessionStorage.setItem(studioKey, '["bad draft"]');
      expect(loadStudioDraft("__default__")).toEqual({});
      writes.mockClear();
      const studio = render(<ModelStudioPage ready />);
      await act(async () => {});
      const epochs = screen.getByRole("spinbutton", { name: "Epochs" });
      fireEvent.change(epochs, { target: { value: "2" } });
      await act(async () => { await vi.advanceTimersByTimeAsync(200); });
      fireEvent.change(epochs, { target: { value: "3" } });
      await act(async () => { await vi.advanceTimersByTimeAsync(249); });
      expect(writes).not.toHaveBeenCalled();
      await act(async () => { await vi.advanceTimersByTimeAsync(1); });
      expect(writes).toHaveBeenCalledTimes(1);
      expect(JSON.parse(window.sessionStorage.getItem(studioKey)!)).toMatchObject({ epochs: "3" });
      fireEvent.change(epochs, { target: { value: "4" } });
      fireEvent.change(epochs, { target: { value: "3" } });
      studio.unmount();
      expect(writes).toHaveBeenCalledTimes(1);

      const evalPage = render(<EvalLabPage ready />);
      await act(async () => {});
      fireEvent.click(screen.getByRole("tab", { name: "A/B Compare" }));
      fireEvent.change(screen.getByPlaceholderText(/Enter a prompt to test Base vs Steered/), { target: { value: "Latest prompt" } });
      expect(loadEvalDraft("__default__").prompt).toBe("Latest prompt");
      expect(window.sessionStorage.getItem("dataforge.desktop.evalDraft.v1:__default__")).toBeNull();
      evalPage.unmount();
      expect(JSON.parse(window.sessionStorage.getItem("dataforge.desktop.evalDraft.v1:__default__")!))
        .toMatchObject({ prompt: "Latest prompt" });
    } finally {
      vi.useRealTimers();
      writes.mockRestore();
    }
  });

  it("round-trips preference training, checkpoint, and GPU order through presets and workspace drafts", async () => {
    const defaultInvoke = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        const overview = await defaultInvoke(command);
        return { ...overview, colab: { ...overview.colab, connected: true, execution_mode: "colab_api" } };
      }
      if (command === "list_local_models") {
        return {
          models: [
            {
              source: "workspace",
              name: "Qwen2.5-3B-Instruct",
              path: "/tmp/models/Qwen2.5-3B-Instruct",
              size_bytes: 6 * 1024 ** 3,
              format: ".safetensors",
              quantization: null,
              runnable_gguf: false,
            },
          ],
          truncated: false,
          registered_paths: [],
        };
      }
      if (command === "studio_notebook_export") {
        return { notebook_json: "{}", filename: "ft.ipynb", relative_path: "studio/notebooks/ft.ipynb" };
      }
      return defaultInvoke(command);
    });
    const writeText = vi.fn().mockResolvedValue(undefined);
    const clipboardDescriptor = Object.getOwnPropertyDescriptor(navigator, "clipboard");
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    const download = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
    try {
      const page = <LanguageProvider><ModelStudioPage ready /></LanguageProvider>;
      const view = render(page);
      await screen.findByRole("option", { name: "Demo DS (4)" });
      fireEvent.click(screen.getByRole("button", { name: "Show code" }));
      fireEvent.click(screen.getByRole("button", { name: "Import JSON" }));
      const field = screen.getByRole("textbox", { name: "Import JSON" });
      const preferenceOptions = {
        trainingObjective: "orpo", beta: 0.25, preferenceSource: "dataset", pairTraitFilter: "concise",
        resumeFromCheckpoint: "checkpoints/step-20", colabGpuFallbackOrder: ["A100", "L4", "G4", "T4"],
      };
      const preset = JSON.parse((field as HTMLTextAreaElement).value);
      fireEvent.change(field, { target: { value: JSON.stringify({ ...preset, epochs: 1.5 }) } });
      fireEvent.click(screen.getByRole("button", { name: "Apply preset" }));
      expect(screen.getByRole("alert")).toHaveTextContent("Invalid JSON preset format");
      fireEvent.change(field, { target: { value: JSON.stringify({
        ...preset, ...preferenceOptions, beta: " 0.25 ", loraR: " 12 ",
      }) } });
      fireEvent.click(screen.getByRole("button", { name: "Apply preset" }));
      expect(screen.getByRole("combobox", { name: "Training objective" })).toHaveValue("orpo");
      expect(screen.getByRole("spinbutton", { name: "Beta" })).toHaveValue(0.25);
      fireEvent.click(screen.getByRole("button", { name: "Copy JSON" }));
      expect(JSON.parse(writeText.mock.calls[0][0])).toMatchObject(preferenceOptions);
      const objective = screen.getByRole("combobox", { name: "Training objective" });
      const beta = screen.getByRole("spinbutton", { name: "Beta" });
      fireEvent.change(beta, { target: { value: "5.01" } });
      expect(beta).toHaveAccessibleDescription("Enter a beta between 0.01 and 5.0.");
      expect(JSON.parse(document.querySelector(".colab-code-preview")!.textContent!)).not.toHaveProperty("beta");
      fireEvent.change(beta, { target: { value: "0.25" } });
      fireEvent.change(objective, { target: { value: "sft" } });
      expect(JSON.parse(document.querySelector(".colab-code-preview")!.textContent!)).not.toHaveProperty("beta");
      fireEvent.change(objective, { target: { value: "orpo" } });

      view.unmount();
      render(page);
      await screen.findByRole("option", { name: "Demo DS (4)" });
      expect(screen.getByRole("combobox", { name: "Training objective" })).toHaveValue("orpo");
      fireEvent.click(screen.getByText(/^Advanced training options/));
      expect(screen.getByRole("textbox", { name: "Resume from checkpoint" })).toHaveValue("checkpoints/step-20");
      expect(screen.getByRole("combobox", { name: "LoRA rank" })).toHaveValue("12");
      fireEvent.click(screen.getByTestId("studio-colab-gear-btn"));
      expect(screen.getByRole("combobox", { name: "Colab GPU fallback order" })).toHaveValue("A100,L4,G4,T4");
      fireEvent.click(screen.getByRole("button", { name: "Export .ipynb" }));
      expect(await screen.findByText("Exported Colab notebook to studio/notebooks/ft.ipynb")).toBeInTheDocument();
      expect(invokeMock).toHaveBeenCalledWith("studio_notebook_export", expect.objectContaining({
        ...preferenceOptions, manifestArtifactId: "manifest-1",
      }));
    } finally {
      download.mockRestore();
      if (clipboardDescriptor) Object.defineProperty(navigator, "clipboard", clipboardDescriptor);
      else Reflect.deleteProperty(navigator, "clipboard");
    }
  });

  it("renders EvalLabPage and displays side-by-side comparison", async () => {
    render(
      <LanguageProvider>
        <EvalLabPage ready={true} />
      </LanguageProvider>,
    );
    fireEvent.click(await screen.findByRole("tab", { name: "A/B Compare" }));
    const textarea = await screen.findByPlaceholderText("Enter a prompt to test Base vs Steered behavior…");
    fireEvent.change(screen.getByLabelText(/Steering strength α/), { target: { value: "20" } });
    fireEvent.change(textarea, { target: { value: "Explain LoRA" } });
    fireEvent.click(screen.getByRole("button", { name: "Run A/B Comparison" }));
    await waitFor(() => expect(screen.getByText("Compare model behavior side by side")).toBeInTheDocument());
    expect(invokeMock).toHaveBeenCalledWith(
      "studio_steering_compare",
      expect.objectContaining({
        vectorId: "vec-1",
        prompt: "Explain LoRA",
        alpha: "20",
      }),
    );
    expect(screen.getByText((_, el) => el?.tagName === "PRE" && el.textContent === "Base text")).toBeInTheDocument();
    expect(screen.getByText((_, el) => el?.tagName === "PRE" && el.textContent === "Steered text")).toBeInTheDocument();
  });

  it("guides users to Step 1 Import when no dataset exists", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["unsloth/Qwen2.5-3B-Instruct-bnb-4bit"],
          colab: {
            client_id: "",
            default_spec: "gpu_t4",
            execution_mode: "notebook_fallback",
            byo_account_only: true,
            keep_alive: false,
            connected: false,
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
            oauth_ready: false,
            specs_count: 5,
          },
          datasets: [],
          counts: { datasets: 0, pairs: 0, vectors: 0, runs: 0 },
          vectors: [],
          runs: [],
        };
      }
      if (command === "studio_colab_specs") return { specs: [], source: "cached_catalog" };
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      return {};
    });

    render(
      <LanguageProvider>
        <ModelStudioPage ready={true} />
      </LanguageProvider>,
    );
    expect(await screen.findByText("No dataset ready yet")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Go to Data import →" })).toHaveAttribute("href", "#/sources");
  });

  it("opens and closes connected Colab settings inside Fine-Tune from the toolbar and compute tab", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["unsloth/Qwen2.5-3B-Instruct-bnb-4bit"],
          colab: {
            client_id: "cid-live",
            default_spec: "gpu_t4",
            execution_mode: "colab_api",
            byo_account_only: true,
            keep_alive: false,
            connected: true,
            has_refresh_token: true,
            expires_at: "2026-11-28T07:51:47Z",
            scopes: ["https://www.googleapis.com/auth/colaboratory"],
            oauth_ready: true,
            specs_count: 11,
          },
          datasets: [{ manifestArtifactId: "manifest-1", displayName: "Demo DS", counts: { accepted: 4 } }],
          counts: { datasets: 1, pairs: 0, vectors: 0, runs: 0 },
          vectors: [],
          runs: [],
        };
      }
      if (command === "studio_colab_specs") return { specs: [{ spec_id: "gpu_t4", accelerator_type: "GPU T4", vram_gb: 16, eligible: true }], source: "live_api" };
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      return {};
    });

    render(
      <LanguageProvider>
        <ModelStudioPage ready={true} />
      </LanguageProvider>,
    );
    const strip = await screen.findByTestId("colab-resource-strip");
    const gpuSelect = within(strip).getByRole("combobox", { name: "GPU to enable" });
    expect(within(gpuSelect).getAllByRole("option").map((option) => (option as HTMLOptionElement).value))
      .toEqual(["colab:gpu_t4"]);
    const gear = screen.getByTestId("studio-colab-gear-btn");
    expect(gear).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByTestId("colab-setup-surface")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("tab", { name: "Model hub" }));
    expect(screen.queryByTestId("colab-resource-strip")).not.toBeInTheDocument();
    fireEvent.click(gear);
    expect(screen.getByRole("tab", { name: "Fine-tuning" })).toHaveAttribute("aria-selected", "true");
    expect(gear).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByTestId("colab-resource-strip")).toBeVisible();
    const fineTune = within(screen.getByRole("region", { name: "Unsloth LoRA Fine-Tune" }));
    const setup = within(fineTune.getByTestId("colab-setup-surface"));
    expect(setup.getByRole("combobox", { name: "Colab GPU runtime spec" })).toHaveValue("gpu_t4");
    expect(setup.getByRole("combobox", { name: "Disconnect automatically when idle" })).toBeVisible();
    expect(setup.getByRole("checkbox", { name: /Auto-fallback to eligible Colab GPUs/ })).toBeVisible();
    expect(setup.getByRole("combobox", { name: "Colab GPU fallback order" })).toBeVisible();
    expect(setup.getByRole("button", { name: "Save Colab configuration" })).toBeVisible();

    fireEvent.click(gear);
    expect(gear).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByTestId("colab-setup-surface")).not.toBeInTheDocument();
    const editColab = fineTune.getByRole("button", { name: "Edit Colab runtime" });
    fireEvent.click(editColab);
    expect(editColab).toHaveAttribute("aria-expanded", "true");
    expect(fineTune.getByTestId("colab-setup-surface")).toBeVisible();
    fireEvent.click(editColab);
    expect(editColab).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByTestId("colab-setup-surface")).not.toBeInTheDocument();

    fireEvent.click(fineTune.getByRole("tab", { name: "SSH GPU" }));
    expect(screen.queryByTestId("colab-resource-strip")).not.toBeInTheDocument();
    fireEvent.click(fineTune.getByRole("tab", { name: "Cloud GPU" }));
    expect(within(screen.getByTestId("colab-resource-strip")).getByRole("combobox", { name: "GPU to enable" }))
      .toHaveValue("colab:gpu_t4");
  });

  it("offers Colab Connect, auto-selects #/studio?dataset, and shows model presets and downloaded adapters", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["unsloth/Qwen3-0.6B-unsloth-bnb-4bit"],
          colab: {
            client_id: "",
            default_spec: "gpu_t4",
            execution_mode: "colab_api",
            byo_account_only: true,
            keep_alive: false,
            connected: false,
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
            oauth_ready: false,
            specs_count: 5,
          },
          datasets: [
            { manifest_artifact_id: "manifest-1", display_name: "First DS", counts: { accepted: 10 } },
            { manifest_artifact_id: "manifest-2", display_name: "JP-VI 80 Pairs", counts: { accepted: 80 } },
          ],
          counts: { datasets: 2, pairs: 0, vectors: 0, runs: 1 },
          vectors: [],
          runs: [
            {
              run_id: "ft-qwen06b-1",
              kind: "finetune",
              status: "completed",
              execution_mode: "colab_api",
              base_model: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
              runtime_spec: "gpu_t4",
              created_at: "2026-11-29T12:00:00Z",
              updated_at: "2026-11-29T12:02:00Z",
              config_summary: { train_loss: 2.1182 },
              artifacts: { adapter_zip_path: "/tmp/ws/studio/adapters/ft-qwen06b-1/ft-qwen06b-1_adapter.zip" },
              events: [],
              error: null,
            },
          ],
        };
      }
      if (command === "studio_colab_specs") {
        return { specs: [{ spec_id: "gpu_t4", accelerator_type: "GPU T4", vram_gb: 16, eligible: true }], source: "cached_catalog" };
      }
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      return {};
    });

    window.location.hash = "#/studio?dataset=manifest-2";
    try {
      const studioView = render(
        <LanguageProvider>
          <ModelStudioPage ready={true} />
        </LanguageProvider>,
      );
      expect(await screen.findByTestId("cloud-provider-colab")).toBeVisible();
      expect(screen.queryByTestId("colab-connect-btn")).not.toBeInTheDocument();
      fireEvent.click(screen.getByTestId("cloud-provider-colab"));
      expect(await screen.findByTestId("colab-connect-btn")).toBeVisible();
      expect(
        screen.queryByRole("option", { name: "Qwen 3 0.6B · Ultra-lightweight & fast (T4 16 GB)" }),
      ).not.toBeInTheDocument();
      expect(screen.getByRole("option", { name: /No models in Model Library yet/i })).toBeInTheDocument();
      const datasetSelect = screen.getByLabelText("Verified dataset") as HTMLSelectElement;
      await waitFor(() => expect(datasetSelect.value).toBe("manifest-2"));
      studioView.unmount();

      render(
        <LanguageProvider>
          <EvalLabPage ready={true} />
        </LanguageProvider>,
      );
      expect(await screen.findByText("Trained LoRA Adapters (Colab Unsloth)")).toBeInTheDocument();
      expect(screen.getByText("ft-qwen06b-1")).toBeInTheDocument();
      expect(screen.getByText("2.1182")).toBeInTheDocument();
      expect(
        screen.getByText("/tmp/ws/studio/adapters/ft-qwen06b-1/ft-qwen06b-1_adapter.zip"),
      ).toBeInTheDocument();
    } finally {
      window.location.hash = "";
    }
  });

  it("offers only Connect before Colab authorization and reveals the inline Client ID only after DF618", async () => {
    const original = invokeMock.getMockImplementation()!;
    const clientId = "123456-abc.apps.googleusercontent.com";
    let loginError: string | null = "DF620";
    let connected = false;
    invokeMock.mockImplementation(async (command: string, payload?: { clientId: string }) => {
      if (command === "studio_colab_login") {
        if (loginError) throw { code: loginError };
        connected = true;
        return { connected, client_id: payload?.clientId };
      }
      if (command === "studio_overview" && connected) {
        const overview = await original(command);
        return { ...overview, colab: { ...overview.colab, connected, client_id: clientId, execution_mode: "colab_api" } };
      }
      return original(command);
    });
    render(<LanguageProvider><ModelStudioPage ready /></LanguageProvider>);
    await screen.findByRole("option", { name: "Demo DS (4)" });
    expect(screen.queryByTestId("colab-setup-surface")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("cloud-provider-colab"));
    const surface = screen.getByTestId("colab-setup-surface");
    const setup = within(surface);
    const connect = setup.getByTestId("colab-connect-btn");
    expect(surface).toHaveClass("colab-setup-surface");
    expect(setup.getByText("Google Colab")).toBeVisible();
    expect(connect).toHaveAccessibleName("Connect");
    expect(setup.getAllByRole("button")).toEqual([connect]);
    expect(surface.querySelector("input, select, textarea")).not.toBeInTheDocument();
    expect(screen.queryByTestId("colab-resource-strip")).not.toBeInTheDocument();

    fireEvent.click(connect);
    expect(invokeMock).toHaveBeenCalledWith("studio_colab_login", { clientId: "", pickClientFile: false });
    expect(await screen.findByRole("alert")).toHaveTextContent("DF620");
    expect(setup.queryByRole("textbox")).not.toBeInTheDocument();

    loginError = "DF618";
    fireEvent.click(connect);
    const inlineClientId = await setup.findByRole("textbox", { name: /Enter a Google Desktop OAuth Client ID/ });
    expect(connect.nextElementSibling).toContainElement(inlineClientId);
    expect(screen.getByRole("alert")).toHaveTextContent("DF618");
    expect(screen.queryByTestId("colab-resource-strip")).not.toBeInTheDocument();

    loginError = null;
    fireEvent.change(inlineClientId, { target: { value: ` ${clientId} ` } });
    fireEvent.click(connect);
    expect(invokeMock.mock.calls.filter(([command]) => command === "studio_colab_login")).toEqual([
      ["studio_colab_login", { clientId: "", pickClientFile: false }],
      ["studio_colab_login", { clientId: "", pickClientFile: false }],
      ["studio_colab_login", { clientId, pickClientFile: false }],
    ]);
    expect(await screen.findByTestId("colab-resource-strip")).toBeVisible();
    expect(screen.queryByTestId("colab-setup-surface")).not.toBeInTheDocument();
  });

  it("wires GPU fallback toggle in ModelStudioPage and Base-vs-LoRA comparison in EvalLabPage", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["unsloth/Qwen3-0.6B-unsloth-bnb-4bit"],
          colab: {
            client_id: "cid-1",
            default_spec: "gpu_t4",
            execution_mode: "colab_api",
            byo_account_only: true,
            keep_alive: false,
            allow_gpu_fallback: false,
            connected: true,
            has_refresh_token: true,
            expires_at: null,
            scopes: [],
            oauth_ready: true,
            specs_count: 5,
          },
          datasets: [{ manifest_artifact_id: "manifest-1", display_name: "JP-VI", counts: { accepted: 80 } }],
          counts: { datasets: 1, pairs: 0, vectors: 0, runs: 1 },
          vectors: [],
          runs: [
            {
              run_id: "ft-qwen06b-eval",
              kind: "finetune",
              status: "completed",
              execution_mode: "colab_api",
              base_model: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
              runtime_spec: "gpu_l4",
              created_at: "2026-11-29T12:00:00Z",
              updated_at: "2026-11-29T12:02:00Z",
              config_summary: { train_loss: 1.9, gpu_fallback_used: true },
              artifacts: { adapter_zip_path: "/tmp/ws/studio/adapters/ft-qwen06b-eval/ft_adapter.zip" },
              events: [],
              error: null,
            },
          ],
        };
      }
      if (command === "studio_colab_specs") return { specs: [{ spec_id: "gpu_t4", accelerator_type: "GPU T4", vram_gb: 16, eligible: true }], source: "cached_catalog" };
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      if (command === "studio_colab_configure") return {};
      if (command === "studio_adapter_compare") {
        return {
          comparison: {
            run_id: "ft-qwen06b-eval",
            base_model: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
            adapter_zip_path: "/tmp/ws/studio/adapters/ft-qwen06b-eval/ft_adapter.zip",
            prompt: "ありがとう",
            base_output: "Cảm ơn (gốc)",
            finetuned_output: "Cảm ơn bạn nhiều lắm!",
            execution_mode: "colab_api",
            mode: "live_colab",
            notebook_path: "/tmp/adapter_eval.ipynb",
            script_path: "/tmp/adapter_eval.py",
            train_loss: 1.9,
          },
          run: { run_id: "eval-1" },
          requires_oauth_for_live_api: false,
        };
      }
      return {};
    });

    const studioView = render(
      <LanguageProvider>
        <ModelStudioPage ready={true} />
      </LanguageProvider>,
    );
    fireEvent.click(screen.getByRole("tab", { name: "All cells" }));
    await screen.findByTestId("colab-resource-strip");
    fireEvent.click(screen.getByTestId("studio-colab-gear-btn"));
    const fbToggle = await screen.findByLabelText(/Auto-fallback to eligible Colab GPUs/);
    fireEvent.click(fbToggle);
    fireEvent.change(screen.getByRole("combobox", { name: "Colab GPU fallback order" }), { target: { value: "L4,T4" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Colab configuration" }));
    await waitFor(() =>
      expect(invokeMock).toHaveBeenCalledWith("studio_colab_configure", {
        clientId: "cid-1",
        defaultSpec: "gpu_t4",
        executionMode: "colab_api",
        allowGpuFallback: true,
        idleTimeoutMinutes: 30,
        colabGpuFallbackOrder: ["L4", "T4"],
      }),
    );
    expect(screen.getByRole("link", { name: "Test in Eval Lab →" })).toHaveAttribute(
      "href",
      "#/eval?run=ft-qwen06b-eval",
    );
    studioView.unmount();

    window.location.hash = "#/eval?run=ft-qwen06b-eval";
    try {
      render(
        <LanguageProvider>
          <EvalLabPage ready={true} />
        </LanguageProvider>,
      );
      const promptBox = await screen.findByPlaceholderText(
        "Enter a prompt or source text to compare Base vs Fine-tuned LoRA output…",
      );
      fireEvent.change(promptBox, { target: { value: "ありがとう" } });
      fireEvent.click(screen.getByRole("button", { name: "Compare base and fine-tuned models" }));
      await waitFor(() => expect(screen.getByText("Base vs Fine-Tuned LoRA Comparison")).toBeInTheDocument());
      expect(screen.getByText((_, el) => el?.tagName === "PRE" && el.textContent === "Cảm ơn (gốc)")).toBeInTheDocument();
      expect(screen.getByText((_, el) => el?.tagName === "PRE" && el.textContent === "Cảm ơn bạn nhiều lắm!")).toBeInTheDocument();
    } finally {
      window.location.hash = "";
    }
  });

  it("supports custom facebook/nllb-200-distilled-600M without hardcoded preset suggestions", async () => {
    render(
      <LanguageProvider>
        <ModelStudioPage ready={true} />
      </LanguageProvider>,
    );
    const select = await screen.findByRole("combobox", { name: "Open-weight base model" });
    expect(
      within(select).queryByRole("option", {
        name: "NLLB-200 Distilled 600M · Dedicated translation Seq2Seq (T4 16 GB)",
      }),
    ).not.toBeInTheDocument();
    fireEvent.change(select, { target: { value: "__custom__" } });
    const input = screen.getByRole("textbox", { name: "Open-weight base model" });
    fireEvent.change(input, { target: { value: "facebook/nllb-200-distilled-600M" } });
    expect(input).toHaveValue("facebook/nllb-200-distilled-600M");
  });

  it("inspects adapter weights, shows heatmap & tensor detail, and saves edited adapter in EvalLabPage", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["facebook/nllb-200-distilled-600M"],
          colab: {
            client_id: "",
            default_spec: "gpu_t4",
            execution_mode: "notebook_fallback",
            byo_account_only: true,
            keep_alive: false,
            connected: false,
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
            oauth_ready: false,
            specs_count: 5,
          },
          datasets: [],
          counts: { datasets: 0, pairs: 0, vectors: 0, runs: 1 },
          vectors: [],
          runs: [
            {
              run_id: "ft-nllb-1",
              kind: "finetune",
              status: "completed",
              execution_mode: "colab_api",
              base_model: "facebook/nllb-200-distilled-600M",
              runtime_spec: "gpu_t4",
              created_at: "2026-11-29T12:00:00Z",
              updated_at: "2026-11-29T12:05:00Z",
              config_summary: { train_loss: 1.42 },
              artifacts: {
                adapter_zip_path: "/tmp/ws/studio/adapters/ft-nllb-1/ft-nllb-1_adapter.zip",
              },
              events: [],
              error: null,
            },
          ],
        };
      }
      if (command === "studio_weights_inspect") {
        return {
          source_path: "/tmp/ws/studio/adapters/ft-nllb-1/ft-nllb-1_adapter.zip",
          tensor_file: "adapter_model.safetensors",
          file_bytes: 1_250_000,
          architecture_summary: "Seq2Seq Encoder-Decoder (1 encoder, 1 decoder)",
          total_tensors: 4,
          total_params: 65_536,
          dtype_counts: { F16: 4 },
          metadata: {},
          adapter_config: { r: 16, lora_alpha: 32 },
          submodules: ["q_proj", "v_proj"],
          layers: [
            {
              layer_key: "E0",
              block_group: "encoder",
              layer_index: 0,
              total_params: 32_768,
              l2_norm: 1.5,
              effective_norm: 0.42,
              submodules: {
                q_proj: { l2_norm: 1.1, effective_norm: 0.35, rms: 0.01, params: 16_384, rank: 16 },
                v_proj: { l2_norm: 1.0, effective_norm: 0.25, rms: 0.01, params: 16_384, rank: 16 },
              },
            },
            {
              layer_key: "D0",
              block_group: "decoder",
              layer_index: 0,
              total_params: 32_768,
              l2_norm: 1.8,
              effective_norm: 0.78,
              submodules: {
                q_proj: { l2_norm: 1.3, effective_norm: 0.61, rms: 0.02, params: 16_384, rank: 16 },
                v_proj: { l2_norm: 1.2, effective_norm: 0.52, rms: 0.02, params: 16_384, rank: 16 },
              },
            },
          ],
          tensors: [
            {
              name: "base_model.model.model.decoder.layers.0.self_attn.v_proj.lora_B.weight",
              dtype: "F16",
              shape: [1024, 16],
              numel: 16_384,
              bytes: 32_768,
              block_group: "decoder",
              layer_index: 0,
              layer_key: "D0",
              submodule: "v_proj",
              lora_side: "lora_B",
              sampled: true,
              l2_norm: 1.2,
              rms: 0.02,
              mean: 0.001,
              std: 0.019,
              min_val: -0.05,
              max_val: 0.06,
              abs_max: 0.06,
              zero_fraction: 0.02,
              histogram: [
                { start: -0.05, end: 0.0, count: 400, norm: 0.2 },
                { start: 0.0, end: 0.06, count: 600, norm: 0.3 },
              ],
              tile: [
                [0.01, -0.02],
                [0.03, -0.01],
              ],
            },
          ],
          run_id: "ft-nllb-1",
          base_model: "facebook/nllb-200-distilled-600M",
        };
      }
      if (command === "studio_weights_edit") {
        const res = await invokeMock("studio_weights_inspect");
        return {
          run: { run_id: "ft-nllb-1-edited", kind: "finetune", status: "completed", artifacts: { adapter_zip_path: "/tmp/ft-nllb-1-edited.zip" } },
          edit_summary: {
            output_path: "/tmp/ft-nllb-1-edited.zip",
            output_bytes: 1_200_000,
            modified_tensors: 2,
            zeroed_tensors: 2,
            global_scale: 1.0,
            layer_scales: { D0: 1.5 },
            zero_modules: ["v_proj"],
          },
          inspection: { ...res, run_id: "ft-nllb-1-edited" },
        };
      }
      return {};
    });

    render(
      <LanguageProvider>
        <EvalLabPage ready={true} />
      </LanguageProvider>,
    );

    fireEvent.click(await screen.findByRole("button", { name: "Inspect Weights" }));
    expect(await screen.findByText("Seq2Seq Encoder-Decoder (1 encoder, 1 decoder)")).toBeInTheDocument();

    expect(screen.getByTestId("wvi-nl-summary")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "D0 v_proj 0.52" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("wvi-toggle-matrix"));
    fireEvent.click(screen.getByRole("button", { name: "D0 v_proj 0.52" }));
    expect(
      await screen.findByText("base_model.model.model.decoder.layers.0.self_attn.v_proj.lora_B.weight"),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("img", {
        name: "base_model.model.model.decoder.layers.0.self_attn.v_proj.lora_B.weight tile",
      }),
    ).toBeInTheDocument();

    const d0Btn = screen.getByRole("button", { name: "D0" });
    fireEvent.mouseDown(d0Btn);
    fireEvent.mouseUp(window);
    fireEvent.click(screen.getByRole("button", { name: "1.5×" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "v_proj" }));

    const outputInput = screen.getByLabelText("Output edited adapter name");
    fireEvent.change(outputInput, { target: { value: "nllb-d0-boost" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Edited Adapter" }));

    await waitFor(() =>
      expect(invokeMock).toHaveBeenCalledWith("studio_weights_edit", {
        runId: "ft-nllb-1",
        outputName: "nllb-d0-boost",
        globalScale: "1.0",
        layerScales: "{\"D0\":1.5}",
        zeroModules: "[\"v_proj\"]",
      }),
    );
  });

  it("inspects steering vector, toggles neuron mute, and saves edited vector in EvalLabPage", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["unsloth/Qwen3-0.6B-unsloth-bnb-4bit"],
          colab: {
            client_id: "",
            default_spec: "gpu_t4",
            execution_mode: "notebook_fallback",
            byo_account_only: true,
            keep_alive: false,
            connected: false,
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
            oauth_ready: false,
            specs_count: 5,
          },
          datasets: [],
          counts: { datasets: 0, pairs: 1, vectors: 1, runs: 0 },
          vectors: [
            {
              vector_id: "vec-1",
              trait: "concise_technical",
              base_model: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
              target_layers: [18],
              layer_fraction: 0.6,
              pair_count: 1,
              vector_dim: 1024,
              top_neurons: [
                { neuron_index: 1, weight: 0.95, polarity: "positive" },
                { neuron_index: 7, weight: -0.62, polarity: "negative" },
              ],
              vector_path: "/tmp/vec.json",
              notebook_path: null,
              source: "colab_extracted",
              created_at: "2026-11-29T00:00:00Z",
            },
          ],
          runs: [],
        };
      }
      if (command === "studio_vector_inspect") {
        return {
          vector_id: "vec-1",
          trait: "concise_technical",
          base_model: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
          target_layers: [18],
          layer_fraction: 0.6,
          vector_path: "/tmp/vec.json",
          has_dense_vector: true,
          status: "dense_loaded",
          vector_dim: 1024,
          l2_norm: 1.0,
          mean: 0.01,
          std: 0.03,
          min_val: -0.62,
          max_val: 0.95,
          abs_max: 0.95,
          raw_diff_norm: 6.42,
          mean_hidden_norm: 38.75,
          top_neurons: [
            { neuron_index: 1, weight: 0.95, polarity: "positive" },
            { neuron_index: 7, weight: -0.62, polarity: "negative" },
          ],
          histogram: [
            { start: -0.62, end: 0.0, count: 500, norm: 0.4 },
            { start: 0.0, end: 0.95, count: 524, norm: 0.6 },
          ],
          magnitude_profile: [0.2, 0.95, 0.4, 0.62],
        };
      }
      if (command === "studio_vector_edit") {
        const res = await invokeMock("studio_vector_inspect");
        return {
          vector: {
            vector_id: "vec-1-edited",
            trait: "concise_technical_edited",
            base_model: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
            target_layers: [18],
            layer_fraction: 0.6,
            pair_count: 1,
            vector_dim: 1024,
            top_neurons: [{ neuron_index: 7, weight: -0.62, polarity: "negative" }],
            vector_path: "/tmp/vec-edited.json",
            notebook_path: null,
            source: "manual_weight_edit",
            created_at: "2026-11-29T01:00:00Z",
          },
          inspection: { ...res, vector_id: "vec-1-edited", trait: "concise_technical_edited" },
        };
      }
      return {};
    });

    function LangSwitcherHarness() {
      const { setLanguage } = useI18n();
      return (
        <button type="button" onClick={() => setLanguage("vi")}>
          Switch VI
        </button>
      );
    }

    render(
      <LanguageProvider>
        <LangSwitcherHarness />
        <EvalLabPage ready={true} />
      </LanguageProvider>,
    );

    fireEvent.click(await screen.findByRole("tab", { name: "A/B Compare" }));
    expect(await screen.findByRole("img", { name: "Magnitude distribution (64 bins)" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Vector Value Histogram" })).toBeInTheDocument();
    expect(screen.getByText("Raw diff norm")).toBeInTheDocument();
    expect(screen.getByText("6.4200")).toBeInTheDocument();
    expect(screen.getByText("Mean hidden norm")).toBeInTheDocument();
    expect(screen.getByText("38.7500")).toBeInTheDocument();
    const alphaInput = screen.getByLabelText(/Steering strength α/);
    expect(alphaInput).toHaveAttribute("min", "-20.0");
    expect(alphaInput).toHaveAttribute("max", "20.0");
    expect(screen.getByLabelText("Clamp abs value max")).toHaveAttribute("placeholder", "Optional (e.g. 0.05)");

    fireEvent.click(screen.getByRole("button", { name: /#1.*\+0\.9500/ }));
    expect(screen.getByText("Neurons disabled · 1")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("checkbox", { name: "L2-normalize output vector" }));
    fireEvent.click(screen.getByRole("button", { name: "Save Edited Vector" }));

    await waitFor(() =>
      expect(invokeMock).toHaveBeenCalledWith("studio_vector_edit", {
        vectorId: "vec-1",
        newTraitName: "concise_technical_edited",
        scale: "1.0",
        zeroNeuronIndices: "[1]",
        normalize: true,
      }),
    );

    // Post-save success banner & Before/After norm delta must remain visible without redundant re-inspect
    expect(await screen.findByText(/Created edited steering vector concise_technical_edited/)).toBeInTheDocument();
    expect(screen.getByText(/Before vs After: L2 norm 1\.0000 → 1\.0000/)).toBeInTheDocument();
    const inspectAfterSave = invokeMock.mock.calls.filter(
      ([cmd, payload]) =>
        cmd === "studio_vector_inspect" &&
        (payload as { vectorId?: string } | undefined)?.vectorId === "vec-1-edited",
    );
    expect(inspectAfterSave.length).toBe(0);

    // Client-side validation rejects scale=0 without calling studio_vector_edit
    const scaleInput = screen.getByLabelText(/Vector scale/);
    expect(scaleInput).toHaveAttribute("min", "-3.0");
    expect(scaleInput).toHaveAttribute("max", "3.0");
    fireEvent.change(scaleInput, { target: { value: "0" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Edited Vector" }));
    expect(
      await screen.findByText("Vector scale must be a non-zero finite number (0 collapses the direction)."),
    ).toBeInTheDocument();
    expect(invokeMock.mock.calls.filter(([cmd]) => cmd === "studio_vector_edit").length).toBe(1);

    // Toggling UI language must not re-fetch studio_vector_inspect or wipe the delta banner
    const inspectCallsBeforeLang = invokeMock.mock.calls.filter(([cmd]) => cmd === "studio_vector_inspect").length;
    fireEvent.click(screen.getByRole("button", { name: "Switch VI" }));
    expect(await screen.findByText(/Trước & Sau chỉnh: chuẩn L2 1\.0000 → 1\.0000/)).toBeInTheDocument();
    expect(invokeMock.mock.calls.filter(([cmd]) => cmd === "studio_vector_inspect").length).toBe(
      inspectCallsBeforeLang,
    );
  });

  it("keeps Weight Inspector adapter dropdown selection, resets controls on save, and shows norm delta", async () => {
    invokeMock.mockImplementation(async (command: string, args?: Record<string, unknown>) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["facebook/nllb-200-distilled-600M"],
          colab: {
            client_id: "",
            default_spec: "gpu_t4",
            execution_mode: "notebook_fallback",
            byo_account_only: true,
            keep_alive: false,
            connected: false,
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
            oauth_ready: false,
            specs_count: 5,
          },
          datasets: [],
          counts: { datasets: 0, pairs: 0, vectors: 0, runs: 2 },
          vectors: [],
          runs: [
            {
              run_id: "ft-run-1",
              kind: "finetune",
              status: "completed",
              execution_mode: "colab_api",
              base_model: "facebook/nllb-200-distilled-600M",
              runtime_spec: "gpu_t4",
              created_at: "2026-11-29T12:00:00Z",
              updated_at: "2026-11-29T12:05:00Z",
              config_summary: { train_loss: 1.5 },
              artifacts: { adapter_zip_path: "/tmp/ft-run-1.zip" },
              events: [],
              error: null,
            },
            {
              run_id: "ft-run-2",
              kind: "finetune",
              status: "completed",
              execution_mode: "colab_api",
              base_model: "Qwen/Qwen3-0.6B",
              runtime_spec: "gpu_t4",
              created_at: "2026-11-29T12:10:00Z",
              updated_at: "2026-11-29T12:15:00Z",
              config_summary: { train_loss: 1.1 },
              artifacts: { adapter_zip_path: "/tmp/ft-run-2.zip" },
              events: [],
              error: null,
            },
          ],
        };
      }
      if (command === "studio_weights_inspect") {
        const runId = (args?.runId as string) || "ft-run-1";
        return {
          source_path: `/tmp/${runId}.zip`,
          tensor_file: "adapter_model.safetensors",
          file_bytes: 500_000,
          architecture_summary: "CausalLM Decoder",
          total_tensors: 2,
          total_params: 4096,
          dtype_counts: { F16: 2 },
          metadata: {},
          adapter_config: { r: 8, lora_alpha: 16 },
          submodules: ["q_proj"],
          layers: [
            {
              layer_key: "L0",
              block_group: "model",
              layer_index: 0,
              total_params: 4096,
              l2_norm: 2.0,
              effective_norm: 1.0,
              submodules: { q_proj: { l2_norm: 2.0, effective_norm: 1.0, rms: 0.01, params: 4096, rank: 8 } },
            },
          ],
          tensors: [],
          run_id: runId,
          base_model: "Qwen/Qwen3-0.6B",
        };
      }
      if (command === "studio_weights_edit") {
        return {
          run: {
            run_id: "ft-run-2-edited",
            kind: "finetune",
            status: "completed",
            artifacts: { adapter_zip_path: "/tmp/ft-run-2-edited.zip" },
          },
          edit_summary: {
            output_path: "/tmp/ft-run-2-edited.zip",
            output_bytes: 500_000,
            modified_tensors: 1,
            zeroed_tensors: 0,
            global_scale: 1.0,
            layer_scales: { L0: 1.5 },
            zero_modules: [],
          },
          inspection: {
            source_path: "/tmp/ft-run-2-edited.zip",
            tensor_file: "adapter_model.safetensors",
            file_bytes: 500_000,
            architecture_summary: "CausalLM Decoder",
            total_tensors: 2,
            total_params: 4096,
            dtype_counts: { F16: 2 },
            metadata: {},
            adapter_config: { r: 8, lora_alpha: 16 },
            submodules: ["q_proj"],
            layers: [
              {
                layer_key: "L0",
                block_group: "model",
                layer_index: 0,
                total_params: 4096,
                l2_norm: 3.0,
                effective_norm: 1.5,
                submodules: { q_proj: { l2_norm: 3.0, effective_norm: 1.5, rms: 0.015, params: 4096, rank: 8 } },
              },
            ],
            tensors: [],
            run_id: "ft-run-2-edited",
            base_model: "Qwen/Qwen3-0.6B",
          },
        };
      }
      return {};
    });

    render(
      <LanguageProvider>
        <EvalLabPage ready={true} />
      </LanguageProvider>,
    );

    const inspectSourceSelect = (await screen.findByLabelText("Adapter run to inspect")) as HTMLSelectElement;
    await waitFor(() => expect(inspectSourceSelect.value).toBe("ft-run-1"));
    fireEvent.change(inspectSourceSelect, { target: { value: "ft-run-2" } });
    await waitFor(() => expect(inspectSourceSelect.value).toBe("ft-run-2"));

    fireEvent.click(screen.getByRole("button", { name: "Inspect Weights" }));
    expect(await screen.findByText("CausalLM Decoder")).toBeInTheDocument();
    expect(invokeMock).toHaveBeenCalledWith("studio_weights_inspect", { runId: "ft-run-2" });

    // Changing source invalidates the old inspection and pending edits.
    fireEvent.change(screen.getByLabelText("Or local .safetensors / .zip path"), {
      target: { value: "/tmp/uninspected-other.zip" },
    });

    expect(screen.queryByRole("button", { name: "Save Edited Adapter" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Reset edits" })).not.toBeInTheDocument();
    expect(invokeMock.mock.calls.some(([command]) => command === "studio_weights_edit")).toBe(false);
  });

  it("renders live telemetry monitor, ?vector= handoff, batch eval table, and model export", async () => {
    invokeMock.mockImplementation(async (command: string, payload?: Record<string, unknown>) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["unsloth/Qwen3-0.6B-unsloth-bnb-4bit"],
          colab: {
            client_id: "cid-1",
            default_spec: "gpu_t4",
            execution_mode: "colab_api",
            byo_account_only: true,
            keep_alive: false,
            connected: true,
            has_refresh_token: true,
            expires_at: null,
            scopes: [],
            oauth_ready: true,
            specs_count: 1,
          },
          datasets: [
            {
              manifestArtifactId: "ds-1",
              manifestContentHash: "h1",
              datasetId: "ds-1",
              displayName: "JP-VI Corpus",
              manifestSchema: "dataforge.m11.v1",
              publishedAt: "2026-11-30T00:00:00Z",
              verificationState: "VALID",
              diagnosticCode: null,
              counts: { accepted: 50 },
              splitCounts: null,
              profileId: "text",
              qualityCeiling: "SILVER",
            },
          ],
          counts: { datasets: 1, pairs: 1, vectors: 2, runs: 2 },
          vectors: [
            {
              vector_id: "vec-1",
              trait: "concise",
              base_model: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
              target_layers: [16],
              layer_fraction: 0.6,
              pair_count: 4,
              vector_dim: 1024,
              top_neurons: [],
              vector_path: "/tmp/vec-1.json",
              notebook_path: null,
              source: "colab_api_live",
              created_at: "2026-11-30T00:00:00Z",
            },
            {
              vector_id: "vec-2",
              trait: "bullet_vi",
              base_model: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
              target_layers: [16],
              layer_fraction: 0.6,
              pair_count: 4,
              vector_dim: 1024,
              top_neurons: [],
              vector_path: "/tmp/vec-2.json",
              notebook_path: null,
              source: "colab_api_live",
              created_at: "2026-11-30T00:01:00Z",
            },
          ],
          runs: [
            {
              run_id: "ft-live-1",
              kind: "finetune",
              status: "completed",
              execution_mode: "colab_api",
              base_model: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
              runtime_spec: "gpu_t4",
              created_at: "2026-11-30T00:00:00Z",
              updated_at: "2026-11-30T00:00:45Z",
              config_summary: {
                gpu_auto_shutdown: true, train_loss: 0.78,
                colab_fallback: {
                  requested_spec: "gpu_a100", active_spec: "gpu_t4", fallback_triggered: true,
                  fallback_order: ["A100", "L4", "T4"], attempted_specs: ["gpu_a100", "gpu_t4"],
                  reason: "Quota exhausted", resumed_checkpoint: "checkpoint-5", updated_at: "2026-11-30T00:00:30Z",
                },
              },
              artifacts: { adapter_zip_path: "/tmp/ft-live-1.zip" },
              events: [{ stage: "train_step", step: 5, epoch: 0.5, loss: 1.12 }],
              error: null,
            },
            {
              run_id: "stx-live-2",
              kind: "steering_extract",
              status: "completed",
              execution_mode: "colab_api",
              base_model: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
              runtime_spec: "gpu_t4",
              created_at: "2026-11-30T00:01:00Z",
              updated_at: "2026-11-30T00:01:20Z",
              config_summary: { vector_id: "vec-2", gpu_auto_shutdown: true },
              artifacts: {},
              events: [{ stage: "steering_extracted", layer_index: 16 }],
              error: null,
            },
          ],
        };
      }
      if (command === "studio_colab_specs") return { specs: [], source: "cached_catalog" };
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      if (command === "review_list") return { items: [], nextCursor: "", end: true, limit: 20 };
      if (command === "studio_steering_compare") {
        return {
          comparison: {
            vector_id: String(payload?.vectorId ?? "vec-2"),
            prompt: "Prompt 1",
            alpha: 20,
            bake_mode: "none",
            base_output: "Base 1",
            steered_output: "Steered 1",
            finetuned_output: null,
            trait_score_base: 1.0,
            trait_score_steered: 5.0,
            trait_score_delta: 4.0,
            top_neurons: [],
            execution_mode: "colab_api",
            mode: "live_colab",
            notebook_path: "/tmp/batch.ipynb",
            script_path: "/tmp/batch.py",
            batch_results: [
              {
                index: 0,
                prompt: "Prompt 1",
                base_output: "Base 1",
                steered_output: "Steered 1",
                trait_score_base: 1.0,
                trait_score_steered: 5.0,
                trait_score_delta: 4.0,
                changed: true,
              },
              {
                index: 1,
                prompt: "Prompt 2",
                base_output: "Base 2",
                steered_output: "Steered 2",
                trait_score_base: 2.0,
                trait_score_steered: 6.5,
                trait_score_delta: 4.5,
                changed: true,
              },
            ],
            batch_summary: {
              prompt_count: 2,
              evaluated_count: 2,
              changed_count: 2,
              changed_vs_base_pct: 100,
              mean_trait_score_base: 1.5,
              mean_trait_score_steered: 5.75,
              mean_trait_score_delta: 4.25,
            },
          },
          run: { run_id: "cmp-batch-1" },
          requires_oauth_for_live_api: false,
        };
      }
      if (command === "studio_model_export") {
        return {
          run: { run_id: "exp-1", kind: "model_export", status: "completed" },
          export_format: "gguf_q4_k_m",
          output_name: "qwen3-vi",
          exported_model_path: "/tmp/exports/qwen3-vi-q4_k_m.gguf",
          modelfile_path: "/tmp/exports/qwen3-vi.Modelfile",
          notebook_path: "/tmp/exp-1.ipynb",
          script_path: "/tmp/exp-1.py",
          local_run_hint: "ollama create qwen3-vi -f qwen3-vi.Modelfile && ollama run qwen3-vi",
          size_bytes: 4096,
          download_skipped_reason: null,
          remote_artifact_path: null,
          requires_oauth_for_live_api: false,
        };
      }
      return {};
    });

    // ReviewPage 1-click link + ModelStudioPage telemetry monitor & #/eval?vector=vec-2 handoff
    const firstRender = render(
      <LanguageProvider>
        <ReviewPage ready={true} />
        <ModelStudioPage ready={true} />
      </LanguageProvider>,
    );
    expect(await screen.findByRole("link", { name: "Open Model Studio →" })).toHaveAttribute("href", "#/studio");
    fireEvent.click(await screen.findByRole("tab", { name: "Run history" }));
    const runsRegion = await screen.findByRole("region", { name: "Project run history" });
    fireEvent.click(within(runsRegion).getAllByRole("button", { name: "Data, settings and evaluations" })[0]);
    const refreshButtons = await screen.findAllByRole("button", { name: "Refresh" });
    expect(refreshButtons.some((btn) => runsRegion.contains(btn))).toBe(true);
    expect(screen.getAllByText("GPU auto-shutdown").length).toBeGreaterThan(0);
    expect(screen.getByText("Requested GPU gpu_a100 · Active GPU gpu_t4")).toBeInTheDocument();
    expect(screen.getByText("Attempted GPUs gpu_a100 → gpu_t4")).toBeInTheDocument();
    expect(screen.getByText("Resumed from checkpoint-5")).toBeInTheDocument();
    expect(screen.getByText(/Live telemetry \(1 events · latest: train_step\)/)).toBeInTheDocument();
    expect(screen.getByText(/\[train_step\] step=5 · epoch=0\.5 · loss=1\.12/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Test steering in Eval Lab" })).toHaveAttribute("href", "#/eval?vector=vec-2");
    firstRender.unmount();

    // EvalLabPage ?vector=vec-2 selection, Batch evaluation table, and Standalone Model Export
    window.location.hash = "#/eval?vector=vec-2";
    render(
      <LanguageProvider>
        <EvalLabPage ready={true} />
      </LanguageProvider>,
    );
    const vecSelect = (await screen.findByLabelText("Steering vector")) as HTMLSelectElement;
    await waitFor(() => expect(vecSelect.value).toBe("vec-2"));

    const batchToggle = screen.getByLabelText("Batch mode (1 prompt per line, max 16 on one VM)");
    fireEvent.click(batchToggle);
    fireEvent.change(
      screen.getByPlaceholderText("Enter 1 prompt per line (up to 16 prompts) to benchmark on one Colab VM…"),
      { target: { value: "Prompt 1\nPrompt 2" } },
    );
    fireEvent.click(screen.getByRole("button", { name: "Run A/B Comparison" }));

    expect(await screen.findByText(/Batch summary: 2 prompts evaluated · 2 changed \(100%\)/)).toBeInTheDocument();
    expect(screen.getByText((_, el) => el?.tagName === "PRE" && el.textContent === "Steered 2")).toBeInTheDocument();
    expect(invokeMock).toHaveBeenCalledWith(
      "studio_steering_compare",
      expect.objectContaining({
        vectorId: "vec-2",
        prompts: JSON.stringify(["Prompt 1", "Prompt 2"]),
      }),
    );

    fireEvent.click(screen.getByRole("tab", { name: "Model Export" }));
    fireEvent.change(screen.getByLabelText("Steering vector to embed in the weights (optional)"), { target: { value: "vec-2" } });
    fireEvent.change(screen.getByLabelText("Output model slug (optional)"), { target: { value: "qwen3-vi" } });
    fireEvent.click(screen.getByRole("button", { name: "Export standalone model" }));

    expect(await screen.findByText("Your exported model is ready.")).toBeInTheDocument();
    expect(screen.getByText("ollama create qwen3-vi -f qwen3-vi.Modelfile && ollama run qwen3-vi")).toBeInTheDocument();
    expect(invokeMock).toHaveBeenCalledWith(
      "studio_model_export",
        expect.objectContaining({
        runId: "ft-live-1",
        vectorId: "vec-2",
        exportFormat: "gguf_q4_k_m",
        bakeMode: "bias_shift",
        outputName: "qwen3-vi",
      }),
    );
  });

  it("supports Local Compute probe, LISA config, and EvalLab Streaming 30B+ Weight Surgery", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["unsloth/Qwen2.5-3B-Instruct-bnb-4bit"],
          colab: {
            client_id: "",
            default_spec: "gpu_t4",
            execution_mode: "local",
            byo_account_only: true,
            keep_alive: false,
            allow_gpu_fallback: false,
            local_python: "/usr/bin/python3",
            local_device: "mps",
            connected: false,
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
            oauth_ready: false,
            specs_count: 5,
          },
          datasets: [{ manifestArtifactId: "manifest-local", displayName: "Local SFT", counts: { accepted: 12 } }],
          counts: { datasets: 1, pairs: 0, vectors: 1, runs: 0 },
          vectors: [
            {
              vector_id: "vec-local-1",
              trait: "concise_technical",
              base_model: "Qwen/Qwen2.5-3B-Instruct",
              target_layers: [12],
              layer_fraction: 0.6,
              pair_count: 4,
              vector_dim: 4,
              top_neurons: [],
              vector_path: "/tmp/vec-local.json",
              notebook_path: null,
              source: "local_mps",
              created_at: "2026-11-30T00:00:00Z",
            },
          ],
          runs: [],
        };
      }
      if (command === "studio_colab_specs") {
        return { specs: [{ spec_id: "gpu_t4", accelerator_type: "NVIDIA_TESLA_T4", vram_gb: 16 }], source: "cached_catalog" };
      }
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      if (command === "studio_local_probe") {
        return {
          os: "Darwin",
          arch: "arm64",
          cpu_count: 8,
          system_ram_gb: 16,
          disk_free_gb: 120,
          python_found: true,
          python_executable: "/usr/bin/python3",
          python_version: "3.11.9",
          probe_error: null,
          accelerator: "mps",
          cuda_available: false,
          cuda_bf16_supported: false,
          cuda_device_name: null,
          cuda_vram_gb: 0,
          cuda_free_vram_gb: 0,
          mps_available: true,
          effective_memory_gb: 16,
          packages: { torch: "2.5.0" },
          missing_packages: [],
          finetune_ready: true,
          steering_ready: true,
          streaming_surgery_ready: true,
          install_hint: "",
          tier_recommendations: [
            { tier: "30B–70B Streaming Weight Surgery", status: "ready", note: "O(1) shard-by-shard" },
          ],
        };
      }
      if (command === "list_local_models") {
        return {
          models: [
            {
              source: "workspace",
              name: "Qwen3-0.6B",
              path: "/tmp/models/Qwen3-0.6B",
              size_bytes: 1.2 * 1024 ** 3,
              format: ".safetensors",
              quantization: null,
              runnable_gguf: false,
            },
          ],
          truncated: false,
          registered_paths: [],
        };
      }
      if (command === "studio_finetune_launch") {
        return { run: { run_id: "ft-local-2", status: "completed" }, requires_oauth_for_live_api: false };
      }
      if (command === "studio_weights_stream_bake") {
        return {
          run: { run_id: "surg-99", kind: "weight_surgery", status: "completed" },
          output_dir: "/tmp/ws/studio/exports/surg-99_qwen32b",
          surgery: {
            source_path: "/tmp/models/qwen32b",
            output_dir: "/tmp/ws/studio/exports/surg-99_qwen32b",
            mode: "orthogonalize",
            alpha: 1.0,
            layer_scale: 1.0,
            is_sharded: true,
            shard_count: 8,
            modified_shards: 6,
            copied_untouched_shards: 2,
            modified_tensors: 48,
            synthesized_biases: 0,
            skipped_shape_mismatches: 0,
            modified_layers: [10, 11],
            target_submodules: ["o_proj", "down_proj"],
            peak_tensor_bytes: 33554432,
            bytes_written: 104857600,
            estimated_ssd_tbw_pct_of_600tbw: 0.0001,
            used_numpy_fastpath: true,
          },
        };
      }
      return {};
    });

    const studioView = render(
      <LanguageProvider>
        <ModelStudioPage ready={true} />
      </LanguageProvider>,
    );
    await screen.findByTestId("colab-resource-strip");
    const localTabPanel = screen.getByRole("tabpanel", { name: "Fine-Tune Local" });
    const localSettings = within(localTabPanel).getByRole("button", { name: "Probe Local Hardware" });
    expect(localSettings).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(localSettings);
    expect(localSettings).toHaveAttribute("aria-expanded", "true");
    const probePanel = await screen.findByTestId("local-probe-panel");
    expect(probePanel).toHaveTextContent("MPS · 16 GB RAM · 120 GB");
    expect(probePanel).toHaveTextContent("O(1) shard-by-shard");
    const localActions = screen.getByRole("button", { name: "Save local configuration" }).parentElement!;
    fireEvent.click(within(localActions).getByRole("button", { name: "Probe Local Hardware" }));
    expect(invokeMock).toHaveBeenCalledWith("studio_local_probe", { pythonExecutable: "/usr/bin/python3" });
    expect(invokeMock.mock.calls.filter(([command]) => command === "studio_local_probe")).toHaveLength(2);
    await waitFor(() => expect(screen.getByRole("button", { name: "Save local configuration" })).toBeEnabled());
    fireEvent.click(localSettings);
    expect(localSettings).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByTestId("local-probe-panel")).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/LISA active layers/), { target: { value: "2" } });
    fireEvent.click(screen.getByRole("button", { name: "Launch Unsloth Fine-Tune" }));
    await waitFor(() =>
      expect(invokeMock).toHaveBeenCalledWith(
        "studio_finetune_launch",
        expect.objectContaining({
          executionMode: "local",
          lisaLayers: "2",
        }),
      ),
    );
    studioView.unmount();

    render(
      <LanguageProvider>
        <EvalLabPage ready={true} />
      </LanguageProvider>,
    );
    fireEvent.click(await screen.findByRole("tab", { name: "Weight Surgery" }));
    const ckptInput = await screen.findByLabelText("Local HF checkpoint folder or .safetensors path");
    fireEvent.change(ckptInput, { target: { value: "/tmp/models/qwen32b" } });
    fireEvent.change(screen.getByLabelText("Target layer indices (optional, comma-separated)"), {
      target: { value: "10, 11" },
    });
    fireEvent.click(screen.getByLabelText("I approve writing the modified checkpoint with the source and settings shown above."));
    fireEvent.click(screen.getByRole("button", { name: "Edit weights one shard at a time" }));

    const resultPanel = await screen.findByTestId("stream-surgery-result");
    expect(resultPanel).toHaveTextContent("/tmp/ws/studio/exports/surg-99_qwen32b");
    expect(resultPanel).toHaveTextContent("shards 6/8 · untouched 2 · tensors 48");
    expect(invokeMock).toHaveBeenCalledWith(
      "studio_weights_stream_bake",
      expect.objectContaining({
        sourcePath: "/tmp/models/qwen32b",
        mode: "orthogonalize",
        vectorId: "vec-local-1",
        layerIndices: "[10,11]",
      }),
    );

    // Switching to bias_shift displays reload compatibility advisory notice and surgery warnings.
    fireEvent.change(screen.getByLabelText("Weight editing mode"), { target: { value: "bias_shift" } });
    expect(await screen.findByTestId("stream-bias-shift-notice")).toHaveTextContent("unexpected_keys");

    invokeMock.mockImplementationOnce(async () => ({
      run: { run_id: "surg-bias", kind: "weight_surgery", status: "completed" },
      output_dir: "/tmp/ws/studio/exports/surg-bias_qwen32b",
      surgery: {
        source_path: "/tmp/models/qwen32b",
        output_dir: "/tmp/ws/studio/exports/surg-bias_qwen32b",
        mode: "bias_shift",
        alpha: 1.0,
        layer_scale: 1.0,
        is_sharded: true,
        shard_count: 8,
        modified_shards: 1,
        copied_untouched_shards: 7,
        modified_tensors: 1,
        synthesized_biases: 1,
        skipped_shape_mismatches: 0,
        modified_layers: [14],
        target_submodules: ["down_proj"],
        peak_tensor_bytes: 32768,
        bytes_written: 1024,
        estimated_ssd_tbw_pct_of_600tbw: 0.0001,
        used_numpy_fastpath: true,
        bias_reload_supported: false,
        warnings: ["Synthesized 1 new .bias tensor(s) ignored as unexpected_keys on reload."],
      },
    }));
    fireEvent.click(screen.getByLabelText("I approve writing the modified checkpoint with the source and settings shown above."));
    fireEvent.click(screen.getByRole("button", { name: "Edit weights one shard at a time" }));
    expect(await screen.findByTestId("stream-surgery-warnings")).toHaveTextContent("unexpected_keys");
  });

  it("renders checkpoint directory inspection summary without crashing when WeightInspectorSection inspects a folder", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["Qwen/Qwen2.5-0.5B-Instruct"],
          colab: {
            client_id: "",
            default_spec: "gpu_t4",
            execution_mode: "local",
            local_python: "/Users/demo/.dataforge/local-ml-venv/bin/python",
            local_device: "mps",
            lisa_layers: 2,
            byo_account_only: true,
            keep_alive: false,
            connected: false,
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
            oauth_ready: false,
            specs_count: 1,
          },
          datasets: [],
          counts: { datasets: 0, pairs: 0, vectors: 0, runs: 0 },
          vectors: [],
          runs: [],
        };
      }
      if (command === "studio_weights_inspect") {
        return {
          source_path: "/tmp/models/qwen25-05b",
          checkpoint_dir: "/tmp/models/qwen25-05b",
          is_sharded: true,
          index_file: "model.safetensors.index.json",
          shard_count: 2,
          shards: [
            { name: "model-00001-of-00002.safetensors", bytes: 500_000_000, tensor_count: 150, layers: [0, 1] },
            { name: "model-00002-of-00002.safetensors", bytes: 488_000_000, tensor_count: 140, layers: [2, 3] },
          ],
          total_tensors: 290,
          total_params: 494_032_768,
          total_bytes: 988_000_000,
          dtype_counts: { BF16: 290 },
          layer_indices: [0, 1, 2, 3],
          layer_count: 4,
          targetable_submodules: ["mlp.down_proj", "self_attn.o_proj"],
          hidden_sizes: [896],
          estimated_peak_ram_bytes: 67_108_864,
          run_id: null,
          base_model: "Qwen/Qwen2.5-0.5B-Instruct",
        };
      }
      return {};
    });

    render(
      <LanguageProvider>
        <EvalLabPage ready={true} />
      </LanguageProvider>,
    );

    const pathInput = await screen.findByLabelText("Or local .safetensors / .zip path");
    fireEvent.change(pathInput, { target: { value: "/tmp/models/qwen25-05b" } });
    fireEvent.click(screen.getByRole("button", { name: "Inspect Weights" }));

    const ckptSummary = await screen.findByTestId("checkpoint-directory-summary");
    expect(ckptSummary).toHaveTextContent("Qwen/Qwen2.5-0.5B-Instruct");
    expect(ckptSummary).toHaveTextContent("290");
    expect(ckptSummary).toHaveTextContent("mlp.down_proj");
    expect(ckptSummary).toHaveTextContent("model-00001-of-00002.safetensors");
    expect(screen.queryByRole("button", { name: "Save Edited Adapter" })).not.toBeInTheDocument();
  });

  it("renders direct workspace open and create buttons when Studio or Eval Lab has a missing workspace", () => {
    const onChooseWorkspace = vi.fn();
    const onInitializeWorkspace = vi.fn();

    const { rerender } = render(
      <LanguageProvider>
        <ModelStudioPage
          ready={false}
          workspace={{ state: "missing" }}
          backend={{ state: "connected", diagnostic: null }}
          onChooseWorkspace={onChooseWorkspace}
          onInitializeWorkspace={onInitializeWorkspace}
        />
      </LanguageProvider>,
    );

    fireEvent.click(screen.getByRole("button", { name: "Open workspace" }));
    fireEvent.click(screen.getByRole("button", { name: "Create a new workspace" }));
    expect(onChooseWorkspace).toHaveBeenCalledTimes(1);
    expect(onInitializeWorkspace).toHaveBeenCalledTimes(1);

    rerender(
      <LanguageProvider>
        <EvalLabPage
          ready={false}
          workspace={{ state: "missing" }}
          backend={{ state: "connected", diagnostic: null }}
          onChooseWorkspace={onChooseWorkspace}
          onInitializeWorkspace={onInitializeWorkspace}
        />
      </LanguageProvider>,
    );

    fireEvent.click(screen.getByRole("button", { name: "Open workspace" }));
    fireEvent.click(screen.getByRole("button", { name: "Create a new workspace" }));
    expect(onChooseWorkspace).toHaveBeenCalledTimes(2);
    expect(onInitializeWorkspace).toHaveBeenCalledTimes(2);
  });

  it("filters notebook cells through the toolbar and restores all cells without the old Runtime cell", async () => {
    const { container, rerender } = render(
      <LanguageProvider>
        <ModelStudioPage ready />
      </LanguageProvider>,
    );

    const studioTabs = within(screen.getByRole("tablist", { name: "Model Studio cells" }));
    const allCells = studioTabs.getByRole("tab", { name: "All cells" });
    fireEvent.click(allCells);
    const fineTune = await screen.findByRole("region", { name: "Unsloth LoRA Fine-Tune" });
    const steeringRun = screen.getByRole("button", { name: "Run cell: Anthropic-Style Contrastive Pairs & Steering" });
    expect(studioTabs.getAllByRole("tab").map((tab) => tab.textContent))
      .toEqual(["All cells", "Model hub", "Model conversion", "Fine-tuning", "Model steering"]);
    expect(container.querySelectorAll(".colab-cell")).toHaveLength(2);
    expect(allCells).toHaveAttribute("aria-selected", "true");
    expect(screen.queryByTestId("colab-compact-bar")).not.toBeInTheDocument();
    expect(screen.queryByTestId("colab-scratchpad")).not.toBeInTheDocument();

    fireEvent.click(studioTabs.getByRole("tab", { name: "Model conversion" }));
    expect(screen.getByRole("region", { name: "Model Converter" })).toBeVisible();
    expect(fineTune).not.toBeInTheDocument();

    fireEvent.click(studioTabs.getByRole("tab", { name: "Fine-tuning" }));
    expect(screen.getByRole("region", { name: "Unsloth LoRA Fine-Tune" })).toBeVisible();
    expect(steeringRun).not.toBeInTheDocument();
    fireEvent.click(studioTabs.getByRole("tab", { name: "Model steering" }));
    expect(screen.queryByRole("region", { name: "Unsloth LoRA Fine-Tune" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Run cell: Anthropic-Style Contrastive Pairs & Steering" })).toBeVisible();

    fireEvent.click(allCells);
    expect(screen.getByRole("region", { name: "Unsloth LoRA Fine-Tune" })).toBeVisible();
    expect(screen.getByRole("button", { name: "Run cell: Anthropic-Style Contrastive Pairs & Steering" })).toBeVisible();

    rerender(
      <LanguageProvider>
        <EvalLabPage ready />
      </LanguageProvider>,
    );

    expect(await screen.findByText("Trained LoRA Adapters (Colab Unsloth)")).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Evaluate adapter" })).toHaveAttribute("aria-selected", "true");
    expect(screen.queryByText("Streaming 30B+ Checkpoint Weight Surgery (O(1) RAM)")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("tab", { name: "Weight Surgery" }));
    expect(screen.queryByText("Trained LoRA Adapters (Colab Unsloth)")).not.toBeInTheDocument();
    expect(screen.getByText("Streaming 30B+ Checkpoint Weight Surgery (O(1) RAM)")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("tab", { name: "All cells" }));
    expect(screen.getByText("Trained LoRA Adapters (Colab Unsloth)")).toBeInTheDocument();
    expect(screen.getByText("Streaming 30B+ Checkpoint Weight Surgery (O(1) RAM)")).toBeInTheDocument();
  });

  it("retains form drafts across tab unmount/remount and cancels active runs", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["unsloth/Qwen3-0.6B-unsloth-bnb-4bit"],
          colab: {
            client_id: "",
            default_spec: "gpu_t4",
            execution_mode: "local",
            byo_account_only: true,
            keep_alive: false,
            connected: false,
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
            oauth_ready: false,
            specs_count: 5,
          },
          datasets: [{ manifestArtifactId: "m-1", displayName: "Demo DS", counts: { accepted: 4 } }],
          counts: { datasets: 1, pairs: 0, vectors: 0, runs: 1 },
          vectors: [],
          runs: [
            {
              run_id: "ft-live-1",
              kind: "finetune",
              status: "running_training",
              execution_mode: "local",
              base_model: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
              runtime_spec: "local_mps",
              created_at: "2026-12-01T00:00:00Z",
              updated_at: "2026-12-01T00:00:05Z",
              config_summary: {},
              artifacts: {},
              events: [],
              error: null,
            },
          ],
        };
      }
      if (command === "studio_colab_specs") return { specs: [], source: "cached_catalog" };
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      if (command === "studio_run_cancel") {
        return {
          run: {
            run_id: "ft-live-1",
            kind: "finetune",
            status: "cancelled",
          },
          already_terminal: false,
        };
      }
      return {};
    });

    const { unmount } = render(
      <LanguageProvider>
        <ModelStudioPage ready workspace={{ state: "valid", displayName: "ws-draft" }} />
      </LanguageProvider>,
    );

    const epochsInput = (await screen.findByLabelText("Epochs")) as HTMLInputElement;
    fireEvent.change(epochsInput, { target: { value: "5" } });
    fireEvent.click(screen.getByRole("tab", { name: "All cells" }));
    fireEvent.click(screen.getByRole("button", { name: "Cancel run" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_run_cancel", { runId: "ft-live-1" }));
    expect(await screen.findByText(/Run cancelled: ft-live-1/)).toBeInTheDocument();

    unmount();

    render(
      <LanguageProvider>
        <ModelStudioPage ready workspace={{ state: "valid", displayName: "ws-draft" }} />
      </LanguageProvider>,
    );
    expect(((await screen.findByLabelText("Epochs")) as HTMLInputElement).value).toBe("5");
  });

  it("highlights inline word differences in Eval Lab A/B comparison and toggles diff off", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: [],
          colab: {
            client_id: "",
            default_spec: "gpu_t4",
            execution_mode: "local",
            byo_account_only: true,
            keep_alive: false,
            connected: false,
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
            oauth_ready: false,
            specs_count: 5,
          },
          datasets: [],
          counts: { datasets: 0, pairs: 1, vectors: 1, runs: 0 },
          vectors: [
            {
              vector_id: "vec-diff",
              trait: "concise",
              base_model: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
              target_layers: [10],
              layer_fraction: 0.6,
              pair_count: 1,
              vector_dim: 4,
              created_at: "2026-12-01T00:00:00Z",
            },
          ],
          runs: [],
        };
      }
      if (command === "studio_steering_compare") {
        return {
          requires_oauth_for_live_api: false,
          run: { run_id: "cmp-1", kind: "eval", status: "completed" },
          comparison: {
            run_id: "cmp-1",
            vector_id: "vec-diff",
            prompt: "Explain gravity",
            alpha: 1.0,
            bake_mode: "none",
            mode: "simulated",
            base_output: "Gravity is a slow mysterious pull.",
            steered_output: "Gravity is a fast measurable force.",
            trait_score_base: 0.2,
            trait_score_steered: 0.85,
            trait_score_delta: 0.65,
            top_neurons: [],
          },
        };
      }
      return {};
    });

    const { container } = render(
      <LanguageProvider>
        <EvalLabPage ready />
      </LanguageProvider>,
    );

    fireEvent.click(await screen.findByRole("tab", { name: "A/B Compare" }));
    const promptInput = await screen.findByPlaceholderText(
      "Enter a prompt to test Base vs Steered behavior…",
    );
    fireEvent.change(promptInput, { target: { value: "Explain gravity" } });
    fireEvent.click(screen.getByRole("button", { name: "Run A/B Comparison" }));

    await screen.findByText("Compare model behavior side by side");
    expect(container.querySelector("mark.diff-del")?.textContent).toContain("slow");
    expect(container.querySelector("mark.diff-ins")?.textContent).toContain("fast");

    fireEvent.click(screen.getByLabelText("Highlight diff"));
    expect(container.querySelector("mark.diff-del")).toBeNull();
    expect(container.querySelector("mark.diff-ins")).toBeNull();
  });

  it("supports Colab Live Loss Curve, GPU Power toggle with separate GPU pre-selection, cell collapse, and preset JSON", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: [],
          colab: {
            connected: true,
            execution_mode: "colab_api",
            default_spec: "gpu_t4",
            client_id: "cid-1",
            has_refresh_token: true,
            expires_at: null,
            scopes: ["https://www.googleapis.com/auth/colaboratory"],
          },
          datasets: [{ manifestArtifactId: "ds-1", displayName: "Dataset 1", counts: { accepted: 50 } }],
          counts: { datasets: 1, pairs: 0, vectors: 0, runs: 1 },
          vectors: [],
          runs: [
            {
              run_id: "ft-curve-1",
              kind: "finetune",
              status: "completed",
              execution_mode: "colab_api",
              base_model: "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
              runtime_spec: "gpu_t4",
              created_at: "2026-12-01T10:00:00Z",
              updated_at: "2026-12-01T10:01:00Z",
              config_summary: { train_loss: 0.92 },
              artifacts: {},
              events: [
                { stage: "train_begin", total_steps: 10, ram_used_gb: 4.1, ram_total_gb: 12.7, disk_free_gb: 64.2, vram_used_gb: 3.2, vram_total_gb: 15.0, gpu_name: "Tesla T4" },
                { stage: "train_step", step: 1, total_steps: 10, epoch: 0.1, loss: 1.85, learning_rate: 0.0002, vram_used_gb: 4.5, steps_per_sec: 1.5, eta_s: 6 },
                { stage: "train_step", step: 2, total_steps: 10, epoch: 0.2, loss: 0.92, learning_rate: 0.00018, vram_used_gb: 4.8, steps_per_sec: 1.6, eta_s: 5 },
              ],
              error: null,
            },
          ],
        };
      }
      if (command === "studio_colab_specs") {
        return {
          specs: [
            { spec_id: "gpu_t4", accelerator_type: "NVIDIA_TESLA_T4", vram_gb: 16, eligible: true },
            { spec_id: "gpu_l4", accelerator_type: "NVIDIA_L4", vram_gb: 24, eligible: true },
          ],
          source: "cached_catalog",
        };
      }
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      if (command === "studio_colab_configure") return {};
      return {};
    });

    render(
      <LanguageProvider>
        <ModelStudioPage ready />
      </LanguageProvider>,
    );

    fireEvent.click(screen.getByRole("tab", { name: "All cells" }));
    // 1. Live Loss Curve + KPI progress rendered
    fireEvent.click((await screen.findAllByRole("button", { name: "Data, settings and evaluations" }))[0]);
    expect(await screen.findByTestId("loss-curve-chart")).toBeInTheDocument();
    expect(screen.getByText("Step 2/10")).toBeInTheDocument();
    expect(screen.getByTestId("gpu-telemetry-chart")).toBeInTheDocument();
    const strip = screen.getByTestId("colab-resource-strip");
    expect(within(strip).getByText("4.1 / 12.7 GB")).toBeVisible();

    // 2. Separate GPU selector lets user pre-select L4 independently of the power button
    const gpuSelect = screen.getByLabelText("GPU to enable") as HTMLSelectElement;
    fireEvent.change(gpuSelect, { target: { value: "colab:gpu_l4" } });
    expect(gpuSelect.value).toBe("colab:gpu_l4");

    // 3. Powering off switches to notebook fallback, which has no live run telemetry.
    fireEvent.click(screen.getByTestId("gpu-power-toggle"));
    await waitFor(() => expect(screen.queryByTestId("gpu-telemetry-chart")).not.toBeInTheDocument());
    expect(screen.getByTestId("gpu-off-indicator")).toHaveTextContent("GPU is OFF");
    expect(screen.getByRole("combobox", { name: "Execution mode" })).toHaveValue("notebook_fallback");
    expect(within(strip).getByText("RAM")).toBeVisible();
    expect(within(strip).getByText("Disk")).toBeVisible();
    expect(within(strip).queryByText("4.1 / 12.7 GB")).not.toBeInTheDocument();

    // 4. Power GPU back ON -> applies pre-selected L4 and restores GPU chart
    await waitFor(() => expect(screen.getByTestId("gpu-power-toggle")).not.toBeDisabled());
    fireEvent.click(screen.getByTestId("gpu-power-toggle"));
    await waitFor(() =>
      expect(invokeMock).toHaveBeenCalledWith(
        "studio_colab_configure",
        expect.objectContaining({ defaultSpec: "gpu_l4", executionMode: "colab_api" }),
      ),
    );
    expect(await screen.findByTestId("gpu-telemetry-chart")).toBeInTheDocument();
    expect(within(strip).getByText("4.1 / 12.7 GB")).toBeVisible();

    // 5. Show code preset JSON & Collapse all cells
    fireEvent.click(screen.getByRole("button", { name: "Show code" }));
    expect(screen.getByText("Reproducible Run Preset (JSON)")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Collapse all" }));
    expect(screen.getByRole("button", { name: "Expand all" })).toBeInTheDocument();
  });

  it("saves the Colab idle timeout, disconnects a warm runtime, and exports a notebook without a scratchpad", async () => {
    let runtimeActive = true;
    let idleTimeoutMinutes = 60;
    invokeMock.mockImplementation(async (command: string, payload?: { idleTimeoutMinutes: number }) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["unsloth/Qwen2.5-3B-Instruct-bnb-4bit"],
          colab: {
            client_id: "demo-client.apps.googleusercontent.com",
            default_spec: "gpu_t4",
            execution_mode: "colab_api",
            byo_account_only: true,
            keep_alive: false,
            idle_timeout_minutes: idleTimeoutMinutes,
            connected: true,
            has_refresh_token: true,
            expires_at: "2026-12-01T12:00:00Z",
            scopes: [],
            oauth_ready: true,
            specs_count: 2,
            active_runtime: {
              active: runtimeActive,
              runtime_name: runtimeActive ? "rt-warm-7" : "",
              spec_id: "gpu_t4",
              started_at: "2026-12-01T11:50:00Z",
              last_used_at: "2026-12-01T11:55:00Z",
              idle_timeout_minutes: idleTimeoutMinutes,
              idle_seconds: 12,
              expires_in_seconds: 3588,
              expired: false,
            },
          },
          datasets: [{ manifestArtifactId: "manifest-1", displayName: "Demo DS", counts: { accepted: 4 } }],
          counts: { datasets: 1, pairs: 0, vectors: 0, runs: 0 },
          vectors: [],
          runs: [],
        };
      }
      if (command === "studio_colab_specs") {
        return {
          specs: [{ spec_id: "gpu_t4", accelerator_type: "NVIDIA_TESLA_T4", vram_gb: 16, eligible: true }],
          source: "cached_catalog",
        };
      }
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      if (command === "studio_colab_configure") {
        idleTimeoutMinutes = payload?.idleTimeoutMinutes ?? idleTimeoutMinutes;
        return { ok: true };
      }
      if (command === "studio_colab_disconnect") {
        runtimeActive = false;
        return { disconnected: true, runtime_name: "rt-warm-7", colab_status: { connected: true } };
      }
      if (command === "list_local_models") {
        return {
          models: [
            {
              source: "workspace",
              name: "Qwen2.5-3B-Instruct",
              path: "/tmp/models/Qwen2.5-3B-Instruct",
              size_bytes: 6 * 1024 ** 3,
              format: ".safetensors",
              quantization: null,
              runnable_gguf: false,
            },
          ],
          truncated: false,
          registered_paths: [],
        };
      }
      if (command === "studio_notebook_export") {
        return {
          filename: "Qwen2.5-3B_colab.ipynb",
          relative_path: "studio/notebooks/Qwen2.5-3B_colab.ipynb",
          cell_count: 4,
          notebook_json: '{"nbformat":4,"nbformat_minor":5,"cells":[]}',
        };
      }
      return {};
    });

    render(
      <LanguageProvider>
        <ModelStudioPage ready />
      </LanguageProvider>,
    );

    await screen.findByTestId("colab-resource-strip");
    expect(screen.queryByTestId("colab-setup-surface")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("studio-colab-gear-btn"));
    const setup = within(screen.getByTestId("colab-setup-surface"));
    expect(setup.getByText("Session gpu_t4 ready · Idle for 12 s")).toBeVisible();
    expect(screen.queryByTestId("colab-scratchpad")).not.toBeInTheDocument();
    const idleSelect = setup.getByRole("combobox", { name: "Disconnect automatically when idle" });
    expect(idleSelect).toHaveValue("60");
    fireEvent.change(idleSelect, { target: { value: "30" } });
    fireEvent.click(setup.getByRole("button", { name: "Save Colab configuration" }));
    await waitFor(() =>
      expect(invokeMock).toHaveBeenCalledWith(
        "studio_colab_configure",
        expect.objectContaining({ idleTimeoutMinutes: 30 }),
      ),
    );

    const disconnect = setup.getByRole("button", { name: "Disconnect runtime" });
    await waitFor(() => expect(disconnect).toBeEnabled());
    expect(idleSelect).toHaveValue("30");
    fireEvent.click(disconnect);
    fireEvent.click(screen.getByRole("button", { name: "Confirm" }));
    await waitFor(() =>
      expect(invokeMock).toHaveBeenCalledWith("studio_colab_disconnect", { suppressErrors: false }),
    );
    expect(await screen.findByText("Disconnected from the Colab runtime.")).toBeInTheDocument();
    expect(await setup.findByText("No active GPU session.")).toBeVisible();
    expect(setup.queryByRole("button", { name: "Disconnect runtime" })).not.toBeInTheDocument();

    const download = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
    try {
      fireEvent.click(screen.getByRole("button", { name: "Export .ipynb" }));
      expect(await screen.findByText("Exported Colab notebook to studio/notebooks/Qwen2.5-3B_colab.ipynb")).toBeInTheDocument();
      expect(invokeMock).toHaveBeenCalledWith("studio_notebook_export", expect.objectContaining({ scratchpadCode: "" }));
      expect(download).toHaveBeenCalled();
    } finally {
      download.mockRestore();
    }
  });

  it("hydrates saved non-default Colab GPU spec and auto-disconnects expired warm runtime", async () => {
    let runtimeActive = true;
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["unsloth/Qwen2.5-3B-Instruct-bnb-4bit"],
          colab: {
            client_id: "demo-client.apps.googleusercontent.com",
            default_spec: "gpu_l4",
            execution_mode: "colab_api",
            byo_account_only: true,
            keep_alive: false,
            idle_timeout_minutes: 15,
            connected: true,
            has_refresh_token: true,
            expires_at: "2026-12-01T12:00:00Z",
            scopes: [],
            oauth_ready: true,
            specs_count: 2,
            active_runtime: runtimeActive
              ? {
                  active: true,
                  runtime_name: "rt-expired-l4",
                  spec_id: "gpu_l4",
                  started_at: "2026-12-01T11:00:00Z",
                  last_used_at: "2026-12-01T11:05:00Z",
                  idle_timeout_minutes: 15,
                  idle_seconds: 950,
                  expires_in_seconds: 0,
                  expired: true,
                }
              : {
                  active: false,
                  runtime_name: "",
                  spec_id: "",
                  started_at: null,
                  last_used_at: null,
                  idle_timeout_minutes: 15,
                  idle_seconds: 0,
                  expires_in_seconds: 900,
                  expired: false,
                },
            oauth_checklist: [
              { id: "client_id", ok: true, detail: "Configured" },
              { id: "sign_in", ok: true, detail: "Authenticated" },
              { id: "runtime_ready", ok: true, detail: "Warm session: gpu_l4" },
            ],
          },
          datasets: [],
          counts: { datasets: 0, pairs: 0, vectors: 0, runs: 0 },
          vectors: [],
          runs: [],
        };
      }
      if (command === "studio_colab_specs") {
        return {
          specs: [
            { spec_id: "gpu_t4", accelerator_type: "NVIDIA_TESLA_T4", vram_gb: 16, eligible: true },
            { spec_id: "gpu_l4", accelerator_type: "NVIDIA_L4", vram_gb: 24, eligible: true },
          ],
          source: "cached_catalog",
        };
      }
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      if (command === "studio_colab_disconnect") {
        runtimeActive = false;
        return { disconnected: true, runtime_name: "rt-expired-l4", colab_status: { connected: true } };
      }
      return {};
    });

    render(
      <LanguageProvider>
        <ModelStudioPage ready />
      </LanguageProvider>,
    );

    await waitFor(() =>
      expect(invokeMock).toHaveBeenCalledWith("studio_colab_disconnect", { suppressErrors: false }),
    );
    const targetSelect = (await screen.findByLabelText("GPU to enable")) as HTMLSelectElement;
    expect(targetSelect.value).toBe("colab:gpu_l4");
    fireEvent.click(screen.getByTestId("studio-colab-gear-btn"));
    const specSelect = (await screen.findByLabelText("Colab GPU runtime spec")) as HTMLSelectElement;
    expect(specSelect.value).toBe("gpu_l4");
  });

  it("renders Track 2 UX: NL Weight Inspector presets, idle 0% GPU strip, InfoPopover, and 4-step workflow strip", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["Qwen/Qwen2.5-0.5B-Instruct"],
          colab: {
            client_id: "",
            default_spec: "gpu_t4",
            execution_mode: "notebook_fallback",
            byo_account_only: true,
            keep_alive: false,
            connected: false,
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
            oauth_ready: false,
            specs_count: 5,
          },
          datasets: [{ manifestArtifactId: "m-ux", displayName: "UX DS", counts: { accepted: 5 } }],
          counts: { datasets: 1, pairs: 0, vectors: 0, runs: 1 },
          vectors: [],
          runs: [
            {
              run_id: "ft-qwen-24l",
              kind: "finetune",
              status: "completed",
              execution_mode: "colab_api",
              base_model: "Qwen/Qwen2.5-0.5B-Instruct",
              runtime_spec: "gpu_t4",
              created_at: "2026-12-01T00:00:00Z",
              updated_at: "2026-12-01T00:05:00Z",
              config_summary: { train_loss: 0.9 },
              artifacts: { adapter_zip_path: "/tmp/ft-qwen-24l.zip" },
              events: [],
              error: null,
            },
          ],
        };
      }
      if (command === "studio_colab_specs") {
        return {
          specs: [{ spec_id: "gpu_t4", accelerator_type: "NVIDIA_TESLA_T4", vram_gb: 16, eligible: true }],
        };
      }
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      if (command === "studio_local_probe") {
        return {
          accelerator: "mps",
          system_ram_gb: 16,
          mps_available: true,
          effective_memory_gb: 16,
          disk_free_gb: 90,
          cuda_vram_gb: 0,
          finetune_ready: true,
          steering_ready: true,
          streaming_surgery_ready: true,
          tier_recommendations: [],
        };
      }
      if (command === "studio_weights_inspect") {
        const layers = Array.from({ length: 24 }, (_, idx) => {
          const baseNorm = idx >= 16 ? 0.9 : idx >= 8 ? 0.35 : 0.2;
          return {
            layer_key: `L${idx}`,
            block_group: "model",
            layer_index: idx,
            total_params: 1024,
            l2_norm: baseNorm * 2,
            effective_norm: baseNorm,
            submodules: {
              q_proj: { l2_norm: baseNorm, effective_norm: baseNorm * 0.3, rms: 0.01, params: 512, rank: 8 },
              down_proj: { l2_norm: baseNorm, effective_norm: baseNorm * 0.7, rms: 0.02, params: 512, rank: 8 },
            },
          };
        });
        return {
          source_path: "/tmp/ft-qwen-24l.zip",
          tensor_file: "adapter_model.safetensors",
          file_bytes: 250_000,
          architecture_summary: "CausalLM 24 layers",
          total_tensors: 48,
          total_params: 24_576,
          dtype_counts: { F16: 48 },
          metadata: {},
          adapter_config: { r: 8, lora_alpha: 16 },
          submodules: ["q_proj", "down_proj"],
          layers,
          tensors: [],
          run_id: "ft-qwen-24l",
          base_model: "Qwen/Qwen2.5-0.5B-Instruct",
        };
      }
      return {};
    });

    // Unit-check analyzeWeightRegions & buildBehaviorPresetScales
    const sampleKeys = Array.from({ length: 24 }, (_, i) => `L${i}`);
    const boostPreset = buildBehaviorPresetScales(sampleKeys, "boost_style");
    expect(boostPreset.scales.L23).toBe(1.35);
    expect(boostPreset.focusLayers).toEqual(["L16", "L17", "L18", "L19", "L20", "L21", "L22", "L23"]);
    const grammarPreset = buildBehaviorPresetScales(sampleKeys, "preserve_grammar");
    expect(grammarPreset.scales.L0).toBe(0.25);

    const studioView = render(
      <LanguageProvider>
        <ModelStudioPage ready />
      </LanguageProvider>,
    );

    await screen.findByRole("option", { name: "UX DS (5)" });
    expect(screen.queryByTestId("colab-resource-strip")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "Fine-Tune Local" }));
    expect(screen.queryByTestId("colab-resource-strip")).not.toBeInTheDocument();
    const strip = await screen.findByTestId("colab-resource-strip");
    expect(strip).toHaveTextContent("Ready · 16 GB");
    const gpuBox = screen.getByTestId("gpu-control-box");
    expect(gpuBox).toHaveAttribute("data-idle", "true");
    expect(gpuBox.querySelector(".resource-meter-fill.is-gpu")).toHaveStyle({ width: "0%" });

    expect(screen.queryByTestId("studio-workflow-strip")).not.toBeInTheDocument();

    // InfoPopover opens and closes cleanly
    const popBtns = screen.getAllByRole("button", { name: "More details" });
    fireEvent.click(popBtns[0]);
    expect(screen.getByRole("tooltip")).toBeInTheDocument();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument();
    studioView.unmount();

    // Weight Inspector NL Summary & 3 Behavioral Presets
    render(
      <LanguageProvider>
        <EvalLabPage ready />
      </LanguageProvider>,
    );
    const inspect = screen.getByRole("button", { name: "Inspect Weights" });
    await waitFor(() => expect(inspect).toBeEnabled());
    fireEvent.click(inspect);
    const nlCard = await screen.findByTestId("wvi-nl-summary");
    expect(nlCard).toHaveTextContent("L16–L23 · Style & Tone");
    expect(nlCard).toHaveTextContent("MLP (gate/up/down_proj)");
    fireEvent.click(screen.getByRole("button", { name: "Boost Style" }));
    expect(await screen.findByText("Applied preset: Boost Style")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Reduce Overfitting" }));
    expect(await screen.findByText("Applied preset: Reduce Overfitting")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Preserve Base Grammar" }));
    expect(await screen.findByText("Applied preset: Preserve Base Grammar")).toBeInTheDocument();

    const analysis = analyzeWeightRegions({
      source_path: "/tmp/a.zip",
      tensor_file: "adapter_model.safetensors",
      file_bytes: 100,
      architecture_summary: "CausalLM",
      total_tensors: 2,
      total_params: 100,
      dtype_counts: { F16: 2 },
      metadata: {},
      adapter_config: null,
      submodules: ["q_proj", "down_proj"],
      layers: sampleKeys.map((k, idx) => ({
        layer_key: k,
        block_group: "model",
        layer_index: idx,
        total_params: 10,
        l2_norm: 1,
        effective_norm: idx >= 16 ? 1.0 : 0.1,
        submodules: {
          q_proj: { l2_norm: 0.2, effective_norm: 0.1, rms: 0.01, params: 5, rank: 8 },
          down_proj: { l2_norm: 0.8, effective_norm: 0.9, rms: 0.02, params: 5, rank: 8 },
        },
      })),
      tensors: [],
      run_id: null,
      base_model: null,
    });
    expect(analysis.dominantZone).toBe("style");
    expect(analysis.dominantModule).toBe("mlp");
  });

  it("supports Hugging Face Hub search/pull in ModelStudioPage and push in EvalLabPage", async () => {
    const sha40 = "0123456789abcdef0123456789abcdef01234567";
    const baseImpl = invokeMock.getMockImplementation();
    invokeMock.mockImplementation(async (command: string, payload?: unknown) => {
      if (command === "studio_hf_status") {
        return {
          authenticated: true,
          verified: true,
          username: "hf_tester",
          fullname: "HF Tester",
          auth_type: "access_token",
          auth_error: "",
          token_backend: "memory",
          token_masked: "hf_****...9999",
          pulled_models: [],
          pulled_datasets: [],
          push_history: [],
        };
      }
      if (command === "studio_hf_search" && (payload as { query: string }).query === "__trending__") {
        return { query: "__trending__", kind: "model", safetensors_only: false, count: 0, results: [] };
      }
      if (command === "studio_hf_search") {
        return {
          query: "Qwen2.5",
          kind: "model",
          safetensors_only: false,
          count: 1,
          results: [
            {
              repo_id: "Qwen/Qwen2.5-0.5B-Instruct",
              kind: "model",
              sha: sha40,
              downloads: 1200,
              likes: 42,
              private: false,
              gated: false,
              pipeline_tag: "text-generation",
              license: "apache-2.0",
              tags: ["safetensors"],
              has_safetensors: true,
              safetensors_files: ["model.safetensors"],
              unsafe_weight_files: [],
              total_safetensors_bytes: 1024,
            },
          ],
        };
      }
      if (command === "studio_hf_pull") {
        return {
          repo_id: "Qwen/Qwen2.5-0.5B-Instruct",
          kind: "model",
          revision: sha40,
          local_dir: "/tmp/ws/studio/hf/models/Qwen--Qwen2.5-0.5B-Instruct--0123456789ab",
          manifest_path: "/tmp/ws/studio/hf/models/Qwen--Qwen2.5-0.5B-Instruct--0123456789ab/manifest.json",
          files: [{ path: "model.safetensors", size: 1024, sha256: "a".repeat(64) }],
          skipped_files: [],
          total_bytes: 1024,
          security_report: { passed: true },
          pulled_at: "2026-12-02T00:00:00Z",
        };
      }
      if (command === "studio_hf_push") {
        return {
          repo_id: "hf_tester/my-vec",
          repo_url: "https://huggingface.co/hf_tester/my-vec",
          commit_url: "https://huggingface.co/hf_tester/my-vec/commit/abc",
          commit_oid: sha40,
          branch: "main",
          private: true,
          uploaded_files: ["vec-1.json", "README.md"],
          lfs_files: [],
          total_bytes: 512,
          artifact_kind: "steering_vector",
          model_card_preview: "---\nlicense: \"apache-2.0\"\n---",
        };
      }
      return baseImpl ? baseImpl(command, payload as never) : {};
    });

    const studioView = render(
      <LanguageProvider>
        <ModelStudioPage ready />
      </LanguageProvider>,
    );
    fireEvent.click(screen.getByRole("tab", { name: "Model hub" }));
    const hfPanel = within(await screen.findByTestId("hf-hub-search-pull"));
    expect(invokeMock).toHaveBeenCalledWith("studio_hf_search", expect.objectContaining({ query: "__trending__" }));

    const searchInput = hfPanel.getByRole("textbox", { name: "Search Hub" });
    fireEvent.change(searchInput, { target: { value: "Qwen2.5" } });
    fireEvent.submit(searchInput.closest("form")!);
    expect(invokeMock).toHaveBeenCalledWith("studio_hf_search", expect.objectContaining({ query: "Qwen2.5" }));
    const hubList = hfPanel.getByRole("region", { name: "Hub results" });
    const result = await within(hubList).findByRole("button", { name: /Qwen\/Qwen2\.5-0\.5B-Instruct/ });
    fireEvent.click(result);

    const detail = hfPanel.getByRole("region", { name: "Inspect Quants & Files" });
    fireEvent.click(await within(detail).findByRole("button", { name: /^Download/ }));
    await waitFor(() => {
      expect(invokeMock).toHaveBeenCalledWith("studio_hf_pull", {
        repoId: "Qwen/Qwen2.5-0.5B-Instruct",
        revision: sha40,
        kind: "model",
      });
    });
    studioView.unmount();

    render(
      <LanguageProvider>
        <EvalLabPage ready />
      </LanguageProvider>,
    );
    fireEvent.click(screen.getByRole("tab", { name: "Model Export" }));
    const pushPanel = await screen.findByTestId("hf-hub-push");
    expect(pushPanel).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Artifact kind"), {
      target: { value: "steering_vector" },
    });
    fireEvent.change(screen.getByPlaceholderText("username/my-dataforge-model"), {
      target: { value: "hf_tester/my-vec" },
    });
    fireEvent.click(screen.getByLabelText("Confirm push (PUSH_HUGGINGFACE_HUB)"));
    fireEvent.click(screen.getByRole("button", { name: "Push to Hugging Face Hub" }));
    await waitFor(() => {
      expect(invokeMock).toHaveBeenCalledWith(
        "studio_hf_push",
        expect.objectContaining({
          repoId: "hf_tester/my-vec",
          artifactKind: "steering_vector",
          confirmation: "PUSH_HUGGINGFACE_HUB",
        }),
      );
    });
  });

  it("supports Apple Silicon MLX (local_mlx) target selection, probe readiness, config save, and MLX export formats", async () => {
    const sampleProbe = {
      os: "Darwin",
      arch: "arm64",
      cpu_count: 8,
      system_ram_gb: 16,
      disk_free_gb: 120,
      python_found: true,
      python_executable: "/Users/demo/.dataforge/local-ml-venv/bin/python",
      python_version: "3.11.9",
      probe_error: null,
      accelerator: "mps",
      apple_silicon: true,
      cuda_available: false,
      cuda_bf16_supported: false,
      cuda_device_name: null,
      cuda_vram_gb: 0,
      cuda_free_vram_gb: 0,
      mps_available: true,
      mlx_available: false,
      mlx_metal_available: false,
      mlx_device: null,
      mlx_ready: false,
      mlx_missing_packages: ["mlx", "mlx_lm"],
      mlx_install_hint: "uv pip install --python /Users/demo/.dataforge/local-ml-venv/bin/python mlx mlx-lm",
      effective_memory_gb: 16,
      packages: { torch: "2.5.0", mlx: null, mlx_lm: null },
      missing_packages: [],
      finetune_ready: true,
      steering_ready: true,
      streaming_surgery_ready: true,
      install_hint: "Optional faster Apple Silicon MLX: uv pip install --python /Users/demo/.dataforge/local-ml-venv/bin/python mlx mlx-lm",
      tier_recommendations: [],
    };
    const gpuOptions = buildGpuTargetOptions(sampleProbe, [], "local_mlx");
    expect(gpuOptions.some((opt) => opt.key === "local_mlx:mlx" && opt.mode === "local_mlx")).toBe(true);
    expect(defaultGpuTargetKey(gpuOptions, "local_mlx", "mps", "gpu_t4")).toBe("local_mlx:mlx");

    let currentMode = "local_mlx";
    invokeMock.mockImplementation(async (command: string, payload?: { executionMode?: string }) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["Qwen/Qwen2.5-0.5B-Instruct"],
          colab: {
            client_id: "",
            default_spec: "gpu_t4",
            execution_mode: currentMode,
            byo_account_only: true,
            keep_alive: false,
            allow_gpu_fallback: false,
            local_python: "/Users/demo/.dataforge/local-ml-venv/bin/python",
            local_device: "mps",
            connected: false,
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
            oauth_ready: false,
            specs_count: 3,
          },
          datasets: [{ manifestArtifactId: "ds-mlx", displayName: "MLX SFT", counts: { accepted: 5 } }],
          counts: { datasets: 1, pairs: 0, vectors: 0, runs: 1 },
          vectors: [],
          runs: [
            {
              run_id: "ft-mlx-1",
              kind: "finetune",
              status: "completed",
              execution_mode: "local_mlx",
              base_model: "Qwen/Qwen2.5-0.5B-Instruct",
              runtime_spec: "local_mlx",
              created_at: "2026-12-02T00:00:00Z",
              updated_at: "2026-12-02T00:00:05Z",
              config_summary: {},
              artifacts: { adapter_zip_path: "/tmp/ft_mlx_adapter.zip" },
              events: [{ stage: "training_completed", micro_steps: 6, optimizer_steps: 2 }],
              error: null,
            },
          ],
        };
      }
      if (command === "studio_colab_specs") return { specs: [], source: "cached_catalog" };
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      if (command === "studio_local_probe") return sampleProbe;
      if (command === "studio_colab_configure") {
        currentMode = payload?.executionMode ?? currentMode;
        return { execution_mode: currentMode, connected: false, default_spec: "gpu_t4" };
      }
      return {};
    });

    const studioView = render(
      <LanguageProvider>
        <ModelStudioPage ready />
      </LanguageProvider>,
    );
    const strip = await screen.findByTestId("colab-resource-strip");
    const gpuSelect = within(strip).getByRole("combobox", { name: "GPU to enable" });
    expect(gpuSelect).toHaveValue("local_mlx:mlx");
    expect(screen.getByText(/full batch of distinct validation records/)).toBeInTheDocument();
    expect(within(gpuSelect).getAllByRole("option").map((option) => (option as HTMLOptionElement).value))
      .toEqual(["local:mps", "local_mlx:mlx"]);
    const localTabPanel = screen.getByRole("tabpanel", { name: "Fine-Tune Local" });
    expect(localTabPanel).toHaveTextContent("Apple MLX");
    fireEvent.click(within(localTabPanel).getByRole("button", { name: "Probe Local Hardware" }));
    const probePanel = await screen.findByTestId("local-probe-panel");
    expect(probePanel).toHaveTextContent("APPLE MLX · 16 GB RAM · 120 GB");
    expect(probePanel).toHaveTextContent("Missing mlx / mlx-lm");
    expect(probePanel).toHaveTextContent("mlx mlx-lm");

    fireEvent.click(screen.getByRole("button", { name: "Save local configuration" }));
    await waitFor(() =>
      expect(invokeMock).toHaveBeenCalledWith(
        "studio_colab_configure",
        expect.objectContaining({ executionMode: "local_mlx" }),
      ),
    );
    fireEvent.click(await screen.findByRole("tab", { name: "Run history" }));
    fireEvent.click((await screen.findAllByRole("button", { name: "Data, settings and evaluations" }))[0]);
    expect(screen.getByText(/Optimizer updates/)).toHaveTextContent("Optimizer updates: 2");
    studioView.unmount();

    render(
      <LanguageProvider>
        <EvalLabPage ready />
      </LanguageProvider>,
    );
    fireEvent.click(await screen.findByRole("tab", { name: "Model Export" }));
    const formatSelect = await screen.findByLabelText("Target export format");
    expect(formatSelect).toContainHTML("mlx_4bit");
    expect(formatSelect).toContainHTML("mlx_8bit");
    fireEvent.change(formatSelect, { target: { value: "mlx_4bit" } });
    expect((formatSelect as HTMLSelectElement).value).toBe("mlx_4bit");
  });

  it("renders SSH Remote GPU & Keychain panel, clears private key after save, and probes remote GPU", async () => {
    let hasKey = false;
    let reachable = false;
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["Qwen/Qwen2.5-0.5B-Instruct"],
          colab: {
            client_id: "",
            default_spec: "gpu_t4",
            execution_mode: "ssh_remote",
            byo_account_only: true,
            keep_alive: false,
            allow_gpu_fallback: false,
            local_python: "",
            local_device: "auto",
            connected: false,
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
            oauth_ready: false,
            specs_count: 3,
            ssh_host: {
              host_id: "default",
              hostname: "gpu.example.net",
              port: 2222,
              username: "ubuntu",
              remote_work_dir: "~/dataforge_studio",
              remote_python: "python3",
              host_key_policy: "strict",
              known_hosts_path: "/Users/demo/.ssh/known_hosts",
              connect_timeout_s: 15,
            },
            ssh: {
              configured: true,
              host_id: "default",
              target: "ubuntu@gpu.example.net:2222",
              host_key_policy: "strict",
              has_key: hasKey,
            },
          },
          datasets: [{ manifestArtifactId: "ds-ssh", displayName: "SSH SFT", counts: { accepted: 3 } }],
          counts: { datasets: 1, pairs: 0, vectors: 0, runs: 0 },
          vectors: [],
          runs: [],
        };
      }
      if (command === "studio_colab_specs") return { specs: [], source: "cached_catalog" };
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      if (command === "studio_ssh_configure") {
        return { execution_mode: "ssh_remote", connected: false, default_spec: "gpu_t4" };
      }
      if (command === "secrets_set") {
        hasKey = true;
        return {
          slot: "ssh_key:default",
          present: true,
          backend: "keychain",
          encoded_bytes: 3400,
          windows_compatible: false,
          warning: "Secret payload (3400 encoded bytes) exceeds Windows Credential Manager 2560-byte limit. Use an Ed25519 SSH key.",
        };
      }
      if (command === "studio_ssh_probe") {
        return {
          backend: "ssh_remote",
          configured: true,
          reachable,
          host: {
            host_id: "default",
            hostname: "gpu.example.net",
            port: 2222,
            username: "ubuntu",
            remote_work_dir: "~/dataforge_studio",
            remote_python: "python3",
            host_key_policy: "strict",
            known_hosts_path: "/Users/demo/.ssh/known_hosts",
            connect_timeout_s: 15,
          },
          target: "ubuntu@gpu.example.net:2222",
          key_slot: "ssh_key:default",
          key_present: true,
          key_backend: "keychain",
          remote_os: "Linux",
          python_version: "3.11.8",
          cuda_available: reachable,
          gpu_name: reachable ? "NVIDIA H100" : null,
          gpu_vram_gb: reachable ? 80 : 0,
          disk_free_gb: reachable ? 500 : 0,
          packages: reachable ? { torch: "2.5.1" } : {},
          finetune_ready: reachable,
          steering_ready: reachable,
          probe_error: reachable ? null : "Connection refused",
        };
      }
      return {};
    });

    render(
      <LanguageProvider>
        <ModelStudioPage ready />
      </LanguageProvider>,
    );

    fireEvent.click(await screen.findByRole("button", { name: "Configure SSH GPU" }));
    const sshPanel = await screen.findByTestId("ssh-remote-panel");
    expect(sshPanel).toBeInTheDocument();
    expect(within(sshPanel).getByText("SSH Remote GPU & OS Keychain")).toBeVisible();
    expect(screen.queryByTestId("colab-resource-strip")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Save SSH Host" }));
    await waitFor(() =>
      expect(invokeMock).toHaveBeenCalledWith(
        "studio_ssh_configure",
        expect.objectContaining({
          hostId: "default",
          hostname: "gpu.example.net",
          port: 2222,
          username: "ubuntu",
          setAsDefaultMode: true,
        }),
      ),
    );

    const keyInput = screen.getByTestId("ssh-private-key-input") as HTMLTextAreaElement;
    fireEvent.change(keyInput, { target: { value: "-----BEGIN OPENSSH PRIVATE KEY-----\ntest\n-----END OPENSSH PRIVATE KEY-----" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Key to Keychain" }));

    await waitFor(() =>
      expect(invokeMock).toHaveBeenCalledWith("secrets_set", {
        slot: "ssh_key:default",
        value: "-----BEGIN OPENSSH PRIVATE KEY-----\ntest\n-----END OPENSSH PRIVATE KEY-----",
      }),
    );
    expect(keyInput.value).toBe("");
    expect(await screen.findByText(/Windows Credential Manager 2560-byte limit/i)).toBeInTheDocument();

    const probePanel = await screen.findByTestId("ssh-probe-panel");
    expect(probePanel).toHaveTextContent("Connection refused");
    expect(screen.queryByTestId("colab-resource-strip")).not.toBeInTheDocument();
    reachable = true;
    const probeButton = screen.getByRole("button", { name: "Probe Remote GPU" });
    await waitFor(() => expect(probeButton).toBeEnabled());
    fireEvent.click(probeButton);
    const strip = await screen.findByTestId("colab-resource-strip");
    expect(probePanel).not.toHaveTextContent("Connection refused");
    const gpuSelect = within(strip).getByRole("combobox", { name: "GPU to enable" });
    expect(gpuSelect).toHaveValue("ssh_remote");
    const options = within(gpuSelect).getAllByRole("option");
    expect(options).toHaveLength(1);
    expect(options[0]).toHaveTextContent("SSH · NVIDIA H100 (80 GB)");
  });

  it("populates base model options from Model Library, shows empty guide, and hints GGUF/cloud paths", async () => {
    const baseImpl = invokeMock.getMockImplementation()!;
    let emptyLibrary = true;
    invokeMock.mockImplementation(async (command: string, payload?: unknown) => {
      if (command === "hf_downloads_list") {
        return {
          downloads: [],
          pulled_datasets: [],
          pulled_models: emptyLibrary
            ? []
            : [
                {
                  kind: "model",
                  repo_id: "org/my-model-gguf",
                  revision: "deadbeef1234",
                  local_dir: "/tmp/models/org--my-model-gguf",
                  base_model_path: "/tmp/models/org--my-model-gguf/my-model.Q4_K_M.gguf",
                  total_bytes: 2 * 1024 ** 3,
                  file_count: 1,
                  gguf_origin: {
                    source: "hub",
                    repo_id: "org/my-model-gguf",
                    revision: "deadbeef1234",
                    base_models: ["Qwen/Qwen2.5-3B-Instruct"],
                    file_count: 1,
                    files: [{ filename: "my-model.Q4_K_M.gguf", sha256: "b".repeat(64) }],
                  },
                },
              ],
        };
      }
      if (command === "list_local_models") {
        return {
          models: emptyLibrary
            ? []
            : [
                {
                  source: "workspace",
                  name: "Qwen2.5-1.5B-Instruct",
                  path: "/tmp/models/Qwen2.5-1.5B-Instruct",
                  size_bytes: 3 * 1024 ** 3,
                  format: ".safetensors",
                  quantization: null,
                  runnable_gguf: false,
                },
              ],
          truncated: false,
          registered_paths: [],
        };
      }
      return baseImpl(command, payload);
    });

    const view = render(<LanguageProvider><ModelStudioPage ready /></LanguageProvider>);
    expect(await screen.findByText(/Download or scan local models in Model Library/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Open Model Library" })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /Qwen 3 0\.6B/i })).not.toBeInTheDocument();
    view.unmount();

    emptyLibrary = false;
    render(<LanguageProvider><ModelStudioPage ready /></LanguageProvider>);
    const select = screen.getByRole("combobox", { name: "Open-weight base model" });
    await waitFor(() =>
      expect(within(select).getByRole("option", { name: /Qwen2\.5-1\.5B-Instruct · safetensors/ })).toBeInTheDocument(),
    );
    expect(select).toHaveValue("/tmp/models/Qwen2.5-1.5B-Instruct");
    expect(screen.getByText(/Cloud GPU \(Colab \/ Kaggle\) cannot read a local path/i)).toBeInTheDocument();

    fireEvent.change(select, {
      target: { value: "/tmp/models/org--my-model-gguf/my-model.Q4_K_M.gguf" },
    });
    expect(screen.getByText(/GGUF is a quantized inference format/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Use HF ID: Qwen/Qwen2.5-3B-Instruct" }));
    expect(screen.getByRole("textbox", { name: "Open-weight base model" })).toHaveValue("Qwen/Qwen2.5-3B-Instruct");
  });
});
