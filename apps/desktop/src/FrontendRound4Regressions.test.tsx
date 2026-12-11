import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ModelStudioPage, EvalLabPage } from "./StudioPages";
import { DatasetsPage, ReviewPage } from "./DatasetReviewPages";
import { SearchPage, ExportPage } from "./D5Pages";
import { PaneErrorBoundary } from "./ErrorBoundary";
import { WeightInspectorSection } from "./WeightVectorInspector";
import { RunLiveTelemetryPanel } from "./ColabLiveView";
import { LanguageProvider, useI18n } from "./i18n";
import { clearStudioDrafts, loadStudioDraft, loadEvalDraft, saveEvalDraft } from "./studioDrafts";
import { resetWorkbenchBus } from "./workbenchBus";
import type { StudioRun } from "./desktopIpc";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

function deferred<T = unknown>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function overview(active = false) {
  return {
    pillars: {}, frozen_modules: [], base_models: [],
    colab: {
      connected: true, execution_mode: "colab_api", default_spec: "gpu_t4",
      client_id: "client", has_refresh_token: true, expires_at: null, scopes: [],
      active_runtime: { active, runtime_name: "runtime-1", idle_timeout_minutes: 0 },
    },
    datasets: [{ manifestArtifactId: "dataset", displayName: "Dataset", counts: { accepted: 1 } }],
    vectors: [], counts: { datasets: 1, pairs: 0, vectors: 0, runs: active ? 1 : 0 },
    runs: active ? [{
      run_id: "run-1", kind: "finetune", error: null, status: "running_training", base_model: "model",
      runtime_spec: "gpu_t4", execution_mode: "colab_api", config_summary: {}, artifacts: {}, events: [],
      created_at: "2026-12-03T00:00:00Z", updated_at: "2026-12-03T00:00:00Z",
    }] : [],
  };
}

function review(id: string) {
  return {
    reviewId: id, candidateId: `candidate-${id}`, qaResultId: `qa-${id}`,
    qaStatus: "SUSPICIOUS", mode: "source_only", sourcePreview: `Preview ${id}`,
    state: "OPEN", version: 1, updatedAt: "2026-12-03T00:00:00Z",
    candidate: { mode: "source_only", inputPreview: `Source ${id}`, editableInput: `Source ${id}`, editAvailable: true, targetPreview: null, targetIsNull: true, lineage: {} },
    qa: { status: "SUSPICIOUS", qaResultId: `qa-${id}`, policyId: "policy", findings: [] },
    decision: null, replacement: null, events: [], provenance: { candidateArtifactId: `candidate-${id}` },
  };
}


function LanguageSwitch() {
  const { language, setLanguage } = useI18n();
  return <button onClick={() => setLanguage(language === "en" ? "vi" : "en")}>Switch language</button>;
}
const dataset = (id: string) => ({ manifestArtifactId: id, displayName: id, manifestContentHash: id, verificationState: "VALID", counts: { accepted: 1 } });

function selectionOverview() {
  const base = overview(true);
  return { ...base, datasets: [dataset("a"), dataset("b")],
    runs: ["a", "b"].map((id) => ({ ...base.runs[0], run_id: id, status: "completed", artifacts: { adapter_zip_path: `${id}.zip` } })),
    vectors: ["a", "b"].map((id) => ({ vector_id: id, trait: id, base_model: "model", target_layers: [], layer_fraction: 0.6 })),
  };
}

describe("Round 4 frontend regressions", () => {
  beforeEach(() => {
    resetWorkbenchBus();
    clearStudioDrafts();
    window.sessionStorage.clear();
    const storage = new Map<string, string>();
    Object.defineProperty(window, "localStorage", { configurable: true, value: {
      getItem: (key: string) => storage.get(key) ?? null,
      setItem: (key: string, value: string) => storage.set(key, value),
      removeItem: (key: string) => storage.delete(key),
    } });
    window.location.hash = "#/studio";
    invokeMock.mockReset();
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") return overview();
      if (command === "studio_colab_specs") return { specs: [] };
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      return {};
    });
  });
  afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.useRealTimers(); });

  it.each([false, true])("attempts to cancel every active run before GPU OFF, including a failed cancellation (%s)", async (fail) => {
    const base = overview(true);
    const runs = ["queued", "launched", "running_training", "completed"].map((status, i) => ({ ...base.runs[0], run_id: `run-${i}`, status }));
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string, payload?: { runId?: string }) => {
      if (command === "studio_overview") return { ...base, runs };
      if (command === "studio_run_cancel" && fail && payload?.runId === "run-0") throw new Error("cancel failed");
      return fallback(command);
    });
    render(<ModelStudioPage ready />);
    await screen.findByRole("option", { name: "Dataset (1)" });
    fireEvent.click(screen.getByTestId("gpu-power-toggle"));
    await waitFor(() => expect(invokeMock.mock.calls.filter(([c]) => c === "studio_run_cancel")).toHaveLength(3));
    expect(invokeMock.mock.calls.filter(([c]) => c === "studio_run_cancel").map(([, p]) => p.runId)).toEqual(["run-0", "run-1", "run-2"]);
    if (fail) {
      await screen.findByRole("alert");
      expect(invokeMock.mock.calls.some(([c]) => c === "studio_colab_configure")).toBe(false);
    } else {
      await screen.findByTestId("gpu-off-indicator");
      const launch = screen.getByRole("button", { name: "Launch Unsloth Fine-Tune" });
      expect(launch).toBeDisabled();
      fireEvent.click(launch);
      expect(invokeMock.mock.calls.some(([c]) => c === "studio_finetune_launch")).toBe(false);
    }
  });

  it("updates local mode and device after OFF config succeeds", async () => {
    const config = deferred();
    const probe = deferred();
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        const base = overview();
        return {
          ...base,
          colab: { ...base.colab, connected: false, execution_mode: "local_mlx", local_device: "mps" },
        };
      }
      if (command === "studio_local_probe") return probe.promise;
      if (command === "studio_colab_configure") return config.promise;
      return fallback(command);
    });
    render(<ModelStudioPage ready />);
    await screen.findByRole("option", { name: "Dataset (1)" });
    fireEvent.click(screen.getByRole("tab", { name: "Fine-Tune" }));
    const localCompute = screen.getByRole("tabpanel", { name: "Fine-Tune Local" });
    fireEvent.click(within(localCompute).getByRole("button", { name: "Probe Local Hardware" }));
    expect(screen.queryByTestId("colab-resource-strip")).not.toBeInTheDocument();
    await act(async () => probe.resolve({
      accelerator: "mps", mps_available: true, mlx_ready: true, system_ram_gb: 16, disk_free_gb: 90,
      cuda_vram_gb: 0, tier_recommendations: [],
    }));
    const resource = within(await screen.findByTestId("colab-resource-strip"));
    const targets = within(resource.getByRole("combobox", { name: "GPU to enable" })).getAllByRole("option");
    expect(targets.map((option) => option.getAttribute("value"))).toEqual(["local:mps", "local_mlx:mlx"]);
    fireEvent.click(resource.getByTestId("gpu-power-toggle"));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_colab_configure",
      expect.objectContaining({ executionMode: "local", localDevice: "cpu" })));
    expect(screen.getByLabelText("Execution mode")).toHaveValue("local_mlx");
    expect(resource.queryByTestId("gpu-off-indicator")).not.toBeInTheDocument();
    await act(async () => config.resolve({}));
    await resource.findByTestId("gpu-off-indicator");
    expect(screen.getByLabelText("Execution mode")).toHaveValue("local");
    expect(screen.getByLabelText("Local accelerator")).toHaveValue("cpu");
  });

  it("keeps SSH GPU power on the SSH backend", async () => {
    const probe = deferred();
    const target = "root@gpu.example";
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") {
        const base = overview(true);
        return {
          ...base,
          colab: {
            ...base.colab, execution_mode: "ssh_remote",
            ssh_host: { hostname: "gpu.example" },
            ssh: { configured: true, has_key: true, host_id: "default", target, host_key_policy: "strict" },
          },
        };
      }
      if (command === "studio_ssh_probe") return probe.promise;
      return fallback(command);
    });
    render(<ModelStudioPage ready />);
    await screen.findByRole("option", { name: "Dataset (1)" });
    expect(screen.queryByTestId("colab-resource-strip")).not.toBeInTheDocument();
    await act(async () => probe.resolve({ reachable: true, target, gpu_name: "NVIDIA H100", gpu_vram_gb: 80 }));
    const resource = within(await screen.findByTestId("colab-resource-strip"));
    const targets = within(resource.getByRole("combobox", { name: "GPU to enable" })).getAllByRole("option");
    expect(targets).toHaveLength(1);
    expect(targets[0]).toHaveValue("ssh_remote");
    fireEvent.click(resource.getByTestId("gpu-power-toggle"));
    const off = await resource.findByTestId("gpu-off-indicator");
    const powerOn = within(off).getByTestId("gpu-power-toggle");
    await waitFor(() => expect(powerOn).toBeEnabled());
    fireEvent.click(powerOn);
    await waitFor(() => expect(resource.queryByTestId("gpu-off-indicator")).not.toBeInTheDocument());
    const configs = invokeMock.mock.calls.filter(([c]) => c === "studio_colab_configure");
    expect(configs).toHaveLength(2);
    expect(configs.every(([, p]) => p.executionMode === "ssh_remote")).toBe(true);
    expect(invokeMock.mock.calls.some(([c]) => c === "studio_colab_disconnect")).toBe(false);
  });

  it("requires saving edited SSH settings before probe and ignores stale probe results", async () => {
    const probe = deferred();
    let hostname = "old.example";
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string, payload?: { hostname: string }) => {
      if (command === "studio_overview") { const base = overview(); return { ...base, colab: { ...base.colab, execution_mode: "ssh_remote", ssh_host: { hostname } } }; }
      if (command === "studio_ssh_configure") { hostname = payload!.hostname; return {}; }
      if (command === "studio_ssh_probe") return probe.promise;
      return fallback(command);
    });
    render(<ModelStudioPage ready />);
    fireEvent.click(screen.getByRole("tab", { name: "Fine-Tune" }));
    fireEvent.click(await screen.findByRole("button", { name: "Configure SSH GPU" }));
    const ssh = within(screen.getByTestId("ssh-remote-panel"));
    const host = ssh.getByLabelText("Hostname or IP");
    const button = ssh.getByRole("button", { name: "Probe Remote GPU" });
    fireEvent.change(host, { target: { value: "new.example" } });
    expect(button).toBeDisabled();
    fireEvent.click(button);
    expect(invokeMock.mock.calls.some(([c]) => c === "studio_ssh_probe")).toBe(false);
    fireEvent.click(ssh.getByRole("button", { name: "Save SSH Host" }));
    await waitFor(() => expect(button).toBeEnabled());
    expect(invokeMock).toHaveBeenCalledWith("studio_ssh_configure", expect.objectContaining({ hostname: "new.example" }));
    fireEvent.click(button);
    expect(invokeMock).toHaveBeenCalledWith("studio_ssh_probe", { hostId: "default" });
    fireEvent.change(host, { target: { value: "another.example" } });
    await act(async () => probe.resolve({ target: "old-probe", reachable: true }));
    expect(screen.queryByTestId("ssh-probe-panel")).not.toBeInTheDocument();
    expect(button).toBeDisabled();
  });

  it("restores Studio dataset and Eval run/vector selections after unmount", async () => {
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string) => command === "studio_overview" ? selectionOverview() : fallback(command));
    let view = render(<ModelStudioPage ready />);
    await screen.findByRole("option", { name: "b (1)" });
    fireEvent.change(screen.getByLabelText("Verified dataset"), { target: { value: "b" } });
    expect(loadStudioDraft("__default__").manifestId).toBe("b");
    view.unmount();
    view = render(<ModelStudioPage ready />);
    await screen.findByRole("option", { name: "b (1)" });
    expect(screen.getByLabelText("Verified dataset")).toHaveValue("b");
    view.unmount();
    saveEvalDraft("__default__", { selectedRunId: "b", selectedVectorId: "b", exportRunId: "b", exportVectorId: "b", streamVectorId: "b", activeCell: "all" });
    view = render(<EvalLabPage ready />);
    await waitFor(() => expect(screen.getByLabelText("Adapter run to inspect")).toHaveValue("b"));
    const selections = ["Select trained LoRA adapter", "Steering vector", "LoRA adapter run (optional)", "Steering vector to bake (optional)", "Surgery steering vector"];
    for (const label of selections) {
      expect(screen.getByLabelText(label)).toHaveValue("b");
      fireEvent.change(screen.getByLabelText(label), { target: { value: "a" } });
    }
    expect(loadEvalDraft("__default__")).toMatchObject({ selectedRunId: "a", selectedVectorId: "a", exportRunId: "a", exportVectorId: "a", streamVectorId: "a" });
    view.unmount();
    render(<EvalLabPage ready />);
    await waitFor(() => {
      for (const label of selections) expect(screen.getByLabelText(label)).toHaveValue("a");
    });
  });

  it("fetches linked manifests outside the first listing page and exposes listing pagination", async () => {
    window.location.hash = "#/datasets?dataset=outside";
    invokeMock.mockImplementation(async (command: string, payload?: { cursor?: string; manifestArtifactId?: string }) => {
      if (command === "dataset_list") return { datasets: [dataset(payload?.cursor ? "page-two" : "page-one")], nextCursor: payload?.cursor ? null : "next" };
      if (command === "dataset_get") return { ...dataset("outside"), provenance: [], splitCounts: {}, manifestSchema: "schema" };
      if (command === "dataset_page") return { rows: [], totalCount: 0, startOrdinal: 0, split: "train" };
      return {};
    });
    render(<DatasetsPage ready />);
    await screen.findByRole("heading", { name: "outside" });
    expect(invokeMock).toHaveBeenCalledWith("dataset_get", { manifestArtifactId: "outside" });
    const nav = screen.getByRole("group", { name: "Datasets" });
    fireEvent.click(within(nav).getByRole("button", { name: "Next" }));
    await screen.findByRole("button", { name: /page-two/ });
    fireEvent.click(within(nav).getByRole("button", { name: "Previous" }));
    await screen.findByRole("button", { name: /page-one/ });
  });

  it("preserves unsaved Review edits on language changes", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "review_list") return { items: [review("a")] };
      if (command === "review_get") return review("a");
      return {};
    });
    render(<LanguageProvider><LanguageSwitch /><ReviewPage ready /></LanguageProvider>);
    await screen.findByText("Source a");
    fireEvent.click(screen.getByRole("button", { name: "Edit and run quality checks" }));
    const editor = screen.getByRole("textbox");
    fireEvent.change(editor, { target: { value: "Unsaved work" } });
    const calls = invokeMock.mock.calls.length;
    fireEvent.click(screen.getByRole("button", { name: "Switch language" }));
    await act(async () => {});
    expect(screen.getByRole("textbox")).toHaveValue("Unsaved work");
    expect(invokeMock.mock.calls).toHaveLength(calls);
  });

  it.each([{ name: "Search", Page: SearchPage }, { name: "Export", Page: ExportPage }])("preserves dataset page and selection across language changes: $name", async ({ Page }) => {
    invokeMock.mockImplementation(async (command: string, payload?: { cursor?: string }) => {
      if (command === "dataset_list") return { datasets: [dataset(payload?.cursor ? "second" : "first")], nextCursor: payload?.cursor ? null : "next" };
      if (command === "export_prepare") return { dataset: {}, formats: [], warnings: [], splitCounts: {} };
      return {};
    });
    render(<LanguageProvider><LanguageSwitch /><Page ready /></LanguageProvider>);
    await waitFor(() => expect(screen.getByRole("button", { name: "More datasets" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "More datasets" }));
    await screen.findByText(/second/);
    await act(async () => {});
    const calls = invokeMock.mock.calls.length;
    fireEvent.click(screen.getByRole("button", { name: "Switch language" }));
    await act(async () => {});
    expect(screen.getAllByText(/second/).length).toBeGreaterThan(0);
    expect(invokeMock.mock.calls).toHaveLength(calls);
  });

  it.each(["selector", "path", "pending"])("invalidates weight inspection and edits after source changes: %s", async (change) => {
    const inspection = {
      run_id: "a", source_path: "a.zip", tensor_file: "adapter.safetensors", file_bytes: 100,
      architecture_summary: "Decoder", total_tensors: 1, total_params: 4, dtype_counts: {}, metadata: {},
      submodules: ["q_proj"], tensors: [], adapter_config: { r: 1, lora_alpha: 1 },
      layers: [{ layer_key: "L0", block_group: "decoder", layer_index: 0, total_params: 4, l2_norm: 1, effective_norm: 1,
        submodules: { q_proj: { l2_norm: 1, effective_norm: 1, rms: 1, params: 4, rank: 1 } } }],
    };
    const pending = deferred();
    invokeMock.mockImplementation(async (command: string) => command === "studio_weights_inspect" ? change === "pending" ? pending.promise : inspection : {});
    const props = { runs: selectionOverview().runs as StudioRun[], selectedAdapterRunId: "a", onOverviewChanged: vi.fn() };
    const { rerender } = render(<WeightInspectorSection {...props} />);
    fireEvent.click(screen.getByRole("button", { name: "Inspect Weights" }));
    if (change === "pending") {
      rerender(<WeightInspectorSection {...props} selectedAdapterRunId="b" />);
      await act(async () => pending.resolve(inspection));
    } else {
      await screen.findByRole("button", { name: "Save Edited Adapter" });
      fireEvent.change(screen.getByLabelText(/Global scale/), { target: { value: "2" } });
      if (change === "path") fireEvent.change(screen.getByLabelText("Or local .safetensors / .zip path"), { target: { value: "other.zip" } });
      else fireEvent.change(screen.getByLabelText("Adapter run to inspect"), { target: { value: "b" } });
    }
    expect(screen.queryByRole("button", { name: "Save Edited Adapter" })).not.toBeInTheDocument();
    expect(screen.queryByText("Decoder")).not.toBeInTheDocument();
    expect(invokeMock.mock.calls.some(([c]) => c === "studio_weights_edit")).toBe(false);
  });

  it.each(["launched", "LAUNCHED", "running", "RUNNING"])("shows telemetry for active status %s", (status) => {
    render(<RunLiveTelemetryPanel run={{ ...overview(true).runs[0], status } as StudioRun} />);
    expect(screen.getByTestId("run-live-panel-run-1")).toBeInTheDocument();
  });

  it.each([false, true])("reports clipboard success only after writeText resolves, rejected=%s", async (reject) => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const copy = deferred<void>();
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText: vi.fn(() => copy.promise) } });
    function Crash(): never { throw new Error("test crash"); }
    render(<PaneErrorBoundary scope="pane" resetKey="test"><Crash /></PaneErrorBoundary>);
    fireEvent.click(screen.getByRole("button", { name: "Copy error details" }));
    expect(screen.queryByRole("button", { name: "Copied" })).not.toBeInTheDocument();
    await act(async () => { if (reject) copy.reject(new Error("denied")); else copy.resolve(); });
    expect(screen.queryByRole("button", { name: "Copied" }) !== null).toBe(!reject);
  });
});
