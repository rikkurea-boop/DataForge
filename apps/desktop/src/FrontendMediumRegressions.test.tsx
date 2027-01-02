import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { ModelStudioPage, EvalLabPage } from "./StudioPages";
import { VectorInspectorSection } from "./WeightVectorInspector";
import { clearStudioDrafts } from "./studioDrafts";
import { dispatchAgentSync, getToasts, resetWorkbenchBus } from "./workbenchBus";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function overview(id = "a") {
  return {
    pillars: {}, frozen_modules: [], base_models: [],
    colab: {
      connected: false, execution_mode: "notebook_fallback", default_spec: "gpu_t4",
      client_id: `client-${id}`, has_refresh_token: false, expires_at: null, scopes: [],
    },
    datasets: [{ manifestArtifactId: `dataset-${id}`, displayName: `Dataset ${id}`, counts: { accepted: 4 } }],
    counts: { datasets: 1, pairs: 0, vectors: 1, runs: 0 },
    vectors: [{ vector_id: `vec-${id}`, trait: `trait-${id}`, base_model: "Qwen/Qwen2.5-0.5B-Instruct", target_layers: [], top_neurons: [] }],
    runs: [],
  };
}

function account(id: string) {
  return { authenticated: true, username: `account-${id}`, token_masked: "hf_***", token_backend: "keychain", pulled_models: [], pulled_datasets: [] };
}

const preset = {
  baseModel: "Qwen/Qwen2.5-0.5B-Instruct", epochs: "3", loraR: "32",
  learningRate: "0.0003", lisaLayers: "2", runtimeSpec: "gpu_l4",
  executionMode: "local_mlx", vaccineVectorId: "vec-a",
};

const workspaceJob = {
  jobId: "b-workspace-job", state: "RUNNING", stateVersion: 1,
  expectedTaskCount: 1, expectedTaskSetHash: "hash", retryPolicyId: "default",
  counts: { PENDING: 0, RUNNING: 1, SUCCEEDED: 0, RETRYABLE: 0, FAILED: 0, CANCELLED: 0 },
  metrics: {}, tasks: [], tasksTruncated: false, canCancel: false, canResume: false, canRetry: false,
  createdAt: "2026-12-03T00:00:00Z", updatedAt: "2026-12-03T00:00:00Z",
};

describe("frontend medium regressions", () => {
  beforeEach(() => {
    resetWorkbenchBus();
    clearStudioDrafts();
    const store = new Map<string, string>();
    Object.defineProperty(window, "localStorage", { configurable: true, value: {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => store.set(key, String(value)),
      removeItem: (key: string) => store.delete(key),
      clear: () => store.clear(),
      key: (index: number) => [...store.keys()][index] ?? null,
      get length() { return store.size; },
    } });
    window.localStorage.setItem("dataforge.desktop.uiMode", "pro");
    window.sessionStorage.clear();
    window.location.hash = "#/studio";
    invokeMock.mockReset();
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") return overview();
      if (command === "studio_colab_specs") return { specs: [
        { spec_id: "gpu_t4", accelerator_type: "T4", vram_gb: 16 },
        { spec_id: "gpu_l4", accelerator_type: "L4", vram_gb: 24 },
      ] };
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      if (command === "studio_hf_status") return account("a");
      if (command === "studio_finetune_launch") return { run: { run_id: "ft-test", status: "completed" } };
      return {};
    });
  });

  afterEach(() => cleanup());

  it.each([
    { sameNames: false, via: "recent" }, { sameNames: true, via: "recent" },
    { sameNames: true, via: "picker" }, { sameNames: true, via: "agent" },
  ])("isolates valid-to-valid switches via $via, drafts and late responses (same names=$sameNames)", async ({ sameNames, via }) => {
    let current = "a";
    let delayOverview = false;
    const oldOverview = deferred<ReturnType<typeof overview>>();
    const oldAuth = deferred<ReturnType<typeof account>>();
    const oldJobs = deferred<{ jobs: typeof workspaceJob[] }>();
    const oldCheck = deferred<{ state: string; displayName: string; workspaceId: string }>();
    const baseMock = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string, payload?: { id?: string }) => {
      if (command === "initialize_backend") return { state: "connected", diagnostic: null };
      if (command === "health_ping") return { state: "healthy" };
      if (command === "workspace_check") return delayOverview ? oldCheck.promise : { state: "valid", displayName: sameNames ? "shared" : current };
      if (command === "workspace_recent") return { workspaces: ["a", "b"].map((id) => ({
        id, displayName: sameNames ? "shared" : id, active: current === id,
      })) };
      if (command === "workspace_select_recent") {
        current = payload!.id!;
        return { state: "valid", displayName: sameNames ? "shared" : current };
      }
      if (command === "workspace_select") {
        current = current === "a" ? "b" : "a";
        return { state: "valid", displayName: sameNames ? "shared" : current };
      }
      if (command === "job_list_recent") return current === "b" ? { jobs: [workspaceJob] }
        : delayOverview ? oldJobs.promise : { jobs: [] };
      if (command === "studio_overview") return current === "a" && delayOverview ? oldOverview.promise : overview(current);
      if (command === "studio_hf_status") return account(current);
      if (command === "studio_hf_auth") return oldAuth.promise;
      if (command === "plugin_list") return { plugins: [], capabilities: [], developer_mode: false };
      return baseMock(command);
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("tab", { name: "All cells" }));
    await screen.findByRole("option", { name: "Dataset a (4)" });
    fireEvent.change(screen.getByLabelText("Epochs"), { target: { value: "7" } });
    delayOverview = true;
    act(() => dispatchAgentSync({
      opId: "refresh-a", phase: "completed", actor: "test", method: "workspace.check",
      summary: "", refreshScopes: ["studio", "jobs", "workspace"], timestamp: new Date().toISOString(),
    }));
    fireEvent.click(screen.getByRole("button", { name: "Settings" }));
    fireEvent.click(await screen.findByRole("tab", { name: /HF · MCP/ }));
    await screen.findByText("Đã kết nối · @account-a");
    const tokenLabel = "Hugging Face Token";
    fireEvent.change(screen.getByLabelText(tokenLabel), { target: { value: "hf-private-a" } });
    fireEvent.click(screen.getByRole("button", { name: "Xác minh" }));
    expect(invokeMock).toHaveBeenCalledWith("studio_hf_auth", { action: "verify" });
    expect(screen.getByLabelText(tokenLabel)).toHaveValue("hf-private-a");

    async function switchWorkspace(id: string) {
      if (via === "agent") {
        current = id;
        // The next workspace check describes the newly selected workspace.
        delayOverview = false;
        act(() => dispatchAgentSync({
          opId: `switch-${id}`, phase: "completed", actor: "test", method: "live.workspace.open",
          summary: "", refreshScopes: ["workspace"], timestamp: new Date().toISOString(),
        }));
      } else {
        fireEvent.click(screen.getByRole("button", { name: "Switch workspace" }));
        const menu = screen.getByRole("menu", { name: "Recent workspaces" });
        const item = via === "picker"
          ? within(menu).getByRole("menuitem", { name: /Open another folder/ })
          : within(menu).getAllByRole("menuitem").find((button) => !button.classList.contains("active") && button.textContent?.includes(sameNames ? "shared" : id))!;
        fireEvent.click(item);
        if (via === "recent") await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("workspace_select_recent", { id }));
      }
    }
    await switchWorkspace("b");
    await screen.findByText("Đã kết nối · @account-b");
    expect(screen.getByLabelText(tokenLabel)).toHaveValue("");
    await act(async () => oldAuth.resolve(account("stale-a")));
    expect(screen.getByText("Đã kết nối · @account-b")).toBeInTheDocument();
    expect(screen.getByLabelText(tokenLabel)).toHaveValue("");
    expect(screen.queryByText(/account-(a|stale-a)$/)).not.toBeInTheDocument();
    expect(JSON.stringify(getToasts())).not.toContain("stale-a");
    const navigation = screen.getByRole("navigation", { name: "Main navigation" });
    fireEvent.click(within(navigation).getByRole("link", { name: "Data" }));
    const progress = within(await screen.findByTestId("import-jobs-progress"));
    // Job refreshes serialize across workspace switches; the old result is discarded.
    expect(progress.queryByRole("progressbar")).not.toBeInTheDocument();
    await act(async () => oldJobs.resolve({ jobs: [] }));
    await progress.findByRole("progressbar");
    await act(async () => {
      oldOverview.resolve(overview("stale-a"));
      oldCheck.resolve({ state: "valid", displayName: sameNames ? "shared" : "a", workspaceId: "a" });
    });
    expect(progress.getByRole("progressbar")).toBeInTheDocument();
    expect(screen.queryByText(/stale-a/)).not.toBeInTheDocument();
    expect(JSON.stringify(getToasts())).not.toContain("stale-a");
    fireEvent.click(within(navigation).getByRole("link", { name: "Model Studio" }));
    fireEvent.click(await screen.findByRole("tab", { name: "All cells" }));
    await screen.findByRole("option", { name: "Dataset b (4)" });
    expect(screen.getByLabelText("Epochs")).toHaveValue(1);
    expect(screen.queryByRole("option", { name: "Dataset a (4)" })).not.toBeInTheDocument();
    delayOverview = false;
    await switchWorkspace("a");
    await screen.findByRole("option", { name: "Dataset a (4)" });
    expect(screen.getByLabelText("Epochs")).toHaveValue(7);
  });

  it("resets Eval Lab on a same-name identity change and ignores an old overview", async () => {
    const old = deferred<ReturnType<typeof overview>>();
    invokeMock.mockImplementation(async (command: string) => command === "studio_overview" ? old.promise : {});
    const { rerender } = render(<EvalLabPage ready workspace={{ state: "valid", displayName: "shared", workspaceId: "a" }} />);
    invokeMock.mockImplementation(async (command: string) => command === "studio_overview" ? overview("b") : {});
    rerender(<EvalLabPage ready workspace={{ state: "valid", displayName: "shared", workspaceId: "b" }} />);
    fireEvent.click(screen.getByRole("tab", { name: /Weight Surgery/ }));
    await screen.findAllByText(/trait-b/);
    await act(async () => old.resolve(overview("a")));
    expect(screen.queryByText(/trait-a/)).not.toBeInTheDocument();
    expect(screen.getAllByText(/trait-b/).length).toBeGreaterThan(0);
  });

  it.each(["rejected", "mismatched"])("removes vector A's editing controls when B inspection is %s", async (outcome) => {
    const inspection = {
      vector_id: "a", trait: "A", base_model: "model", target_layers: [], layer_fraction: 0.6,
      vector_path: "a.json", has_dense_vector: true, status: "dense_loaded", vector_dim: 2,
      l2_norm: 1, mean: 0, std: 1, min_val: -1, max_val: 1, abs_max: 1,
      top_neurons: [], histogram: [], magnitude_profile: [],
    };
    const failed = deferred<typeof inspection>();
    invokeMock.mockImplementation(async (command: string, payload?: { vectorId: string }) => {
      if (command === "studio_vector_inspect") return payload?.vectorId === "a" ? inspection : failed.promise;
      return {};
    });
    const props = { onOverviewChanged: vi.fn(), onVectorCreated: vi.fn() };
    const { rerender } = render(<VectorInspectorSection selectedVectorId="a" {...props} />);
    const oldSave = await screen.findByRole("button", { name: "Save Edited Vector" });
    fireEvent.change(screen.getByLabelText(/Vector scale/), { target: { value: "2" } });
    rerender(<VectorInspectorSection selectedVectorId="b" {...props} />);
    expect(screen.queryByRole("button", { name: "Save Edited Vector" })).not.toBeInTheDocument();
    await act(async () => {
      if (outcome === "rejected") failed.reject(new Error("B inspection failed"));
      else failed.resolve(inspection);
    });
    expect(screen.queryByLabelText(/Vector scale/)).not.toBeInTheDocument();
    fireEvent.click(oldSave);
    expect(invokeMock.mock.calls.some(([command]) => command === "studio_vector_edit")).toBe(false);
  });

  async function importPreset(value: unknown) {
    fireEvent.click(screen.getByRole("button", { name: "Import JSON" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Import JSON" }), { target: { value: JSON.stringify(value) } });
    fireEvent.click(screen.getByRole("button", { name: "Apply preset" }));
  }

  it("round-trips every exported preset field into the fine-tune launch payload", async () => {
    const { container } = render(<ModelStudioPage ready />);
    await screen.findByRole("option", { name: "Dataset a (4)" });
    fireEvent.click(screen.getByRole("button", { name: "Show code" }));
    await importPreset(preset);
    const exported = JSON.parse(container.querySelector("pre.colab-code-preview")!.textContent!);
    expect(exported).toEqual(preset);
    await importPreset({ ...preset, executionMode: "notebook_fallback", vaccineVectorId: "", epochs: "1" });
    await importPreset(exported);
    fireEvent.click(screen.getByRole("button", { name: "Launch Unsloth Fine-Tune" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_finetune_launch", {
      ...preset, manifestArtifactId: "dataset-a",
    }));
  });

  it("clears a prior vaccine when importing an exported preset without that optional field", async () => {
    render(<ModelStudioPage ready />);
    await screen.findByRole("option", { name: "Dataset a (4)" });
    fireEvent.click(screen.getByRole("button", { name: "Show code" }));
    await importPreset(preset);
    const { vaccineVectorId: _vaccine, ...withoutVaccine } = preset;
    await importPreset(withoutVaccine);
    expect(screen.getByLabelText("Preventative steering vaccine (optional)")).toHaveValue("");
  });

  it.each([
    { baseModel: "" }, { epochs: -1 }, { loraR: {} }, { loraR: 1.5 },
    { learningRate: "Infinity" }, { lisaLayers: -1 }, { runtimeSpec: 10 },
    { executionMode: "invalid" }, { vaccineVectorId: {} },
  ])("rejects invalid preset fields atomically: %j", async (invalid) => {
    render(<ModelStudioPage ready />);
    await screen.findByRole("option", { name: "Dataset a (4)" });
    fireEvent.click(screen.getByRole("button", { name: "Show code" }));
    await importPreset({ ...preset, ...invalid });
    expect(screen.getByText("Invalid JSON preset format")).toBeInTheDocument();
    expect(screen.getByLabelText("Epochs")).toHaveValue(1);
    expect(screen.getByLabelText("Preventative steering vaccine (optional)")).toHaveValue("");
  });
});
