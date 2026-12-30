import { useState } from "react";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { ReviewPage } from "./DatasetReviewPages";
import { ExportPage, SearchPage } from "./D5Pages";
import { WeightInspectorSection } from "./WeightVectorInspector";
import { BottomPanel, CommandPalette, ToastViewport } from "./WorkbenchOverlays";
import { ModelStudioPage } from "./StudioPages";
import { ResourceMonitorStrip, RunLiveTelemetryPanel } from "./ColabLiveView";
import { AppErrorBoundary } from "./ErrorBoundary";
import { LanguageProvider, translationCatalogs, useI18n } from "./i18n";
import { appendOutput, getToasts, notifyAgentPageSubscribers, resetWorkbenchBus } from "./workbenchBus";
import { clearStudioDrafts } from "./studioDrafts";
import type { JobDetail, StudioRun } from "./desktopIpc";

const { invokeMock, listenMock } = vi.hoisted(() => ({ invokeMock: vi.fn(), listenMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));
vi.mock("@tauri-apps/api/event", () => ({ listen: listenMock }));

function deferred<T = unknown>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
const dataset = (id: string) => ({ manifestArtifactId: id, manifestContentHash: `hash-${id}`, displayName: id,
  verificationState: "VALID", counts: { accepted: 1 }, splitCounts: { train: 1, validation: 0, test: 0 } });
const datasetPage = (id: string, nextCursor = "") => ({ datasets: [dataset(id)], nextCursor, end: !nextCursor, limit: 20 });
const review = (id: string, version = 1) => ({
  reviewId: id, candidateId: id, qaResultId: id, qaStatus: "SUSPICIOUS", mode: "source_only", sourcePreview: `Preview ${id}`,
  state: "OPEN", version, updatedAt: "2026-12-04T00:00:00Z",
  candidate: { inputPreview: `Source ${id}`, editableInput: `Source ${id}`, editAvailable: true, targetPreview: null, targetIsNull: true },
  qa: { status: "SUSPICIOUS", findings: [] }, decision: null, events: [], provenance: { candidateArtifactId: id },
  replacement: { inputPreview: `Replacement ${id}`, reqa: { status: "ACCEPT" } },
});
const reviewPage = (id: string, nextCursor = "") => ({ items: [review(id)], nextCursor, end: !nextCursor, limit: 20 });
const run = (id = "a", status = "completed"): StudioRun => ({
  run_id: id, kind: "finetune", status, base_model: "model", artifacts: { adapter_zip_path: `${id}.zip` },
  events: [{ stage: "training", step: 1 }], execution_mode: "local", config_summary: {}, runtime_spec: "gpu_t4",
  created_at: "2026-12-04T00:00:00Z", updated_at: "2026-12-04T00:00:00Z", error: null,
});
const overview = () => ({
  pillars: {}, frozen_modules: [], base_models: [], datasets: [dataset("a")], vectors: [], runs: [],
  counts: { datasets: 1, vectors: 0, pairs: 0, runs: 0 },
  colab: { connected: false, execution_mode: "local", default_spec: "gpu_t4", active_runtime: { active: false }, scopes: [] },
});
function LanguageSwitch() {
  const { language, setLanguage } = useI18n();
  return <button onClick={() => setLanguage(language === "en" ? "vi" : "en")}>Switch language</button>;
}
function refresh(scopes: string[]) {
  notifyAgentPageSubscribers({ opId: "refresh", phase: "completed", actor: "test", method: "test", summary: "refresh", timestamp: "now", refreshScopes: scopes });
}
const panelProps = { open: true, workspaceReady: true, jobs: [], onSelectTab: vi.fn(), onClose: vi.fn(),
  onResizeStart: vi.fn(), onResetHeight: vi.fn(), onAdjustHeight: vi.fn(), onNavigate: vi.fn(), onChangeJob: vi.fn() };

beforeEach(() => {
  resetWorkbenchBus(); clearStudioDrafts(); window.sessionStorage.clear();
  const storage = new Map<string, string>();
  Object.defineProperty(window, "localStorage", { configurable: true, value: {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, String(value)),
    removeItem: (key: string) => storage.delete(key),
  } });
  window.localStorage.setItem("dataforge.desktop.uiMode", "pro");
  window.location.hash = "#/review";
  invokeMock.mockReset(); listenMock.mockReset(); listenMock.mockResolvedValue(vi.fn());
  invokeMock.mockImplementation(async (command: string, payload?: Record<string, string>) => {
    if (command === "initialize_backend") return { state: "connected", diagnostic: null };
    if (command === "health_ping") return { state: "healthy" };
    if (command === "workspace_check") return { state: "valid", workspaceId: "ws", displayName: "workspace" };
    if (command === "workspace_recent") return { workspaces: [] };
    if (command === "job_list_recent") return { jobs: [] };
    if (command === "dataset_list") return datasetPage("a");
    if (command === "dataset_search_names") return { datasets: [], nextCursor: "" };
    if (command === "review_list") return { ...reviewPage("a"), items: [review("a"), review("b")] };
    if (command === "review_get") return review(payload!.reviewId);
    if (command === "review_accept" || command === "review_reject" || command === "review_edit") return { ...review(payload!.reviewId), state: "DECIDED" };
    if (command === "studio_overview") return overview();
    if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
    if (command === "studio_colab_specs") return { specs: [] };
    if (command === "studio_runs_list") return { runs: [] };
    if (command === "plugin_list") return { plugins: [], capabilities: [] };
    return {};
  });
});
afterEach(() => {
  cleanup(); resetWorkbenchBus(); vi.restoreAllMocks(); vi.useRealTimers();
  Reflect.deleteProperty(window, "__TAURI_INTERNALS__");
});

describe("Team 2B review bindings and pagination", () => {
  it.each(["Accept", "Reject", "Edit and run quality checks"])("clears %s confirmation when a hash link selects another item", async (action) => {
    render(<ReviewPage ready />);
    await screen.findByText("Source a");
    fireEvent.click(screen.getByRole("button", { name: action }));
    expect(screen.getByRole("button", { name: "Confirm" })).toBeInTheDocument();
    act(() => { window.location.hash = "#/review?item=b"; window.dispatchEvent(new HashChangeEvent("hashchange")); });
    await screen.findByText("Source b");
    expect(screen.queryByRole("button", { name: "Confirm" })).not.toBeInTheDocument();
    expect(invokeMock.mock.calls.some(([c]) => ["review_accept", "review_reject", "review_edit"].includes(c))).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: "Accept" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("review_accept", { reviewId: "b", expectedVersion: "1" }));
  });

  it("requires a fresh confirmation after the selected item's version changes", async () => {
    let version = 1;
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((c, p) => c === "review_get" ? Promise.resolve(review(p.reviewId, version)) : fallback(c, p));
    render(<ReviewPage ready />);
    await screen.findByText("Source a");
    fireEvent.click(screen.getByRole("button", { name: "Accept" }));
    version = 2;
    fireEvent.click(screen.getByRole("button", { name: "Refresh replacement" }));
    await waitFor(() => expect(screen.queryByRole("button", { name: "Confirm" })).not.toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Accept" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("review_accept", { reviewId: "a", expectedVersion: "2" }));
  });

  it("ignores a manual detail refresh after selection changes, including A to B to A", async () => {
    const stale = deferred(); let callsA = 0;
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((c, p) => {
      if (c === "review_get" && p.reviewId === "a" && ++callsA === 2) return stale.promise;
      return fallback(c, p);
    });
    render(<ReviewPage ready />);
    await screen.findByText("Source a");
    fireEvent.click(screen.getByRole("button", { name: "Refresh replacement" }));
    fireEvent.click(screen.getByRole("button", { name: /Preview b/ }));
    await screen.findByText("Source b");
    await act(async () => stale.resolve({ ...review("a"), candidate: { ...review("a").candidate, inputPreview: "Stale source" } }));
    expect(screen.getByText("Source b")).toBeInTheDocument();
    expect(screen.queryByText("Stale source")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Preview a/ }));
    await screen.findByText("Source a");
  });

  it("ignores older refreshes of the same item", async () => {
    const stale = deferred(); let calls = 0;
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((c, p) => c === "review_get" && ++calls === 2 ? stale.promise : fallback(c, p));
    render(<ReviewPage ready />);
    await screen.findByText("Source a");
    fireEvent.click(screen.getByRole("button", { name: "Refresh replacement" }));
    fireEvent.click(screen.getByRole("button", { name: "Refresh replacement" }));
    await act(async () => {});
    await act(async () => stale.resolve({ ...review("a"), candidate: { ...review("a").candidate, inputPreview: "Stale source" } }));
    expect(screen.getByText("Source a")).toBeInTheDocument();
    expect(screen.queryByText("Stale source")).not.toBeInTheDocument();
  });

  it("fetches directly linked details outside the first page and navigates opaque cursors", async () => {
    window.location.hash = "#/review?item=outside";
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((c, p) => c === "review_list" ? Promise.resolve(reviewPage(p.cursor ? "b" : "a", p.cursor ? "" : "next-token")) : fallback(c, p));
    render(<ReviewPage ready />);
    await screen.findByText("Source outside");
    expect(invokeMock).toHaveBeenCalledWith("review_get", { reviewId: "outside" });
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    await screen.findByText("Preview b");
    expect(invokeMock).toHaveBeenCalledWith("review_list", { stateFilter: "OPEN", limit: "20", cursor: "next-token" });
    fireEvent.click(screen.getByRole("button", { name: "Previous" }));
    await screen.findByText("Preview a");
    expect(screen.getByRole("button", { name: "Previous" })).toBeDisabled();
  });
});

describe("Team 2B dataset and search races", () => {
  it.each([{ Page: SearchPage, name: "Search" }, { Page: ExportPage, name: "Export" }])("only publishes the latest dataset load ($name)", async ({ Page }) => {
    const old = deferred(); let calls = 0;
    const selector = Page === SearchPage ? "option" : ".d5-export-dataset strong";
    const suffix = Page === SearchPage ? " · Verified" : "";
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((c, p) => c === "dataset_list" ? ++calls === 1 ? old.promise : Promise.resolve(datasetPage("new")) : fallback(c, p));
    render(<Page ready />);
    act(() => refresh(["datasets"]));
    await screen.findByText(`new${suffix}`, { selector });
    await act(async () => old.resolve(datasetPage("old")));
    expect(screen.getByText(`new${suffix}`, { selector })).toBeInTheDocument();
    expect(screen.queryByText(`old${suffix}`, { selector })).not.toBeInTheDocument();
  });

  it("changes pagination history only after successful navigation", async () => {
    const firstPage = deferred<ReturnType<typeof datasetPage>>();
    let fail = true;
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((c, p) => {
      if (c === "dataset_list") {
        if (!p.cursor) return firstPage.promise;
        if (fail) return Promise.reject(new Error("failed page"));
        return Promise.resolve(datasetPage("b"));
      }
      return fallback(c, p);
    });
    render(<SearchPage ready />);
    const more = screen.getByRole("button", { name: "More datasets" });
    const previous = screen.getByRole("button", { name: "Previous datasets" });
    expect(screen.getByRole("option", { name: "No processed datasets are available yet." })).toBeInTheDocument();
    expect(more).toBeDisabled();
    await act(async () => firstPage.resolve(datasetPage("a", "next")));
    await screen.findByRole("option", { name: "a · Verified" });
    await waitFor(() => expect(more).toBeEnabled());
    fireEvent.click(more);
    await screen.findByRole("alert");
    expect(invokeMock).toHaveBeenCalledWith("dataset_list", { limit: "20", cursor: "next" });
    expect(previous).toBeDisabled();
    expect(screen.getByRole("option", { name: "a · Verified" })).toBeInTheDocument();
    fail = false;
    await waitFor(() => expect(more).toBeEnabled());
    fireEvent.click(more);
    await screen.findByRole("option", { name: "b · Verified" });
    expect(previous).toBeEnabled();
    expect(more).toBeDisabled();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    invokeMock.mockImplementation((c, p) => c === "dataset_list" ? Promise.reject(new Error("failed back")) : fallback(c, p));
    fireEvent.click(previous);
    await screen.findByRole("alert");
    expect(invokeMock).toHaveBeenLastCalledWith("dataset_list", { limit: "20", cursor: "" });
    expect(previous).toBeEnabled();
    expect(screen.getByRole("option", { name: "b · Verified" })).toBeInTheDocument();
    invokeMock.mockImplementation((c, p) => c === "dataset_list" && p.cursor === ""
      ? Promise.resolve(datasetPage("a", "next"))
      : fallback(c, p));
    fireEvent.click(previous);
    await screen.findByRole("option", { name: "a · Verified" });
    expect(invokeMock).toHaveBeenLastCalledWith("dataset_list", { limit: "20", cursor: "" });
    expect(previous).toBeDisabled();
    expect(more).toBeEnabled();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("preserves an in-flight search across language and dataset object refreshes", async () => {
    const result = deferred();
    const refreshed = deferred<ReturnType<typeof datasetPage>>();
    let datasetLoads = 0;
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((c, p) => {
      if (c === "search_query") return result.promise;
      if (c === "dataset_list" && ++datasetLoads === 2) return refreshed.promise;
      return fallback(c, p);
    });
    render(<LanguageProvider><LanguageSwitch /><SearchPage ready /></LanguageProvider>);
    await screen.findByRole("option", { name: "a · Verified" });
    vi.useFakeTimers();
    const viLabels = translationCatalogs().vi;
    fireEvent.change(screen.getByLabelText("Words to find"), { target: { value: "alpha" } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));
    expect(screen.getByRole("button", { name: "Searching…" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Switch language" }));
    act(() => refresh(["datasets"]));
    expect(datasetLoads).toBe(2);
    await act(async () => refreshed.resolve({
      ...datasetPage("a"),
      datasets: [{ ...dataset("a"), displayName: "Refreshed a" }],
    }));
    expect(screen.getByRole("option", { name: `Refreshed a · ${viLabels["export.verified"]}` })).toBeInTheDocument();
    await act(async () => { await vi.advanceTimersByTimeAsync(221); });
    expect(screen.getByRole("button", { name: viLabels["search.searching"] })).toBeDisabled();
    await act(async () => result.resolve({ ...dataset("a"), datasetId: "a", results: [], page: { end: true, nextCursor: "" } }));
    expect(screen.getByRole("button", { name: viLabels["search.search"] })).toBeEnabled();
    expect(invokeMock.mock.calls.filter(([c]) => c === "search_query")).toHaveLength(1);
    expect(document.querySelector(".d5-results")).toBeInTheDocument();
  });
});

const weights = (id: string) => ({
  run_id: id, source_path: `${id}.zip`, tensor_file: "adapter.safetensors", file_bytes: 100,
  architecture_summary: `Decoder ${id}`, total_tensors: 1, total_params: 4, dtype_counts: {}, metadata: {},
  submodules: ["q_proj"], tensors: [], adapter_config: { r: 1, lora_alpha: 1 },
  layers: [{ layer_key: "L0", block_group: "decoder", layer_index: 0, total_params: 4, l2_norm: 1, effective_norm: 1,
    submodules: { q_proj: { l2_norm: 1, effective_norm: 1, rms: 1, params: 4, rank: 1 } } }],
});
it("refreshes adapter runs before selecting the newly edited run", async () => {
  const refreshed = deferred();
  const fallback = invokeMock.getMockImplementation()!;
  invokeMock.mockImplementation((c, p) => c === "studio_weights_inspect" ? Promise.resolve(weights("a")) : c === "studio_weights_edit"
    ? Promise.resolve({ run: run("new"), inspection: weights("new"), edit_summary: { modified_tensors: 1, zeroed_tensors: 0, output_path: "new.zip" } }) : fallback(c, p));
  function Harness() {
    const [runs, setRuns] = useState([run()]);
    return <WeightInspectorSection runs={runs} selectedAdapterRunId="a" onOverviewChanged={async () => { await refreshed.promise; setRuns([run(), run("new")]); }} />;
  }
  render(<Harness />);
  fireEvent.click(screen.getByRole("button", { name: "Inspect Weights" }));
  const save = await screen.findByRole("button", { name: "Save Edited Adapter" });
  fireEvent.click(save);
  await waitFor(() => expect(invokeMock.mock.calls.some(([c]) => c === "studio_weights_edit")).toBe(true));
  expect(screen.getByLabelText("Adapter run to inspect")).toHaveValue("a");
  await act(async () => refreshed.resolve({}));
  await waitFor(() => expect(screen.getByLabelText("Adapter run to inspect")).toHaveValue("new"));
  expect(screen.getByText("Decoder new")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Save Edited Adapter" })).toBeEnabled();
});

describe("Team 2B workbench snapshots and accessibility", () => {
  it("refreshes QA snapshots from review scopes", async () => {
    let id = "a";
    invokeMock.mockImplementation(async () => reviewPage(id));
    render(<BottomPanel {...panelProps} activeTab="qa" />);
    await screen.findByText("Preview a");
    id = "b";
    act(() => refresh(["review"]));
    await screen.findByText("Preview b");
    expect(screen.queryByText("Preview a")).not.toBeInTheDocument();
  });

  it("refreshes Studio snapshots on scopes and run events, polls active runs, and cleans up", async () => {
    Object.defineProperty(window, "__TAURI_INTERNALS__", { configurable: true, value: {} });
    const unlisten = vi.fn(); listenMock.mockResolvedValue(unlisten);
    let status = "running_training";
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((c, p) => c === "studio_runs_list" ? Promise.resolve({ runs: [run("active", status)] }) : fallback(c, p));
    let poll: (() => void) | undefined;
    const original = window.setTimeout.bind(window);
    vi.spyOn(window, "setTimeout").mockImplementation((handler, ms, ...args) => {
      if (ms === 2500 && typeof handler === "function") { poll = handler as () => void; return 2500; }
      return original(handler, ms, ...args);
    });
    const view = render(<BottomPanel {...panelProps} activeTab="jobs" />);
    await screen.findByText(/running_training/);
    await waitFor(() => expect(listenMock).toHaveBeenCalledWith("dataforge:studio-runs-changed", expect.any(Function)));
    expect(poll).toBeDefined();
    const count = () => invokeMock.mock.calls.filter(([c]) => c === "studio_runs_list").length;
    const initial = count();
    act(() => refresh(["studio"]));
    await waitFor(() => expect(count()).toBe(initial + 1));
    act(() => listenMock.mock.calls[0][1]());
    await waitFor(() => expect(count()).toBe(initial + 2));
    status = "completed";
    await act(async () => poll!());
    expect(screen.getByText(/completed/)).toBeInTheDocument();
    view.unmount();
    expect(unlisten).toHaveBeenCalledOnce();
    const final = count();
    act(() => refresh(["studio"]));
    expect(count()).toBe(final);
  });

  it("exposes the active command through stable combobox option IDs", () => {
    const commands = ["one", "two"].map((id) => ({ id, label: id, group: "Test", run: vi.fn() }));
    render(<CommandPalette open onClose={vi.fn()} commands={commands} />);
    const input = screen.getByRole("combobox");
    const secondId = screen.getByRole("option", { name: "Test two" }).id;
    expect(input).toHaveAttribute("aria-controls", screen.getByRole("listbox").id);
    fireEvent.keyDown(input, { key: "ArrowDown" });
    expect(input).toHaveAttribute("aria-activedescendant", secondId);
    fireEvent.change(input, { target: { value: "two" } });
    expect(screen.getByRole("option").id).toBe(secondId);
    expect(input).toHaveAttribute("aria-activedescendant", secondId);
    fireEvent.change(input, { target: { value: "missing" } });
    expect(input).not.toHaveAttribute("aria-activedescendant");
  });

  it("translates job actions, disk free space and the notifications label", async () => {
    const job = { jobId: "job", state: "FAILED", counts: {}, expectedTaskCount: 1, canCancel: true, canRetry: true } as JobDetail;
    render(<LanguageProvider><LanguageSwitch /><BottomPanel {...panelProps} jobs={[job]} activeTab="jobs" /><ToastViewport />
      <ResourceMonitorStrip executionMode="local" localDevice="cpu" defaultSpec="gpu_t4" localProbe={null} specs={[]} latestRun={{ ...run(), events: [{ disk_free_gb: 12.5 }] }}
        gpuPowerOn preferredGpuTarget="" onChangePreferredGpuTarget={vi.fn()} onToggleGpuPower={vi.fn()} />
    </LanguageProvider>);
    act(() => appendOutput({ level: "info", source: "test", message: "output" }));
    // A toast makes the notification container visible.
    const { pushToast } = await import("./workbenchBus");
    act(() => pushToast({ kind: "info", title: "Hello" }));
    fireEvent.click(screen.getByRole("button", { name: "Switch language" }));
    expect(screen.getByRole("button", { name: "Hủy" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Thử lại" })).toBeInTheDocument();
    expect(screen.getByText("Còn trống 12.5 GB")).toBeInTheDocument();
    expect(screen.getByLabelText("Thông báo")).toBeInTheDocument();
  });
});

describe("Team 2B clipboard feedback", () => {
  it.each(["log", "output", "preset", "quickstart"])("announces copied only after clipboard success: %s", async (kind) => {
    const copy = deferred<void>();
    const writeText = vi.fn(() => copy.promise);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    if (kind === "log") render(<RunLiveTelemetryPanel run={run()} />);
    if (kind === "output") { appendOutput({ level: "info", source: "test", message: "output" }); render(<BottomPanel {...panelProps} activeTab="output" />); }
    if (kind === "preset") {
      render(<ModelStudioPage ready />);
      fireEvent.click(await screen.findByRole("button", { name: "Show code" }));
    }
    if (kind === "quickstart") {
      window.location.hash = "#/settings"; render(<App />);
      await waitFor(() => expect(screen.getByRole("button", { name: "Switch workspace" })).toHaveTextContent("workspace"));
    }
    const label = { log: "Copy log", output: "Copy", preset: "Copy JSON", quickstart: "Copy Agent CLI command" }[kind];
    const button = await screen.findByRole("button", { name: label });
    fireEvent.click(button);
    expect(writeText).toHaveBeenCalledOnce();
    expect(getToasts()).toHaveLength(0);
    await act(async () => copy.resolve());
    expect(getToasts()).toHaveLength(1);
    const count = getToasts().length;
    writeText.mockRejectedValueOnce(new Error("denied"));
    fireEvent.click(button);
    await act(async () => {});
    expect(getToasts()).toHaveLength(count);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: undefined });
    fireEvent.click(button);
    await act(async () => {});
    expect(getToasts()).toHaveLength(count);
  });
});

it("resolves the current locale when the outer boundary catches a later crash", async () => {
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  function Content() {
    const [crash, setCrash] = useState(false);
    if (crash) throw new Error("Crash after language change");
    return <><LanguageSwitch /><button onClick={() => setCrash(true)}>Crash</button></>;
  }
  render(<AppErrorBoundary><LanguageProvider><Content /></LanguageProvider></AppErrorBoundary>);
  fireEvent.click(screen.getByRole("button", { name: "Switch language" }));
  fireEvent.click(screen.getByRole("button", { name: "Crash" }));
  expect(await screen.findByRole("heading", { name: translationCatalogs().vi["resilience.appErrorTitle"] })).toBeInTheDocument();
  expect(screen.getByRole("button", { name: translationCatalogs().vi["resilience.reloadApp"] })).toBeInTheDocument();
});

describe("Team 2B shell navigation and recovery", () => {
  it("normalizes split panes on sidebar and direct hash navigation", async () => {
    window.location.hash = "#/sources";
    render(<App />);
    await screen.findByRole("heading", { level: 1, name: "Data" });
    fireEvent.click(screen.getByRole("button", { name: "Toggle Split View" }));
    const secondary = await screen.findByTestId("split-secondary-pane");
    const selector = within(secondary).getByRole("combobox", { name: "Toggle Split View" });
    fireEvent.change(selector, { target: { value: "eval" } });
    expect(selector).toHaveValue("eval");
    fireEvent.click(within(screen.getByRole("navigation", { name: "Main navigation" })).getByRole("link", { name: "Eval Lab" }));
    await screen.findByRole("heading", { level: 1, name: "Eval Lab" });
    expect(selector).toHaveValue("studio");
    fireEvent.change(selector, { target: { value: "data" } });
    expect(selector).toHaveValue("data");
    act(() => { window.location.hash = "#/jobs"; window.dispatchEvent(new HashChangeEvent("hashchange")); });
    await screen.findByRole("heading", { level: 1, name: "Data" });
    expect(selector).toHaveValue("studio");
    expect(screen.getByTestId("import-jobs-progress")).toBeInTheDocument();
  });

  it("retries workspace initialization after an initial failed health check", async () => {
    window.location.hash = "#/sources";
    let fail = true; let retry: (() => void) | undefined;
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((c, p) => c === "health_ping" && fail ? Promise.reject(new Error("offline")) : fallback(c, p));
    const original = window.setTimeout.bind(window);
    vi.spyOn(window, "setTimeout").mockImplementation((handler, ms, ...args) => {
      if (ms === 5000 && typeof handler === "function") { retry = handler as () => void; return 5000; }
      return original(handler, ms, ...args);
    });
    render(<App />);
    await waitFor(() => expect(retry).toBeDefined());
    expect(invokeMock.mock.calls.some(([c]) => c === "workspace_check")).toBe(false);
    fail = false;
    await act(async () => retry!());
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("workspace_check", undefined));
    const progress = within(await screen.findByTestId("import-jobs-progress"));
    expect(progress.getByRole("button", { name: "Refresh" })).toBeEnabled();
    expect(screen.getByTestId("import-open-dropzone")).toBeEnabled();
    expect(invokeMock.mock.calls.some(([c]) => c === "job_list_recent")).toBe(true);
  });

  it("opens the dataset selected in the palette with an encoded manifest ID", async () => {
    window.location.hash = "#/sources";
    const manifestId = "manifest /?&x=1";
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((c, p) => c === "dataset_list" ? Promise.resolve(datasetPage(manifestId))
      : c === "dataset_get" ? new Promise(() => {}) : fallback(c, p));
    render(<App />);
    await waitFor(() => expect(screen.getByTestId("workspace-folder-btn")).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Command Palette" }));
    const option = await screen.findByRole("option", { name: new RegExp(manifestId.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")) });
    fireEvent.click(option);
    expect(window.location.hash).toBe(`#/datasets?dataset=${encodeURIComponent(manifestId)}`);
    const dataTabs = screen.getByRole("tablist", { name: "Data" });
    expect(within(dataTabs).getByRole("tab", { name: "Datasets", selected: true })).toBeInTheDocument();
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("dataset_get", { manifestArtifactId: manifestId }));
  });
});
