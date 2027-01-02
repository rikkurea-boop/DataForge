import { Profiler } from "react";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { RunLiveTelemetryPanel } from "./ColabLiveView";
import { DatasetsPage } from "./DatasetReviewPages";
import { BottomPanel } from "./WorkbenchOverlays";
import { WeightInspectorSection } from "./WeightVectorInspector";
import { LanguageProvider, useI18n } from "./i18n";
import { appendCliFeed, appendOutput, notifyAgentPageSubscribers, resetWorkbenchBus } from "./workbenchBus";
import type { StudioRun, WeightInspectionResult } from "./desktopIpc";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

const run: StudioRun = {
  run_id: "a", kind: "finetune", status: "completed", execution_mode: "local", base_model: "model",
  artifacts: {}, events: [], config_summary: {}, runtime_spec: "gpu_t4", error: null,
  created_at: "2026-12-04T00:00:00Z", updated_at: "2026-12-04T00:00:00Z",
};
const panelProps = { workspaceReady: true, jobs: [], onSelectTab: vi.fn(), onClose: vi.fn(),
  onResizeStart: vi.fn(), onResetHeight: vi.fn(), onAdjustHeight: vi.fn(), onNavigate: vi.fn(), onChangeJob: vi.fn() };
function LanguageSwitch() {
  const { setLanguage } = useI18n();
  return <button onClick={() => setLanguage("vi")}>Switch language</button>;
}
function refresh() {
  notifyAgentPageSubscribers({ opId: "refresh", phase: "completed", actor: "test", method: "studio.update",
    summary: "", refreshScopes: ["studio"], timestamp: "now" });
}
beforeEach(() => {
  const storage = new Map<string, string>();
  Object.defineProperty(window, "localStorage", { configurable: true, value: {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, value),
    removeItem: (key: string) => storage.delete(key),
  } });
  resetWorkbenchBus(); invokeMock.mockReset(); window.location.hash = "";
});
afterEach(() => { cleanup(); resetWorkbenchBus(); vi.useRealTimers(); });

it("reuses unchanged telemetry on parent renders and console toggles, while updating events and translations", () => {
  const read = vi.fn(() => 1);
  const events = Array.from({ length: 1000 }, (_, step) => ({ stage: "train_step", step, get loss() { return read(); } }));
  const current = { ...run, events };
  const view = (value: StudioRun) => <LanguageProvider><LanguageSwitch /><RunLiveTelemetryPanel run={value} /></LanguageProvider>;
  const { rerender } = render(view(current));
  read.mockClear();
  rerender(view(current));
  expect(read.mock.calls.length).toBe(0);
  const details = document.querySelector(".studio-telemetry-details") as HTMLDetailsElement;
  details.open = true;
  fireEvent(details, new Event("toggle"));
  expect(read.mock.calls.length).toBe(0);
  fireEvent.click(screen.getByText("Switch language"));
  expect(screen.getByText("Chép log")).toBeInTheDocument();
  rerender(view({ ...current, events: [...events, { stage: "train_step", step: 1001, loss: 0.5 }] }));
  expect(screen.getByText("now 0.5000")).toBeInTheDocument();
});

it("does not repeat weight analysis or rebuild the heatmap while editing the output name", async () => {
  const norm = vi.fn(() => 1);
  const cellNorm = vi.fn(() => 1);
  const inspection: WeightInspectionResult = {
    source_path: "a", tensor_file: "a", file_bytes: 10, architecture_summary: "Decoder", total_tensors: 0,
    total_params: 0, dtype_counts: {}, metadata: {}, adapter_config: null, tensors: [], run_id: "a", base_model: "model",
    submodules: ["q_proj"], layers: Array.from({ length: 96 }, (_, layer_index) => ({
      layer_key: `L${layer_index}`, layer_index, block_group: "decoder", total_params: 0, l2_norm: 1,
      get effective_norm() { return norm(); },
      submodules: { q_proj: { get effective_norm() { return cellNorm(); }, l2_norm: 1, rms: 1, params: 1, rank: null } },
    })),
  };
  invokeMock.mockResolvedValue(inspection);
  render(<WeightInspectorSection runs={[{ ...run, artifacts: { adapter_zip_path: "a.zip" } }]}
    selectedAdapterRunId="a" onOverviewChanged={vi.fn()} />);
  fireEvent.click(screen.getByRole("button", { name: "Inspect Weights" }));
  await screen.findByTestId("wvi-nl-summary");
  fireEvent.click(screen.getByTestId("wvi-toggle-matrix"));
  norm.mockClear(); cellNorm.mockClear();
  fireEvent.change(screen.getByPlaceholderText("adapter-edited"), { target: { value: "edited" } });
  expect(norm.mock.calls.length).toBe(0);
  expect(cellNorm.mock.calls.length).toBe(0);
  fireEvent.change(screen.getByRole("slider", { name: /Global scale/ }), { target: { value: "2" } });
  expect(screen.getByRole("button", { name: "L0 q_proj 1.00" })).toHaveClass("pending");
  expect(cellNorm).toHaveBeenCalled();
});

it("reuses dataset metadata across pages and splits without fetching again on language changes", async () => {
  const dataset = { manifestArtifactId: "a", displayName: "Dataset A", verificationState: "VALID", counts: { accepted: 2 },
    splitCounts: { train: 2, validation: 0, test: 0 }, provenance: [] };
  invokeMock.mockImplementation(async (command: string, payload?: Record<string, string>) => {
    if (command === "dataset_list") return { datasets: [dataset], nextCursor: "" };
    if (command === "dataset_get") return dataset;
    if (command === "dataset_page") return { split: payload?.split, totalCount: 2, startOrdinal: 0,
      rows: [], previousCursor: "", nextCursor: payload?.cursor ? "" : "next" };
    throw new Error(command);
  });
  render(<LanguageProvider><LanguageSwitch /><DatasetsPage ready /></LanguageProvider>);
  fireEvent.click(await screen.findByRole("button", { name: /Dataset A/ }));
  await screen.findByRole("heading", { name: "Dataset A" });
  fireEvent.click(screen.getAllByRole("button", { name: "Next" }).find((button) => !button.hasAttribute("disabled"))!);
  await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("dataset_page", expect.objectContaining({ cursor: "next" })));
  await screen.findByRole("heading", { name: "Dataset A" });
  fireEvent.click(screen.getByRole("button", { name: /Validation/ }));
  await screen.findByRole("heading", { name: "Dataset A" });
  fireEvent.click(screen.getByText("Switch language"));
  await act(async () => {});
  expect(invokeMock.mock.calls.filter(([c]) => c === "dataset_get")).toHaveLength(1);
  expect(invokeMock.mock.calls.filter(([c]) => c === "dataset_page")).toHaveLength(3);
  expect(invokeMock.mock.calls.filter(([c]) => c === "dataset_list")).toHaveLength(1);
});

it("does not render a closed panel for log events and catches up when reopened", () => {
  const commit = vi.fn();
  const view = (open: boolean) => <Profiler id="panel" onRender={commit}><BottomPanel {...panelProps} open={open} activeTab="output" /></Profiler>;
  const { rerender } = render(view(false));
  commit.mockClear();
  act(() => {
    for (let i = 0; i < 50; i++) {
      appendOutput({ level: "info", source: "test", message: `line ${i}` });
      appendCliFeed({ source: "agent", actor: "test", command: "st", ok: true, output: "done" });
    }
  });
  expect(commit).not.toHaveBeenCalled();
  rerender(view(true));
  expect(screen.getByText("line 49")).toBeInTheDocument();
  expect(document.querySelectorAll(".output-log-row")).toHaveLength(50);
});

it("coalesces overlapping panel refreshes into one trailing request and publishes the latest result", async () => {
  let finish!: (value: unknown) => void;
  invokeMock.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }))
    .mockResolvedValue({ runs: [{ ...run, run_id: "latest" }] });
  render(<BottomPanel {...panelProps} open activeTab="jobs" />);
  act(() => { for (let i = 0; i < 20; i++) refresh(); });
  expect(invokeMock).toHaveBeenCalledTimes(1);
  await act(async () => finish({ runs: [{ ...run, run_id: "stale" }] }));
  await screen.findByText(/latest/);
  expect(invokeMock).toHaveBeenCalledTimes(2);
  expect(screen.queryByText(/stale/)).not.toBeInTheDocument();
});

it("does not let a slow request for another tab block QA or publish after closing", async () => {
  let finish!: (value: unknown) => void;
  invokeMock.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }))
    .mockResolvedValue({ items: [{ reviewId: "qa", qaStatus: "SUSPICIOUS", sourcePreview: "QA preview" }] });
  const { rerender } = render(<BottomPanel {...panelProps} open activeTab="jobs" />);
  act(() => refresh());
  rerender(<BottomPanel {...panelProps} open activeTab="qa" />);
  await screen.findByText("QA preview");
  rerender(<BottomPanel {...panelProps} open={false} activeTab="jobs" />);
  await act(async () => finish({ runs: [run] }));
  expect(invokeMock).toHaveBeenCalledTimes(2);
});

it("invalidates dataset metadata on refresh, retries failed reads and preserves local renames", async () => {
  const dataset = { manifestArtifactId: "a", displayName: "Dataset A", verificationState: "VALID", counts: { accepted: 1 },
    splitCounts: { train: 1, validation: 0, test: 0 }, provenance: [] };
  let reads = 0;
  invokeMock.mockImplementation(async (command: string, payload?: Record<string, string>) => {
    if (command === "dataset_list") return { datasets: [dataset], nextCursor: "" };
    if (command === "dataset_get") {
      if (++reads === 1) throw new Error("temporary failure");
      return dataset;
    }
    if (command === "dataset_rename") return { ...dataset, displayName: payload?.displayName };
    if (command === "dataset_page") return { rows: [], totalCount: 0, startOrdinal: 0, previousCursor: "", nextCursor: "" };
    throw new Error(command);
  });
  const { rerender } = render(<DatasetsPage ready />);
  fireEvent.click(await screen.findByRole("button", { name: /Dataset A/ }));
  await screen.findByRole("alert");
  rerender(<DatasetsPage ready={false} />);
  rerender(<DatasetsPage ready />);
  await screen.findByRole("heading", { name: "Dataset A" });
  expect(reads).toBe(2);
  fireEvent.click(screen.getByRole("button", { name: "Rename" }));
  fireEvent.change(screen.getByLabelText("Dataset name"), { target: { value: "Renamed" } });
  fireEvent.click(screen.getByRole("button", { name: "Save name" }));
  await screen.findByRole("heading", { name: "Renamed" });
  fireEvent.click(screen.getByRole("button", { name: /Validation/ }));
  await screen.findByRole("heading", { name: "Renamed" });
  expect(reads).toBe(2);
  fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
  await waitFor(() => expect(reads).toBe(3));
  await waitFor(() => expect(screen.getByRole("button", { name: "Refresh" })).toBeEnabled());
});

it("re-translates stored dataset errors on language switch without re-fetching", async () => {
  const dataset = { manifestArtifactId: "a", displayName: "Dataset A", verificationState: "VALID", counts: { accepted: 1 },
    splitCounts: { train: 1, validation: 0, test: 0 }, provenance: [] };
  let getCalls = 0;
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "dataset_list") return { datasets: [dataset], nextCursor: "" };
    if (command === "dataset_get") { getCalls++; throw new Error("backend timeout"); }
    if (command === "dataset_page") return { rows: [], totalCount: 0, startOrdinal: 0, previousCursor: "", nextCursor: "" };
    throw new Error(command);
  });
  render(<LanguageProvider><LanguageSwitch /><DatasetsPage ready /></LanguageProvider>);
  fireEvent.click(await screen.findByRole("button", { name: /Dataset A/ }));
  const alert = await screen.findByRole("alert");
  expect(alert).toHaveTextContent("DataForge could not read the saved data.");
  fireEvent.click(screen.getByRole("button", { name: "Switch language" }));
  expect(screen.getByRole("alert")).toHaveTextContent("DataForge chưa thể đọc dữ liệu đã lưu. (DF620)");
  expect(getCalls).toBe(1);
});
