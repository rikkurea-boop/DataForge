import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { EvalLabPage, ModelStudioPage } from "./StudioPages";
import { DatasetsPage, ReviewPage } from "./DatasetReviewPages";
import { ExportPage } from "./D5Pages";
import { HuggingFaceHubPushPanel } from "./HuggingFaceHubPanel";
import { BottomPanel } from "./WorkbenchOverlays";
import type { JobDetail, StudioOverview, StudioRun } from "./desktopIpc";
import { appendCliFeed, dispatchAgentSync, resetWorkbenchBus } from "./workbenchBus";
import { clearStudioDrafts } from "./studioDrafts";
import * as textDiff from "./textDiff";
import { isActiveStudioStatus } from "./runStatus";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

function deferred<T = unknown>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
const dataset = (id: string) => ({
  manifestArtifactId: id, manifestContentHash: `hash-${id}`, datasetId: id, displayName: `Dataset ${id}`,
  manifestSchema: "dataforge.dataset-manifest.json", publishedAt: "2026-12-03T00:00:00Z",
  verificationState: "VALID", diagnosticCode: null, counts: { accepted: 1 },
  splitCounts: { train: 1, validation: 0, test: 0 }, profileId: "source_only", qualityCeiling: "SILVER",
  policies: {}, split: {}, provenance: [], exports: {},
});
const run = (id = "run-1", status = "running_training", kind = "finetune") => ({
  run_id: id, status, kind, base_model: "model", runtime_spec: "gpu_t4", execution_mode: "colab_api",
  config_summary: {}, artifacts: { adapter_zip_path: "/adapter.zip" }, events: [], error: null,
  created_at: "2026-12-03T00:00:00Z", updated_at: "2026-12-03T00:00:00Z",
}) as StudioRun;
const overview = (runs: StudioRun[] = []) => ({
  pillars: {}, frozen_modules: [], base_models: [],
  colab: { connected: true, execution_mode: "colab_api", default_spec: "gpu_t4", client_id: "saved-client",
    local_device: "auto", idle_timeout_minutes: 30, allow_gpu_fallback: false,
    has_refresh_token: true, expires_at: null, scopes: [] },
  datasets: [dataset("a")], vectors: [], counts: { datasets: 1, pairs: 0, vectors: 0, runs: runs.length }, runs,
}) as unknown as StudioOverview;
function sync(method = "studio.overview", scope = "studio") {
  dispatchAgentSync({ opId: `${method}-${Math.random()}`, actor: "test", phase: "completed", method,
    summary: "", refreshScopes: [scope], timestamp: new Date().toISOString() });
}
function review(id: string, state = "OPEN") {
  return { reviewId: id, candidateId: id, qaResultId: id, qaStatus: "SUSPICIOUS", mode: "source_only",
    sourcePreview: `Preview ${id}`, state, version: 1, updatedAt: "2026-12-03T00:00:00Z",
    candidate: { inputPreview: `Source ${id}`, editableInput: `Source ${id}`, editAvailable: true, targetIsNull: true, lineage: {} },
    qa: { status: "SUSPICIOUS", findings: [] }, decision: null, replacement: null, events: [], provenance: {} };
}
const panelProps = { open: true, activeTab: "terminal" as const, jobs: [], workspaceReady: true,
  onSelectTab: vi.fn(), onClose: vi.fn(), onResizeStart: vi.fn(), onResetHeight: vi.fn(),
  onAdjustHeight: vi.fn(), onNavigate: vi.fn(), onChangeJob: vi.fn() };

beforeEach(() => {
  clearStudioDrafts(); resetWorkbenchBus(); window.sessionStorage.clear();
  window.location.hash = "#/studio";
  invokeMock.mockReset();
  invokeMock.mockImplementation(async (command: string, payload?: Record<string, string>) => {
    if (command === "studio_overview") return overview();
    if (command === "studio_runs_list") return { runs: [run()] };
    if (command === "studio_colab_specs") return { specs: [] };
    if (command === "studio_local_probe") return { accelerator: "cpu", tier_recommendations: [] };
    if (command === "studio_pairs_list") return { pairs: [], total: 0, traits: [] };
    if (command === "dataset_list") return { datasets: [dataset("a"), dataset("b")], nextCursor: "next", end: false };
    if (command === "dataset_get") return dataset(payload!.manifestArtifactId);
    if (command === "dataset_page") return { rows: [], split: "train", totalCount: 0, startOrdinal: 0, previousCursor: "", nextCursor: "" };
    if (command === "export_prepare") return { ...dataset(payload!.manifestArtifactId), exportable: true };
    if (command === "export_pick_destination") return { selected: true, displayName: "out", displayPath: "/tmp/out" };
    if (command === "review_get") return review(payload!.reviewId);
    return {};
  });
});
afterEach(() => { cleanup(); vi.useRealTimers(); });

describe("Auditor D request ownership", () => {
  it("cancels rename drafts on selection changes and ignores late rename details", async () => {
    const mutation = deferred();
    const original = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((command: string, payload?: Record<string, string>) => command === "dataset_rename" ? mutation.promise : original(command, payload));
    render(<DatasetsPage ready />);
    fireEvent.click(await screen.findByRole("button", { name: /Dataset a/ }));
    await screen.findByRole("heading", { name: "Dataset a" });
    fireEvent.click(screen.getByRole("button", { name: "Rename" }));
    fireEvent.change(screen.getByLabelText("Dataset name"), { target: { value: "A renamed" } });
    fireEvent.click(screen.getByRole("button", { name: /Dataset b/ }));
    await screen.findByRole("heading", { name: "Dataset b" });
    expect(screen.queryByLabelText("Dataset name")).not.toBeInTheDocument();
    expect(invokeMock.mock.calls.some(([command]) => command === "dataset_rename")).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: /Dataset a/ }));
    await screen.findByRole("heading", { name: "Dataset a" });
    fireEvent.click(screen.getByRole("button", { name: "Rename" }));
    fireEvent.change(screen.getByLabelText("Dataset name"), { target: { value: "A renamed" } });
    fireEvent.click(screen.getByRole("button", { name: "Save name" }));
    fireEvent.click(screen.getByRole("button", { name: /Dataset b/ }));
    await screen.findByRole("heading", { name: "Dataset b" });
    await act(async () => mutation.resolve({ ...dataset("a"), displayName: "A renamed" }));
    expect(screen.getByRole("heading", { name: "Dataset b" })).toBeInTheDocument();
    expect(invokeMock).toHaveBeenCalledWith("dataset_rename", { manifestArtifactId: "a", displayName: "A renamed" });
  });

  it("rejects an older review response even after switching back to its filter", async () => {
    const first = deferred();
    const newest = deferred();
    let requests = 0;
    const original = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((command: string, payload?: Record<string, string>) => {
      if (command === "review_list") {
        requests += 1;
        return requests === 1 ? first.promise : requests === 3 ? newest.promise : Promise.resolve({ items: [review("decided", "DECIDED")] });
      }
      return original(command, payload);
    });
    render(<ReviewPage ready />);
    const filters = screen.getByRole("group", { name: "Review status" });
    fireEvent.click(within(filters).getByRole("button", { name: "Decision recorded" }));
    await screen.findByText("Preview decided");
    fireEvent.click(within(filters).getByRole("button", { name: "Needs review" }));
    await act(async () => newest.resolve({ items: [review("newest")] }));
    await screen.findByText("Source newest");
    await act(async () => first.resolve({ items: [review("old")] }));
    expect(screen.queryByText("Preview old")).not.toBeInTheDocument();
    expect(screen.getByText("Source newest")).toBeInTheDocument();
    fireEvent.click(within(filters).getByRole("button", { name: "Needs review" }));
    expect(screen.getByText("Source newest")).toBeInTheDocument();
  });

  it("locks export selection and pagination until the submitted dataset finishes", async () => {
    const exporting = deferred();
    const original = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((command: string, payload?: Record<string, string>) => command === "export_run" ? exporting.promise : original(command, payload));
    render(<ExportPage ready />);
    const destination = await screen.findByRole("button", { name: "Choose destination folder" });
    await waitFor(() => expect(destination).toBeEnabled());
    fireEvent.click(destination);
    await screen.findByText("/tmp/out");
    fireEvent.click(screen.getByRole("button", { name: "Export dataset" }));
    const other = screen.getByRole("button", { name: /Dataset b/ });
    expect(other).toBeDisabled();
    expect(screen.getByRole("button", { name: "More datasets" })).toBeDisabled();
    fireEvent.click(other);
    await act(async () => exporting.resolve({ outputName: "dataforge-dataset-aaaaaaaaaaaaaaaa", qualityCeiling: "SILVER", files: ["train.jsonl"] }));
    expect(screen.getByTestId("export-success-path")).toHaveTextContent("/tmp/out/dataforge-dataset-aaaaaaaaaaaaaaaa");
    expect(invokeMock).toHaveBeenCalledWith("export_run", { manifestArtifactId: "a", manifestContentHash: "hash-a" });
    fireEvent.click(other);
    await waitFor(() => expect(screen.queryByTestId("export-success-path")).not.toBeInTheDocument());
  });
});

describe("Auditor D Studio refresh", () => {
  it("coalesces triggers, discards stale data, and preserves unsaved runtime edits", async () => {
    const stale = deferred();
    const latest = deferred();
    let requests = 0;
    const original = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((command: string, payload?: Record<string, string>) => {
      if (command === "studio_overview") return ++requests === 1 ? stale.promise : requests === 2 ? latest.promise : Promise.resolve(overview());
      return original(command, payload);
    });
    render(<ModelStudioPage ready />);
    act(() => { sync(); sync(); sync(); });
    expect(requests).toBe(1);
    await act(async () => stale.resolve({ ...overview(), datasets: [dataset("stale")] }));
    expect(requests).toBe(2);
    expect(screen.queryByRole("option", { name: "Dataset stale (1)" })).not.toBeInTheDocument();
    await act(async () => latest.resolve(overview()));
    await screen.findByRole("option", { name: "Dataset a (1)" });
    fireEvent.click(screen.getByRole("tab", { name: "Fine-Tune" }));
    fireEvent.click(screen.getByRole("tab", { name: "Fine-Tune Local" }));
    const localCompute = screen.getByRole("tabpanel", { name: "Fine-Tune Local" });
    fireEvent.click(within(localCompute).getByRole("button", { name: "Probe Local Hardware" }));
    const python = screen.getByLabelText("Local Python executable (optional)");
    await waitFor(() => expect(python).toBeEnabled());
    fireEvent.change(python, { target: { value: "/unsaved/python" } });
    await act(async () => sync());
    expect(requests).toBe(3);
    expect(screen.getByLabelText("Execution mode")).toHaveValue("local");
    expect(python).toHaveValue("/unsaved/python");
    expect(invokeMock.mock.calls.filter(([command]) => command === "studio_colab_specs")).toHaveLength(1);
    expect(invokeMock.mock.calls.filter(([command]) => command === "studio_pairs_list")).toHaveLength(1);
    const updated = overview();
    updated.colab.default_spec = "gpu_l4";
    invokeMock.mockImplementation((command: string, payload?: Record<string, string>) => command === "studio_overview" ? Promise.resolve(updated) : original(command, payload));
    await act(async () => sync());
    expect(invokeMock.mock.calls.filter(([command]) => command === "studio_colab_specs")).toHaveLength(2);
    expect(invokeMock.mock.calls.filter(([command]) => command === "studio_pairs_list")).toHaveLength(1);
    expect(screen.getByLabelText("Execution mode")).toHaveValue("local");
    expect(screen.getByLabelText("Local Python executable (optional)")).toHaveValue("/unsaved/python");
    await act(async () => sync("studio.pairs.add"));
    expect(invokeMock.mock.calls.filter(([command]) => command === "studio_pairs_list")).toHaveLength(2);
  });

  it("polls only runs and starts its next delay after a slow response finishes", async () => {
    const slow = deferred();
    const original = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((command: string, payload?: Record<string, string>) => {
      if (command === "studio_overview") return Promise.resolve(overview([run()]));
      if (command === "studio_runs_list") return slow.promise;
      return original(command, payload);
    });
    render(<ModelStudioPage ready />);
    await screen.findByRole("option", { name: "Dataset a (1)" });
    vi.useFakeTimers();
    // Restart polling under the fake clock through readiness changes.
    cleanup();
    render(<ModelStudioPage ready />);
    await act(async () => {});
    await act(async () => vi.advanceTimersByTimeAsync(1500));
    const calls = () => invokeMock.mock.calls.filter(([command]) => command === "studio_runs_list").length;
    expect(calls()).toBe(1);
    await act(async () => vi.advanceTimersByTimeAsync(6000));
    expect(calls()).toBe(1);
    await act(async () => slow.resolve({ runs: [run()] }));
    await act(async () => vi.advanceTimersByTimeAsync(1499));
    expect(calls()).toBe(1);
    await act(async () => vi.advanceTimersByTimeAsync(1));
    expect(calls()).toBe(2);
    expect(invokeMock.mock.calls.filter(([command]) => command === "studio_pairs_list")).toHaveLength(2);
    expect(invokeMock.mock.calls.filter(([command]) => command === "studio_overview")).toHaveLength(2);
  });

  it("refreshes overview once on run completion without reloading pairs or unchanged specs", async () => {
    const original = invokeMock.getMockImplementation()!;
    let reads = 0;
    invokeMock.mockImplementation((command: string, payload?: Record<string, string>) => {
      if (command === "studio_overview") return Promise.resolve(overview([run("run-1", ++reads === 1 ? "running_training" : "completed")]));
      if (command === "studio_runs_list") return Promise.resolve({ runs: [run("run-1", "completed")] });
      return original(command, payload);
    });
    vi.useFakeTimers();
    render(<ModelStudioPage ready />);
    await act(async () => {});
    await act(async () => vi.advanceTimersByTimeAsync(1500));
    expect(reads).toBe(2);
    await act(async () => vi.advanceTimersByTimeAsync(6000));
    expect(invokeMock.mock.calls.filter(([command]) => command === "studio_runs_list")).toHaveLength(1);
    expect(invokeMock.mock.calls.filter(([command]) => command === "studio_colab_specs")).toHaveLength(1);
    expect(invokeMock.mock.calls.filter(([command]) => command === "studio_pairs_list")).toHaveLength(1);
  });

  it.each(["Colab configuration save", "Runs cell", "Refresh button"])("surfaces manual refresh failures from the %s without an unhandled rejection", async (control) => {
    const original = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((command: string, payload?: Record<string, string>) => command === "studio_overview" ? Promise.resolve(overview([run("run-1", "completed")])) : original(command, payload));
    render(<ModelStudioPage ready />);
    await screen.findByRole("option", { name: "Dataset a (1)" });
    let refresh: HTMLElement;
    if (control === "Colab configuration save") {
      fireEvent.click(screen.getByTestId("studio-colab-gear-btn"));
      const colabSetup = within(screen.getByTestId("colab-setup-surface"));
      refresh = colabSetup.getByRole("button", { name: "Save Colab configuration" });
    } else {
      fireEvent.click(screen.getByRole("tab", { name: "Runs" }));
      const name = control === "Runs cell" ? "Run cell: Project run history" : "Refresh";
      refresh = screen.getByRole("button", { name });
    }
    invokeMock.mockImplementation((command: string, payload?: Record<string, string>) =>
      command === "studio_overview" ? Promise.reject({ code: "DF099" }) : original(command, payload));
    fireEvent.click(refresh);
    expect(await screen.findByRole("alert")).toHaveTextContent("DF099");
    expect(invokeMock.mock.calls.filter(([command]) => command === "studio_overview")).toHaveLength(2);
  });

});

describe("Auditor D panels", () => {
  it("replaces invalid push run selections and disables push without a valid source", async () => {
    const { rerender } = render(<HuggingFaceHubPushPanel ready runs={[run("ft", "completed"), run("export", "completed", "model_export")]} vectors={[]} />);
    fireEvent.change(screen.getByPlaceholderText("username/my-dataforge-model"), { target: { value: "user/model" } });
    fireEvent.click(screen.getByLabelText("Confirm push (PUSH_HUGGINGFACE_HUB)"));
    fireEvent.change(screen.getByLabelText("Artifact kind"), { target: { value: "gguf" } });
    const source = screen.getByLabelText("Source Studio run");
    await waitFor(() => expect(source).toHaveValue("export"));
    rerender(<HuggingFaceHubPushPanel ready runs={[]} vectors={[]} />);
    await waitFor(() => expect(source).toHaveValue(""));
    const push = screen.getByRole("button", { name: "Push to Hugging Face Hub" });
    expect(push).toBeDisabled();
    fireEvent.change(screen.getByPlaceholderText("/abs/path/to/artifact (optional)"), { target: { value: "/tmp/model.gguf" } });
    expect(push).toBeDisabled();
    fireEvent.click(screen.getByLabelText("Confirm push (PUSH_HUGGINGFACE_HUB)"));
    expect(push).toBeEnabled();
  });

  it("keeps focus in another editor when the terminal feed grows", () => {
    const { rerender } = render(<><input aria-label="Other editor" /><BottomPanel {...panelProps} /></>);
    const terminal = screen.getByRole("textbox", { name: "CLI Terminal" });
    expect(terminal).toHaveFocus();
    screen.getByLabelText("Other editor").focus();
    act(() => { appendCliFeed({ source: "agent", actor: "agent", command: "st", ok: true, output: "new output" }); });
    expect(screen.getByLabelText("Other editor")).toHaveFocus();
    rerender(<><input aria-label="Other editor" /><BottomPanel {...panelProps} activeTab="output" /></>);
    rerender(<><input aria-label="Other editor" /><BottomPanel {...panelProps} /></>);
    expect(screen.getByRole("textbox", { name: "CLI Terminal" })).toHaveFocus();
  });

  it("honors pipeline capability flags and recognizes active Studio states", async () => {
    const jobs = [
      { jobId: "running", state: "RUNNING", canCancel: true, canRetry: false },
      { jobId: "failed", state: "FAILED", canCancel: false, canRetry: true },
      { jobId: "locked", state: "RUNNING", canCancel: false, canRetry: false },
    ].map((job) => ({ ...job, counts: {}, expectedTaskCount: 1 })) as JobDetail[];
    const original = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((command: string, payload?: Record<string, string>) => command === "studio_runs_list"
      ? Promise.resolve({ runs: [run("training"), run("allocating", "allocating_gpu"), run("done", "completed")] }) : original(command, payload));
    render(<BottomPanel {...panelProps} activeTab="jobs" jobs={jobs} />);
    await screen.findByText("allocating_gpu · allocating");
    expect(screen.getAllByRole("button", { name: "Cancel" })).toHaveLength(1);
    expect(screen.getAllByRole("button", { name: "Cancel run" })).toHaveLength(2);
    expect(screen.getAllByRole("button", { name: "Retry" })).toHaveLength(1);
    expect(isActiveStudioStatus("RUNNING_TRAINING")).toBe(true);
    expect(isActiveStudioStatus("completed")).toBe(false);
  });
});


describe("Auditor D batch diff caching", () => {
  it.each(["adapter", "steering"])("reuses %s batch diffs across unrelated edits", async (kind) => {
    const diff = vi.spyOn(textDiff, "computeWordDiff");
    try {
      const original = invokeMock.getMockImplementation()!;
      const rows = [0, 1].map((index) => ({ index, prompt: `Prompt ${index}`, base_output: `Base ${index}`,
        finetuned_output: `After ${index}`, steered_output: `After ${index}`, changed: true, trait_score_delta: 1 }));
      invokeMock.mockImplementation((command: string, payload?: Record<string, string>) => {
        if (command === "studio_overview") return Promise.resolve({ ...overview([run("adapter", "completed")]),
          vectors: [{ vector_id: "vector", trait: "concise", base_model: "model", top_neurons: [], layer_index: 1 }] });
        if (command === "studio_adapter_compare" || command === "studio_steering_compare") return Promise.resolve({
          comparison: { mode: "local", batch_results: rows, top_neurons: [], trait_score_base: 0, trait_score_steered: 1, trait_score_delta: 1 }, run: run(),
        });
        return original(command, payload);
      });
      window.location.hash = kind === "steering" ? "#/eval?vector=vector" : "#/eval";
      render(<EvalLabPage ready />);
      const buttonName = kind === "adapter" ? "Compare Base vs Fine-tuned" : "Run A/B Comparison";
      await waitFor(() => expect(screen.getByRole("button", { name: buttonName })).toBeInTheDocument());
      fireEvent.click(screen.getByLabelText("Batch mode (1 prompt per line, max 16 on one VM)"));
      const prompt = screen.getByPlaceholderText("Enter 1 prompt per line (up to 16 prompts) to benchmark on one Colab VM…");
      fireEvent.change(prompt, { target: { value: "one\ntwo" } });
      fireEvent.click(screen.getByRole("button", { name: buttonName }));
      await waitFor(() => expect(document.querySelectorAll(".eval-batch-table tbody tr")).toHaveLength(2));
      expect(diff).toHaveBeenCalledTimes(2);
      fireEvent.change(prompt, { target: { value: "changed prompt" } });
      act(() => sync("studio.overview", "eval"));
      await act(async () => {});
      expect(diff).toHaveBeenCalledTimes(2);
      fireEvent.click(screen.getByLabelText("Highlight diff"));
      expect(document.querySelectorAll("mark")).toHaveLength(0);
      expect(diff).toHaveBeenCalledTimes(2);
      fireEvent.click(screen.getByLabelText("Highlight diff"));
      expect(diff).toHaveBeenCalledTimes(4);
    } finally { diff.mockRestore(); }
  });
});
