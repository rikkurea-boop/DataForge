import { Profiler } from "react";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DiagnosticsPage, ExportPage, SearchPage } from "./D5Pages";
import { DatasetsPage } from "./DatasetReviewPages";
import { LanguageProvider, languageKey } from "./i18n";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

const dataset = {
  manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest", datasetId: "dataset-1",
  manifestSchema: "dataforge.dataset-manifest.json", publishedAt: "2026-10-05T00:00:00Z",
  verificationState: "VALID", diagnosticCode: null, counts: { accepted: 1 },
  splitCounts: { train: 1, validation: 0, test: 0 }, profileId: "source_only", qualityCeiling: "SILVER",
};
const secondDataset = {
  ...dataset,
  manifestArtifactId: "manifest-2",
  manifestContentHash: "sha256:manifest-2",
  datasetId: "dataset-2",
  publishedAt: "2026-10-04T00:00:00Z",
  profileId: "teacher_pair",
};
const statusReport = {
  schemaVersion: "dataforge.diagnostics.v1" as const,
  command: "doctor", ok: true, summary: { highestSeverity: 0, info: 0, warning: 0, error: 0, critical: 0 },
  data: { stateDbAvailable: true, integrityVerified: true }, findings: [], findingsTruncated: false,
};

function setupDatasets() {
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "dataset_list") return { datasets: [dataset], nextCursor: "", end: true, limit: 20 };
    if (command === "dataset_search_names") return { datasets: [], nextCursor: "", end: true, limit: 20 };
    throw new Error(`unexpected ${command}`);
  });
}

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
});

afterEach(() => { cleanup(); invokeMock.mockReset(); });

describe("D5 search, export, and diagnostics pages", () => {
  it("shows a safe next step before a local workspace is ready and keeps diagnostics technical details collapsed", () => {
    render(<DiagnosticsPage backend={{ state: "unavailable", diagnostic: { code: "DF621", severity: "ERROR", summary: "DESKTOP_SIDECAR_START_FAILED" } }} workspace={{ state: "not_selected" }} />);
    expect(screen.getByText(/DataForge is not ready or no local workspace is open/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open Overview" })).toHaveAttribute("href", "#/home");
    expect(screen.getByText("DF621").closest("details")).not.toHaveAttribute("open");
    expect(screen.getByText("DESKTOP_SIDECAR_START_FAILED").closest("details")).not.toHaveAttribute("open");
  });

  it("shows bounded lexical results and follows the opaque next cursor", async () => {
    setupDatasets();
    invokeMock.mockImplementation(async (command: string, payload?: Record<string, string>) => {
      if (command === "dataset_list") return { datasets: [dataset], nextCursor: "", end: true, limit: 20 };
      if (command === "dataset_search_names") return { datasets: [], nextCursor: "", end: true, limit: 20 };
      if (command === "search_query") return {
        datasetId: "dataset-1", manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest",
        results: [{ recordId: payload?.cursor ? "record-2" : "record-1", sourceAssetId: "source-1", recordContentSha256: "sha256:record", recordArtifactId: "records-1", recordArtifactHash: "sha256:artifact", snippet: "alpha is a local matching record", matchedTerms: ["alpha"] }],
        page: { limit: 20, nextCursor: payload?.cursor ? "" : "opaque-next", end: Boolean(payload?.cursor) },
      };
      throw new Error(`unexpected ${command}`);
    });
    render(<SearchPage ready />);
    fireEvent.change(await screen.findByLabelText("Words to find"), { target: { value: "alpha" } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));
    expect(await screen.findByText("MATCHING LOCAL CORPUS RECORDS")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Source-only dataset" })).toBeInTheDocument();
    expect(screen.getByText("dataset-1").closest("details")).not.toHaveAttribute("open");
    expect(screen.getByText("alpha is a local matching record")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Next results" }));
    expect(await screen.findByText("record-2")).toBeInTheDocument();
    const searchCalls = invokeMock.mock.calls.filter(([command]) => command === "search_query");
    expect(searchCalls.at(-1)).toEqual(["search_query", {
      manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest", query: "alpha", limit: "20", cursor: "opaque-next",
    }]);
  });

  it("shows and renames one display name across dataset list, detail, and search", async () => {
    const namedDataset = { ...dataset, displayName: "JFK Speech" };
    const detail = {
      ...namedDataset,
      policies: {}, split: {}, provenance: [], exports: {},
    };
    invokeMock.mockImplementation(async (command: string, payload?: Record<string, string>) => {
      if (command === "dataset_list") return { datasets: [{ ...namedDataset }], nextCursor: "", end: true, limit: 20 };
      if (command === "dataset_search_names") return {
        datasets: payload?.query === "Quantum" ? [{ ...namedDataset, displayName: "Quantum Lecture 03" }] : [],
        nextCursor: "", end: true, limit: 20,
      };
      if (command === "dataset_get") return { ...detail };
      if (command === "dataset_page") return {
        datasetId: "dataset-1", split: "train", totalCount: 1, startOrdinal: 0,
        rows: [{ recordId: "record-1", inputPreview: "hello", outputPreview: null, sourceRecordId: null, sourceGroupId: null, sourcePairEvidenceId: null, qaStatus: "ACCEPT" }],
        previousCursor: "", nextCursor: "", end: true, limit: 50,
      };
      if (command === "dataset_rename") return { ...detail, displayName: payload?.displayName };
      if (command === "review_list") return { items: [], nextCursor: "", end: true, limit: 5 };
      throw new Error(`unexpected ${command}`);
    });

    render(<LanguageProvider><DatasetsPage ready /></LanguageProvider>);
    fireEvent.click(await screen.findByRole("button", { name: /JFK Speech/ }));
    expect(await screen.findByRole("heading", { name: "JFK Speech" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /JFK Speech/ })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Rename" }));
    fireEvent.change(screen.getByLabelText("Dataset name"), { target: { value: "Quantum Lecture 03" } });
    fireEvent.click(screen.getByRole("button", { name: "Save name" }));
    expect(await screen.findByRole("heading", { name: "Quantum Lecture 03" })).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: /Quantum Lecture 03/ })).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Find a dataset by name or ID"), { target: { value: "Quantum" } });
    expect(await screen.findByRole("button", { name: /Quantum Lecture 03/ })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /JFK Speech/ })).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Find a dataset by name or ID"), { target: { value: "missing" } });
    expect(await screen.findByText("No dataset name or ID matches this search.")).toBeInTheDocument();
    expect(invokeMock).toHaveBeenCalledWith("dataset_rename", {
      manifestArtifactId: "manifest-1", displayName: "Quantum Lecture 03",
    });
  });

  it("finds dataset names in Search while retaining canonical Record search", async () => {
    setupDatasets();
    const namedDataset = { ...dataset, displayName: "JFK Speech" };
    invokeMock.mockImplementation(async (command: string, payload?: Record<string, string>) => {
      if (command === "dataset_list") return { datasets: [namedDataset], nextCursor: "", end: true, limit: 20 };
      if (command === "dataset_search_names") return {
        datasets: payload?.query === "jfk" ? [namedDataset] : [], nextCursor: "", end: true, limit: 20,
      };
      if (command === "search_query") return {
        datasetId: "dataset-1", manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest",
        results: [{ recordId: "record-1", sourceAssetId: "source-1", recordContentSha256: "sha256:record", recordArtifactId: "records-1", recordArtifactHash: "sha256:artifact", snippet: "matching Record text", matchedTerms: [payload?.query ?? ""] }],
        page: { limit: 20, nextCursor: "", end: true },
      };
      throw new Error(`unexpected ${command}`);
    });
    render(<SearchPage ready />);
    const input = await screen.findByLabelText("Words to find");
    fireEvent.change(input, { target: { value: "JFK" } });
    expect(await screen.findByRole("button", { name: "JFK Speech" })).toBeInTheDocument();
    expect(await screen.findByText("matching Record text")).toBeInTheDocument();
    expect(invokeMock).toHaveBeenCalledWith("search_query", {
      manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest", query: "JFK", limit: "20", cursor: "",
    });
  });

  it("finds and selects a dataset outside the loaded page without changing Record search", async () => {
    const offPageDataset = { ...secondDataset, displayName: "Quantum Lecture 03" };
    invokeMock.mockImplementation(async (command: string, payload?: Record<string, string>) => {
      if (command === "dataset_list") return { datasets: [dataset], nextCursor: "next-page", end: false, limit: 20 };
      if (command === "dataset_search_names") return {
        datasets: [offPageDataset], nextCursor: "", end: true, limit: 20,
      };
      if (command === "search_query") return {
        datasetId: payload?.manifestArtifactId === "manifest-2" ? "dataset-2" : "dataset-1",
        manifestArtifactId: payload?.manifestArtifactId ?? "manifest-1",
        manifestContentHash: payload?.manifestContentHash ?? "sha256:manifest",
        results: [{ recordId: "off-page-record", sourceAssetId: "source-2", recordContentSha256: "sha256:record-2", recordArtifactId: "records-2", recordArtifactHash: "sha256:artifact-2", snippet: "record from off-page dataset", matchedTerms: [payload?.query ?? ""] }],
        page: { limit: 20, nextCursor: "", end: true },
      };
      throw new Error(`unexpected ${command}`);
    });
    render(<SearchPage ready />);
    const input = await screen.findByLabelText("Words to find");
    fireEvent.change(input, { target: { value: "Quantum" } });
    fireEvent.click(await screen.findByRole("button", { name: "Quantum Lecture 03" }));
    expect(await screen.findByText("record from off-page dataset")).toBeInTheDocument();
    expect(invokeMock).toHaveBeenCalledWith("search_query", expect.objectContaining({
      manifestArtifactId: "manifest-2", manifestContentHash: "sha256:manifest-2",
    }));
  });

  it("debounces search-as-you-type and submits only the latest partial query", async () => {
    setupDatasets();
    invokeMock.mockImplementation(async (command: string, payload?: Record<string, string>) => {
      if (command === "dataset_list") return { datasets: [dataset], nextCursor: "", end: true, limit: 20 };
      if (command === "dataset_search_names") return { datasets: [], nextCursor: "", end: true, limit: 20 };
      if (command === "search_query") return {
        datasetId: "dataset-1", manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest",
        results: [{ recordId: "record-pipeline", sourceAssetId: "source-1", recordContentSha256: "sha256:record", recordArtifactId: "records-1", recordArtifactHash: "sha256:artifact", snippet: `matched ${payload?.query}`, matchedTerms: ["pipeline"] }],
        page: { limit: 20, nextCursor: "", end: true },
      };
      throw new Error(`unexpected ${command}`);
    });
    render(<SearchPage ready />);
    await screen.findByLabelText("Verified dataset");
    vi.useFakeTimers();
    try {
      const input = screen.getByLabelText("Words to find");
      fireEvent.change(input, { target: { value: "p" } });
      fireEvent.change(input, { target: { value: "pi" } });
      fireEvent.change(input, { target: { value: "pip" } });
      await act(async () => { await vi.advanceTimersByTimeAsync(219); });
      expect(invokeMock).not.toHaveBeenCalledWith("search_query", expect.anything());
      await act(async () => { await vi.advanceTimersByTimeAsync(1); });
      await act(async () => { await Promise.resolve(); });
      expect(screen.getByText("matched pip")).toBeInTheDocument();
      expect(invokeMock.mock.calls.filter(([command]) => command === "search_query")).toHaveLength(1);
      expect(invokeMock.mock.calls.filter(([command]) => command === "dataset_search_names")).toHaveLength(1);
      expect(invokeMock).toHaveBeenCalledWith("search_query", {
        manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest", query: "pip", limit: "20", cursor: "",
      });
    } finally { vi.useRealTimers(); }
  });

  it("ignores a stale search response after the query changes", async () => {
    setupDatasets();
    const responseFor = (query: string) => ({
      datasetId: "dataset-1", manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest",
      results: [{ recordId: `record-${query}`, sourceAssetId: "source-1", recordContentSha256: "sha256:record", recordArtifactId: "records-1", recordArtifactHash: "sha256:artifact", snippet: `result ${query}`, matchedTerms: [query] }],
      page: { limit: 20, nextCursor: "", end: true },
    });
    const resolvers = new Map<string, (value: ReturnType<typeof responseFor>) => void>();
    invokeMock.mockImplementation((command: string, payload?: Record<string, string>) => {
      if (command === "dataset_list") return Promise.resolve({ datasets: [dataset], nextCursor: "", end: true, limit: 20 });
      if (command === "dataset_search_names") return Promise.resolve({ datasets: [], nextCursor: "", end: true, limit: 20 });
      if (command === "search_query") return new Promise((resolve) => resolvers.set(payload?.query ?? "", resolve));
      return Promise.reject(new Error(`unexpected ${command}`));
    });
    render(<SearchPage ready />);
    await screen.findByLabelText("Verified dataset");
    vi.useFakeTimers();
    try {
      const input = screen.getByLabelText("Words to find");
      fireEvent.change(input, { target: { value: "alpha" } });
      await act(async () => { await vi.advanceTimersByTimeAsync(220); });
      expect(resolvers.has("alpha")).toBe(true);
      fireEvent.change(input, { target: { value: "beta" } });
      await act(async () => { await vi.advanceTimersByTimeAsync(220); });
      await act(async () => { resolvers.get("beta")?.(responseFor("beta")); });
      expect(screen.getByText("result beta")).toBeInTheDocument();
      await act(async () => { resolvers.get("alpha")?.(responseFor("alpha")); });
      expect(screen.getByText("result beta")).toBeInTheDocument();
      expect(screen.queryByText("result alpha")).not.toBeInTheDocument();
    } finally { vi.useRealTimers(); }
  });

  it("rejects empty search locally and renders an explicit empty result state", async () => {
    setupDatasets();
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "dataset_list") return { datasets: [dataset], nextCursor: "", end: true, limit: 20 };
      if (command === "dataset_search_names") return { datasets: [], nextCursor: "", end: true, limit: 20 };
      if (command === "search_query") return { datasetId: "dataset-1", manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest", results: [], page: { limit: 20, nextCursor: "", end: true } };
      throw new Error(`unexpected ${command}`);
    });
    render(<SearchPage ready />);
    await screen.findByRole("button", { name: "Search" });
    fireEvent.submit(screen.getByRole("form", { name: "Local corpus search" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Enter one or more words");
    expect(invokeMock).not.toHaveBeenCalledWith("search_query", expect.anything());
    fireEvent.change(screen.getByLabelText("Words to find"), { target: { value: "not-here" } });
    fireEvent.submit(screen.getByRole("form", { name: "Local corpus search" }));
    expect(await screen.findByText("No matching records were found in this verified dataset.")).toBeInTheDocument();
  });

  it("explains local lexical matching in English and Vietnamese", async () => {
    setupDatasets();
    render(<LanguageProvider><SearchPage ready /></LanguageProvider>);
    expect(screen.getByText(/Results update as you type/)).toBeInTheDocument();
    cleanup();
    window.localStorage.setItem(languageKey, "vi");
    setupDatasets();
    render(<LanguageProvider><SearchPage ready /></LanguageProvider>);
    expect(screen.getByText(/Kết quả cập nhật khi bạn nhập/)).toBeInTheDocument();
  });

  it("localizes Vietnamese search headings and empty results without changing search behavior", async () => {
    window.localStorage.setItem(languageKey, "vi");
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "dataset_list") return { datasets: [dataset], nextCursor: "", end: true, limit: 20 };
      if (command === "dataset_search_names") return { datasets: [], nextCursor: "", end: true, limit: 20 };
      if (command === "search_query") return {
        datasetId: "dataset-1", manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest",
        results: [], page: { limit: 20, nextCursor: "", end: true },
      };
      throw new Error(`unexpected ${command}`);
    });
    render(<LanguageProvider><SearchPage ready /></LanguageProvider>);
    await screen.findByLabelText("Bộ dữ liệu đã xác minh");
    expect(screen.getAllByText("CÁC BẢN GHI KHỚP TRONG KHO DỮ LIỆU")).toHaveLength(1);
    fireEvent.change(screen.getByLabelText("Từ cần tìm"), { target: { value: "khong-co" } });
    fireEvent.submit(screen.getByRole("form", { name: "Tìm trong kho dữ liệu trên máy" }));
    expect(await screen.findByText("Không tìm thấy bản ghi khớp trong bộ dữ liệu đã xác minh này.")).toBeInTheDocument();
    expect(screen.getAllByText("CÁC BẢN GHI KHỚP TRONG KHO DỮ LIỆU")).toHaveLength(2);
    expect(document.body.textContent).not.toMatch(/\brecords?\b/i);
    expect(invokeMock).toHaveBeenCalledWith("search_query", {
      manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest", query: "khong-co", limit: "20", cursor: "",
    });
  });

  it("shows a useful empty state without opening a picker", async () => {
    invokeMock.mockResolvedValue({ datasets: [], nextCursor: "", end: true, limit: 20 });
    render(<ExportPage ready />);
    expect(await screen.findByText("No processed datasets are available yet.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Go to Import" })).toHaveAttribute("href", "#/sources");
    expect(screen.getByRole("link", { name: "View Jobs" })).toHaveAttribute("href", "#/jobs");
    expect(invokeMock).toHaveBeenCalledWith("dataset_list", { limit: "20", cursor: "" });
    expect(invokeMock).not.toHaveBeenCalledWith("export_prepare", expect.anything());
    expect(invokeMock).not.toHaveBeenCalledWith("export_pick_destination", undefined);
  });

  it("selects a canonical processed dataset before choosing only an export destination", async () => {
    setupDatasets();
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "dataset_list") return { datasets: [dataset], nextCursor: "", end: true, limit: 20 };
      if (command === "export_prepare") return { verificationState: "VALID", manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest", datasetId: "dataset-1", manifestSchema: dataset.manifestSchema, qualityCeiling: "SILVER", counts: { accepted: 1 }, splitCounts: dataset.splitCounts };
      if (command === "export_pick_destination") return { selected: true, displayName: "Exports", displayPath: "/Users/example/Documents/Exports" };
      if (command === "export_run") return { datasetId: "dataset-1", manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest", outputName: "dataforge-dataset-1234567890abcdef", files: ["train.jsonl", "validation.jsonl", "test.jsonl", "manifest.json"], result: "TECHNICAL EXPORT SUCCESS", qualityCeiling: "SILVER", overwrite: false };
      throw new Error(`unexpected ${command}`);
    });
    render(<ExportPage ready />);
    const selectDataset = await screen.findByRole("button", { name: /Source-only dataset/ });
    await waitFor(() => expect(selectDataset).toHaveAttribute("aria-pressed", "true"));
    selectDataset.focus();
    expect(document.activeElement).toBe(selectDataset);
    expect(selectDataset).toHaveTextContent("1 accepted record");
    expect(await screen.findByText("Verified by DataForge")).toBeInTheDocument();
    expect(screen.getByText("train.jsonl")).toBeInTheDocument();
    expect(screen.getByText("validation.jsonl")).toBeInTheDocument();
    expect(screen.getByText("test.jsonl")).toBeInTheDocument();
    expect(screen.getByText("manifest.json")).toBeInTheDocument();
    const identifiers = screen.getByText("DataForge identifiers").closest("details");
    expect(identifiers?.open).toBe(false);
    expect(identifiers).toHaveTextContent("manifest-1");
    expect(screen.getByRole("button", { name: "Choose destination folder" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Export dataset" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Choose destination folder" }));
    expect(await screen.findByText("/Users/example/Documents/Exports")).toBeInTheDocument();
    expect(document.querySelector('[data-export-step="2"]')).toHaveAttribute("data-state", "ready");
    expect(document.querySelector('[data-export-step="3"]')).toHaveAttribute("data-state", "ready");
    fireEvent.click(screen.getByRole("button", { name: "Export dataset" }));
    expect(await screen.findByRole("status")).toHaveTextContent("Export complete");
    expect(screen.getByRole("status")).toHaveTextContent("SILVER data; existing files were not replaced.");
    expect(screen.getByRole("status")).toHaveTextContent("Saved to:");
    expect(screen.getByTestId("export-success-path")).toHaveTextContent("/Users/example/Documents/Exports/dataforge-dataset-1234567890abcdef");
    expect(document.querySelector('[data-export-step="1"]')).toHaveAttribute("data-state", "completed");
    expect(document.querySelector('[data-export-step="2"]')).toHaveAttribute("data-state", "completed");
    expect(document.querySelector('[data-export-step="3"]')).toHaveAttribute("data-state", "completed");
    expect(screen.queryByText("TECHNICAL EXPORT SUCCESS")).not.toBeInTheDocument();
    expect(invokeMock).toHaveBeenCalledWith("export_run", { manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest" });
    expect(invokeMock).not.toHaveBeenCalledWith("source_pick_file", expect.anything());
  });

  it("clears a previous exact destination when the native picker is cancelled", async () => {
    setupDatasets();
    let pickerCalls = 0;
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "dataset_list") return { datasets: [dataset], nextCursor: "", end: true, limit: 20 };
      if (command === "export_prepare") return { verificationState: "VALID", manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest", datasetId: "dataset-1", manifestSchema: dataset.manifestSchema, qualityCeiling: "SILVER", counts: { accepted: 1 }, splitCounts: dataset.splitCounts };
      if (command === "export_pick_destination") {
        pickerCalls += 1;
        return pickerCalls === 1
          ? { selected: true, displayName: "Exports", displayPath: "/Users/example/Documents/Exports" }
          : { selected: false, displayName: null, displayPath: null };
      }
      throw new Error(`unexpected ${command}`);
    });
    render(<ExportPage ready />);
    await screen.findByRole("button", { name: /Source-only dataset/ });
    await waitFor(() => expect(screen.getByRole("button", { name: "Choose destination folder" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Choose destination folder" }));
    expect(await screen.findByText("/Users/example/Documents/Exports")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Choose destination folder" }));
    await waitFor(() => expect(screen.queryByText("/Users/example/Documents/Exports")).not.toBeInTheDocument());
    expect(screen.getByText("No destination selected").closest("[role=status]")).toBeInTheDocument();
    expect(screen.getByText("Choose a destination folder before exporting.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Export dataset" })).toBeDisabled();
    expect(invokeMock).not.toHaveBeenCalledWith("export_run", expect.anything());
  });

  it("shows exact selected and successful export paths in Vietnamese while keeping paths literal", async () => {
    window.localStorage.setItem(languageKey, "vi");
    setupDatasets();
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "dataset_list") return { datasets: [dataset], nextCursor: "", end: true, limit: 20 };
      if (command === "export_prepare") return { verificationState: "VALID", manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest", datasetId: "dataset-1", manifestSchema: dataset.manifestSchema, qualityCeiling: "SILVER", counts: { accepted: 1 }, splitCounts: dataset.splitCounts };
      if (command === "export_pick_destination") return { selected: true, displayName: "Exports", displayPath: "/Users/example/Documents/Exports" };
      if (command === "export_run") return { datasetId: "dataset-1", manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest", outputName: "dataforge-dataset-1234567890abcdef", files: ["train.jsonl", "validation.jsonl", "test.jsonl", "manifest.json"], result: "TECHNICAL EXPORT SUCCESS", qualityCeiling: "SILVER", overwrite: false };
      throw new Error(`unexpected ${command}`);
    });
    render(<LanguageProvider><ExportPage ready /></LanguageProvider>);
    fireEvent.click(await screen.findByRole("button", { name: /Bộ dữ liệu chỉ có nguồn/ }));
    await screen.findByText("DataForge đã xác minh");
    expect(screen.getByRole("button", { name: /Bộ dữ liệu chỉ có nguồn/ })).toHaveTextContent("1 bản ghi được chấp nhận");
    expect(screen.getByLabelText("Bộ dữ liệu đã chọn")).toHaveTextContent("1 bản ghi được chấp nhận");
    expect(document.body.textContent).not.toMatch(/\brecords?\b/i);
    fireEvent.click(screen.getByRole("button", { name: "Chọn thư mục lưu" }));
    expect(await screen.findByText("/Users/example/Documents/Exports")).toBeInTheDocument();
    expect(screen.getByText("Lưu vào")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Xuất bộ dữ liệu" }));
    expect(await screen.findByRole("status")).toHaveTextContent("Xuất dữ liệu thành công");
    expect(screen.getByRole("status")).toHaveTextContent("Đã lưu tại:");
    expect(screen.getByText("/Users/example/Documents/Exports/dataforge-dataset-1234567890abcdef")).toBeInTheDocument();
  });

  it("lists multiple datasets and switches the selected canonical dataset", async () => {
    invokeMock.mockImplementation(async (command: string, payload?: Record<string, string>) => {
      if (command === "dataset_list") return { datasets: [dataset, secondDataset], nextCursor: "", end: true, limit: 20 };
      if (command === "export_prepare") return {
        verificationState: "VALID", manifestArtifactId: payload?.manifestArtifactId, manifestContentHash: payload?.manifestContentHash,
        datasetId: "dataset-2", manifestSchema: dataset.manifestSchema, qualityCeiling: "SILVER", counts: { accepted: 2 }, splitCounts: dataset.splitCounts,
      };
      throw new Error(`unexpected ${command}`);
    });
    render(<ExportPage ready />);
    const second = await screen.findByRole("button", { name: /Teacher-paired dataset/ });
    expect(screen.getByRole("button", { name: /Source-only dataset/ })).toBeInTheDocument();
    fireEvent.click(second);
    await waitFor(() => expect(second).toHaveAttribute("aria-pressed", "true"));
    expect(invokeMock).toHaveBeenCalledWith("export_prepare", { manifestArtifactId: "manifest-2", manifestContentHash: "sha256:manifest-2" });
  });

  it("keeps the user's choice if it arrives before the default selection effect", async () => {
    invokeMock.mockImplementation(async (command: string, payload?: Record<string, string>) => {
      if (command === "dataset_list") return { datasets: [dataset, secondDataset], nextCursor: "", end: true, limit: 20 };
      if (command === "export_prepare") return payload?.manifestArtifactId === "manifest-2" ? secondDataset : dataset;
      throw new Error(`unexpected ${command}`);
    });
    // Click once on the first commit that exposes both choices, before passive effects.
    let clicked = false;
    function selectWhenListed() {
      if (clicked) return;
      const second = screen.queryByRole("button", { name: /Teacher-paired dataset/ });
      if (!second) return;
      clicked = true;
      second.click();
    }
    render(<Profiler id="export" onRender={selectWhenListed}><ExportPage ready /></Profiler>);
    await screen.findByText("Verified by DataForge");
    expect(screen.getByRole("button", { name: /Teacher-paired dataset/ })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: /Source-only dataset/ })).toHaveAttribute("aria-pressed", "false");
    expect(invokeMock).toHaveBeenLastCalledWith("export_prepare", {
      manifestArtifactId: "manifest-2", manifestContentHash: "sha256:manifest-2",
    });
  });

  it("uses available count metadata when a canonical dataset has no display profile", async () => {
    const unnamed = { ...dataset, profileId: null, counts: { accepted: 17 } };
    invokeMock.mockResolvedValue({ datasets: [unnamed], nextCursor: "", end: true, limit: 20 });
    render(<ExportPage ready />);
    expect(await screen.findByRole("button", { name: /Dataset · 17 accepted records/ })).toBeInTheDocument();
  });

  it("explains an export collision without claiming success or overwriting", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "dataset_list") return { datasets: [dataset], nextCursor: "", end: true, limit: 20 };
      if (command === "export_prepare") return { verificationState: "VALID", manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest", datasetId: "dataset-1", manifestSchema: dataset.manifestSchema, qualityCeiling: "SILVER", counts: { accepted: 1 }, splitCounts: dataset.splitCounts };
      if (command === "export_pick_destination") return { selected: true, displayName: "Exports", displayPath: "/Users/example/Documents/Exports" };
      if (command === "export_run") throw { code: "DF612" };
      throw new Error(`unexpected ${command}`);
    });
    render(<ExportPage ready />);
    fireEvent.click(await screen.findByRole("button", { name: /Source-only dataset/ }));
    expect(await screen.findByText("Verified by DataForge")).toBeInTheDocument();
    fireEvent.click(await screen.findByRole("button", { name: "Choose destination folder" }));
    fireEvent.click(await screen.findByRole("button", { name: "Export dataset" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("DataForge did not replace existing files.");
    expect(screen.getByRole("alert")).toHaveTextContent("Choose a different destination or move the previous export");
    expect(screen.queryByRole("alert")).not.toHaveTextContent("DF612");
    expect(screen.queryByText("Export completed")).not.toBeInTheDocument();
    expect(screen.queryByText(/Saved to:/)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Export dataset" })).toBeDisabled();
    expect(invokeMock).toHaveBeenCalledTimes(4);
  });

  it("keeps an unverified dataset visible but prevents export", async () => {
    const unverified = { ...dataset, verificationState: "FAILED", diagnosticCode: "DF475" };
    invokeMock.mockResolvedValue({ datasets: [unverified], nextCursor: "", end: true, limit: 20 });
    render(<ExportPage ready />);
    expect(await screen.findByText("Could not verify this dataset")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Choose destination folder" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Export dataset" })).toBeDisabled();
    expect(screen.getAllByText("Wait for DataForge to verify the selected dataset before exporting.")).toHaveLength(2);
    expect(invokeMock).not.toHaveBeenCalledWith("export_prepare", expect.anything());
  });

  function renderHub() {
    let connected = false;
    invokeMock.mockImplementation(async (command: string, args) => {
      switch (command) {
        case "diagnostics_status": return statusReport;
        case "diagnostics_doctor": return { reports: [], safeFixCandidateCount: 0 };
        case "diagnostics_preflight": return {
          python_core_ok: true, pty_available: true, sandbox_offline: true, mcp_tools_count: 15,
          mic_status: "denied", mic_input_available: true, redacted_report_json: '{"mcp_tools_count":15}',
          engines: [{ id: "codex", label: "Codex CLI", available: false }],
        };
        case "diagnostics_mic_test": return { status: "authorized", input_available: true, message: "Input detected" };
        case "research_agent_install": return { started: true };
        case "studio_colab_login": connected = true; return { connected };
        case "studio_colab_disconnect": connected = false; return { disconnected: true };
        case "studio_colab_status": return { connected };
        case "studio_ssh_configure": return { ssh: { configured: true, has_key: true } };
        case "studio_ssh_probe": return { reachable: true };
        case "studio_kaggle_configure": return { kaggle: { configured: true, has_credentials: true } };
        case "studio_kaggle_probe": return { ready: true };
        case "studio_hf_status": return { authenticated: args.verify, verified: args.verify };
        case "studio_hf_auth":
        case "secrets_set": return { present: true };
        default: throw new Error("Unavailable");
      }
    });
    render(<DiagnosticsPage backend={{ state: "connected", diagnostic: null }} workspace={{ state: "valid" }} />);
  }

  it("exports only the preflight summary, tests microphone and starts a CLI install", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal("navigator", Object.assign(Object.create(navigator), { clipboard: { writeText } }));
    try {
      renderHub();
      expect(await screen.findByText("Codex CLI")).toBeVisible();
      expect(screen.getByRole("heading", { name: "Setup · Thiết lập & Kiểm tra môi trường" })).toBeVisible();
      expect(invokeMock).toHaveBeenCalledWith("diagnostics_preflight", undefined);
      expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "50");
      fireEvent.click(screen.getByText("Export redacted report"));
      await screen.findByText("Redacted report copied");
      expect(writeText).toHaveBeenCalledWith('{"mcp_tools_count":15}');
      fireEvent.click(screen.getByText("Test Micro"));
      await screen.findByText("Input detected");
      expect(invokeMock).toHaveBeenCalledWith("diagnostics_mic_test", undefined);
      expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "63");
      fireEvent.click(screen.getByText("Cài nhanh"));
      await screen.findByText(/Đã bắt đầu cài đặt/);
      expect(invokeMock).toHaveBeenCalledWith("research_agent_install", { runId: expect.any(String), engine: "codex" });
    } finally { vi.unstubAllGlobals(); }
  });

  it("uses one drawer and keeps SSH, Kaggle and HF credentials out of local storage", async () => {
    const writes = vi.spyOn(window.localStorage, "setItem");
    const value = crypto.randomUUID();
    const fill = (name: string) => fireEvent.change(screen.getByLabelText(name), { target: { value } });
    const click = (name: string) => fireEvent.click(screen.getByRole("button", { name }));
    renderHub();
    await screen.findByText("Codex CLI");
    expect(screen.queryByLabelText("Host")).toBeNull();
    click("Thiết lập Cloud GPU");
    click("Connect Colab");
    await screen.findByText("Colab · Connected");
    vi.spyOn(window, "confirm").mockReturnValue(true);
    click("Disconnect Colab");
    await screen.findByText("Colab · Disconnected");
    fill("Kaggle username");
    fill("Kaggle credentials");
    click("Configure Kaggle");
    await screen.findByText("Kaggle · Ready");
    expect(invokeMock).toHaveBeenCalledWith("secrets_set", { slot: "kaggle_credentials", value });
    click("Thiết lập SSH Remote GPU");
    expect(screen.queryByLabelText("Kaggle username")).toBeNull();
    ["Host", "User", "Remote path", "Private Key"].forEach(fill);
    click("Save & probe SSH");
    await screen.findByText("SSH · Connected");
    expect(invokeMock).toHaveBeenCalledWith("secrets_set", { slot: "ssh_key:default", value });
    expect(invokeMock).toHaveBeenCalledWith("studio_ssh_configure", {
      hostId: "default", hostname: value, username: value, remoteWorkDir: value, port: 22, setAsDefaultMode: false,
    });
    expect(invokeMock).toHaveBeenCalledWith("studio_ssh_probe", { hostId: "default" });
    click("Thiết lập HF Token");
    expect(screen.queryByLabelText("Private Key")).toBeNull();
    fill("HF Token");
    click("Verify HF Token");
    await screen.findByText("HF · Verified");
    expect(invokeMock).toHaveBeenCalledWith("studio_hf_auth", { action: "set", token: value });
    expect(invokeMock).toHaveBeenCalledWith("studio_hf_status", { verify: true });
    expect(writes).not.toHaveBeenCalled();
  });

  it("summarizes core and optional capabilities while keeping raw diagnostics in details", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "diagnostics_status") return statusReport;
      if (command === "diagnostics_doctor") return {
        reports: [{ ...statusReport, command: "doctor --teachers", ok: true, data: { teacherTables: true }, findings: [] }],
        capabilities: [
          { id: "documents", state: "NOT_INSTALLED", formats: [".pdf", ".docx", ".pptx"], ocrEnabled: false, reason: "runtime_required", fingerprint: null, diagnosticCode: "DF231" },
          { id: "media", state: "RUNTIME_REQUIRED", formats: [".wav", ".mp3"], ocrEnabled: false, reason: "ffmpeg_required", fingerprint: null, diagnosticCode: "DF201" },
          { id: "asr", state: "RUNTIME_REQUIRED", formats: [], ocrEnabled: false, reason: "runtime_required", fingerprint: null, diagnosticCode: "DF210" },
          { id: "text", state: "READY", formats: [".txt", ".md"], ocrEnabled: false, reason: null, fingerprint: null, diagnosticCode: null },
          { id: "subtitle", state: "READY", formats: [".srt", ".vtt"], ocrEnabled: false, reason: null, fingerprint: null, diagnosticCode: null },
        ], safeFixCandidateCount: 0, safeFixAvailable: false, safeFixLimit: 10,
      };
      throw new Error(`unexpected ${command}`);
    });
    render(<DiagnosticsPage backend={{ state: "connected", diagnostic: null }} workspace={{ state: "valid" }} />);
    await waitFor(() => expect(screen.getByText("Core DataForge").parentElement).toHaveTextContent("Ready"));
    expect(screen.getAllByText("Documents")).toHaveLength(1);
    expect(screen.getAllByText("Audio and video")).toHaveLength(1);
    expect(screen.getByText("PDF, DOCX, and PPTX processing is unavailable; TXT and Markdown remain available.")).toBeInTheDocument();
    expect(screen.getByText("Install FFmpeg and ffprobe locally to enable media processing.")).toBeInTheDocument();
    expect(screen.getByText("Install Speech Recognition")).toBeInTheDocument();
    expect(screen.getAllByText("Use the optional-tool setup guide, then check again. Nothing is installed here.")).toHaveLength(3);
    const technical = screen.getByText("Technical details", { selector: ".d5-technical-details > summary" }).closest("details");
    expect(technical?.open).toBe(false);
    expect(technical).toHaveTextContent("DF231");
    expect(technical).toHaveTextContent("DF210");
    expect(invokeMock).not.toHaveBeenCalledWith("diagnostics_fix_safe", expect.anything());
    fireEvent.click(screen.getByText("Technical details", { selector: ".d5-technical-details > summary" }));
    expect(technical).toHaveTextContent("DF231");
    expect(technical).toHaveTextContent("DF210");
  });

  it("moves saved-object verification into keyboard-accessible advanced diagnostics", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "diagnostics_status") return statusReport;
      if (command === "diagnostics_doctor") return { reports: [], safeFixCandidateCount: 0, safeFixAvailable: false, safeFixLimit: 10 };
      if (command === "diagnostics_verify") return statusReport;
      throw new Error(`unexpected ${command}`);
    });
    render(<DiagnosticsPage backend={{ state: "connected", diagnostic: null }} workspace={{ state: "valid" }} />);
    const advanced = await screen.findByText("Advanced diagnostics");
    expect(advanced.tagName).toBe("SUMMARY");
    expect(screen.getByLabelText("Exact ID").closest("details")).not.toHaveAttribute("open");
    fireEvent.click(advanced);
    expect(await screen.findByLabelText("Exact ID")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Verify this item" })).toBeInTheDocument();
  });

  it("runs optional checks read-only and requires a second explicit confirmation for repair", async () => {
    const finding = { code: "DF014", severity: 1, safeSummary: "CACHE_STALE", suggestedAction: "doctor_fix_stale_cache_mapping", autoFixable: true, evidence: { reason: "STALE" } };
    const core = { ...statusReport, findings: [finding] };
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "diagnostics_status") return core;
      if (command === "diagnostics_doctor") return { reports: [core], safeFixCandidateCount: 1, safeFixAvailable: true, safeFixLimit: 10 };
      if (command === "diagnostics_fix_safe") return { reports: [statusReport], fixResults: [{ ...finding, code: "DF020", safeSummary: "AUTO_FIX_APPLIED" }], appliedCount: 1 };
      throw new Error(`unexpected ${command}`);
    });
    render(<DiagnosticsPage backend={{ state: "connected", diagnostic: null }} workspace={{ state: "valid" }} />);
    fireEvent.click(screen.getByText("Technical details", { selector: ".d5-technical-details > summary" }));
    expect(await screen.findAllByText("CACHE_STALE")).toHaveLength(2);
    expect(invokeMock).not.toHaveBeenCalledWith("diagnostics_fix_safe", expect.anything());
    fireEvent.click(screen.getByRole("button", { name: "Check optional features" }));
    expect(await screen.findByRole("button", { name: "Review bounded cleanup" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Review bounded cleanup" }));
    expect(screen.getByRole("button", { name: "Confirm and revalidate" })).toBeDisabled();
    fireEvent.click(screen.getByRole("checkbox", { name: /I understand/ }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm and revalidate" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("diagnostics_fix_safe", { confirmation: "REVALIDATE_STALE_CACHE_MAPPINGS", expectedCount: "1" }));
    expect(await screen.findByRole("status")).toHaveTextContent("After checking again, removed 1 stale cache mappings.");
  });

  it("renders 1-click MCP auto-connect clients and invokes mcp_setup_install for all or a single client", async () => {
    const baseClients = [
      { id: "antigravity", label: "Antigravity", detected: true, configured: false, paper2execConfigured: false, autoLaunch: false, configDisplayPath: "~/.gemini/config/mcp_config.json", format: "json" },
      { id: "claude_code", label: "Claude Code", detected: true, configured: false, paper2execConfigured: false, autoLaunch: false, configDisplayPath: "~/.claude.json", format: "json" },
    ];
    let connected = false;
    invokeMock.mockImplementation(async (command: string, args?: { client?: string }) => {
      switch (command) {
        case "diagnostics_status": return statusReport;
        case "diagnostics_doctor": return { reports: [], safeFixCandidateCount: 0 };
        case "mcp_setup_status": return {
          executableAvailable: true,
          clients: baseClients.map(c => ({ ...c, configured: connected, paper2execConfigured: connected, autoLaunch: connected })),
          manualSnippetDefault: '{"mcpServers":{"dataforge":{}}}',
          manualSnippetPaper2exec: '{"mcpServers":{"dataforge-paper2exec":{}}}',
        };
        case "mcp_setup_install": {
          connected = true;
          return {
            results: [{ id: args?.client ?? "all", label: "Client", status: "installed", backupCreated: true, message: "ok" }],
            status: {
              executableAvailable: true,
              clients: baseClients.map(c => ({ ...c, configured: true, paper2execConfigured: true, autoLaunch: true })),
              manualSnippetDefault: '{"mcpServers":{"dataforge":{}}}',
              manualSnippetPaper2exec: '{"mcpServers":{"dataforge-paper2exec":{}}}',
            },
          };
        }
        default: throw new Error(`unexpected ${command}`);
      }
    });
    render(<DiagnosticsPage backend={{ state: "connected", diagnostic: null }} workspace={{ state: "valid" }} />);
    expect(await screen.findByTestId("mcp-autoconnect-section")).toBeInTheDocument();
    const claudeCard = await screen.findByTestId("mcp-client-claude_code");
    expect(claudeCard).toHaveTextContent("Claude Code");
    expect(claudeCard).not.toHaveTextContent("~/.claude.json");
    fireEvent.click(screen.getByTestId("mcp-install-all-btn"));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("mcp_setup_install", { client: "all" }));
    await waitFor(() => expect(screen.getByTestId("mcp-client-antigravity")).toHaveTextContent(/auto-launch/i));
    fireEvent.click(screen.getByTestId("mcp-install-claude_code"));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("mcp_setup_install", { client: "claude_code" }));
  });
});
