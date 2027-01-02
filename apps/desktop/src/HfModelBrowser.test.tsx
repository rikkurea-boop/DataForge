import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { HfModelBrowser } from "./HfModelBrowser";
import { hfBrowserStrings } from "./hfBrowserStrings";
import { HuggingFaceHubSearchPullPanel } from "./HuggingFaceHubPanel";
import type { StudioHfDownload, StudioHfSearchItem, StudioHfTreeResult } from "./desktopIpc";
import { LanguageProvider, languageKey, translationCatalogs, useI18n } from "./i18n";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

const sha = "a".repeat(40);
const downloadId = "b".repeat(64);
const filePath = "quants/sample-Q4_K_M.gguf";
const localDir = "/workspace/studio/hf/models/sample";
const gguf = {
  repo_id: "org/sample-gguf",
  kind: "model",
  sha,
  downloads: 1200,
  likes: 30,
  private: false,
  gated: false,
  pipeline_tag: "text-generation",
  license: "apache-2.0",
  tags: ["vi", "gguf"],
  has_safetensors: false,
  safetensors_files: [],
  unsafe_weight_files: [],
  total_safetensors_bytes: 0,
  has_gguf: true,
  gguf_files: [{ path: filePath, size: 5_000, quant: "Q4_K_M", recommended: true }],
} satisfies StudioHfSearchItem;
const safetensors = {
  ...gguf,
  repo_id: "org/sample-vision",
  downloads: 410,
  likes: 190,
  tags: ["safetensors"],
  has_safetensors: true,
  safetensors_files: ["model.safetensors"],
  total_safetensors_bytes: 1000,
  has_gguf: false,
  gguf_files: [],
  model_family_hint: "vlm",
} satisfies StudioHfSearchItem;
const mlx = {
  ...gguf,
  repo_id: "mlx-community/sample-mlx",
  downloads: 10,
  tags: ["mlx"],
  has_gguf: false,
  gguf_files: [],
} satisfies StudioHfSearchItem;
const hardwareFit = {
  fit_tier: "FULL_GPU_FIT",
  estimated_memory_bytes: 290_000_000,
  vram_bytes: 8 * 1024 ** 3,
  ram_bytes: 16 * 1024 ** 3,
  unified_memory: false,
} as const;
const tree = {
  repo_id: gguf.repo_id,
  revision: sha,
  kind: "model",
  gguf_variants: [{
    path: filePath,
    size_bytes: 5000,
    lfs_oid: null,
    quant: "Q4_K_M",
    bits_per_weight: 4.5,
    quality_tier: "balanced",
    recommended: true,
    hardware_fit: hardwareFit,
  }],
  safetensors_bundle: { files: [], total_bytes: 0, is_lora_adapter: false, hardware_fit: hardwareFit },
  config_files: [{ path: "config.json", size_bytes: 128, lfs_oid: null }],
  dataset_files: [],
  blocked_files: [{ path: "weights.bin", reason: "unsafe_weight_format" }],
} satisfies StudioHfTreeResult;

let queue: StudioHfDownload[];
const onSelectBaseModel = vi.fn<(modelIdOrPath: string) => void>();

beforeEach(() => {
  queue = [];
  let pulled = false;
  onSelectBaseModel.mockClear();
  invokeMock.mockReset();
  invokeMock.mockImplementation(async (command: string, payload?: { query?: string; repoId?: string; verifyGguf?: string }) => {
    switch (command) {
      case "local_runtime_control":
        return { phase: "unavailable" };
      case "studio_hf_status":
        return { authenticated: true, username: "model_tester", pulled_models: [], pulled_datasets: [] };
      case "studio_local_probe":
        return { system_ram_gb: 16, cuda_vram_gb: 8, apple_silicon: false, accelerator: "cuda" };
      case "studio_hf_search":
        if (payload?.query === "__trending__") return { results: [mlx, gguf] };
        return { results: [gguf, safetensors] };
      case "hf_model_tree":
        return { ...tree, repo_id: payload?.repoId ?? tree.repo_id };
      case "hf_downloads_list":
        return { downloads: queue, pulled_models: pulled ? [libraryItem()] : [], pulled_datasets: [], verified_gguf: payload?.verifyGguf };
      case "hf_download_cancel":
        queue = queue.map((download) => ({ ...download, status: "cancelled" }));
        return { ok: true, download: queue[0] };
      case "studio_hf_pull":
        pulled = true;
        return { ...libraryItem(), files: [{ path: filePath }] };
      default:
        return {};
    }
  });
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

function LanguageToggle() {
  const { language, setLanguage } = useI18n();
  return <button onClick={() => setLanguage(language === "en" ? "vi" : "en")}>Toggle test language</button>;
}

function renderPanel() {
  return render(
    <LanguageProvider><HuggingFaceHubSearchPullPanel ready onSelectBaseModel={onSelectBaseModel} /></LanguageProvider>,
  );
}

async function search() {
  const input = screen.getByPlaceholderText("e.g. Qwen2.5-0.5B-Instruct");
  fireEvent.change(input, { target: { value: "sample" } });
  fireEvent.submit(input.closest("form")!);
  const list = screen.getByRole("region", { name: "Hub results" });
  await within(list).findByText(gguf.repo_id);
  return list;
}

function renderModelWithReadmes(readmes: Record<string, string | undefined>) {
  const fallback = invokeMock.getMockImplementation()!;
  invokeMock.mockImplementation(async (command: string, payload?: { repoId: string }) => {
    if (command !== "hf_model_tree" || !payload) return fallback(command, payload);
    const readme = readmes[payload.repoId];
    return {
      ...tree,
      repo_id: payload.repoId,
      ...(readme === undefined ? {} : { readme_markdown: readme }),
    } satisfies StudioHfTreeResult;
  });
  const onPull = vi.fn(async () => undefined);
  const model = (item: StudioHfSearchItem) => (
    <LanguageProvider>
      <HfModelBrowser item={item} hardware={{}} pulling={false} onPull={onPull} />
    </LanguageProvider>
  );
  const { rerender } = render(model(gguf));
  return (item: StudioHfSearchItem) => rerender(model(item));
}

describe("Hugging Face model browser", () => {
  it("keeps English and Vietnamese browser strings in parity", () => {
    expect(Object.keys(hfBrowserStrings.vi).sort()).toEqual(Object.keys(hfBrowserStrings.en).sort());
    for (const labels of Object.values(hfBrowserStrings)) {
      expect(Object.values(labels).every((label) => label.trim().length > 0)).toBe(true);
    }
    expect(hfBrowserStrings.en).toMatchObject({
      hubResults: "Hub results",
      filterAll: "Compatible Models",
      inspectQuants: "Inspect Quants & Files",
      searchPlaceholder: "e.g. Qwen2.5-0.5B-Instruct",
      sortLabel: "Sort by",
    });
    expect(hfBrowserStrings.vi.filterAll).toBe("Các model phù hợp");
    expect(hfBrowserStrings.vi.downloadQuant).toBe("Tải bản lượng tử hóa");
  });

  it("loads live Trending in Hub order and reads pinned files only after a result is selected", async () => {
    const fallback = invokeMock.getMockImplementation()!;
    let finishTree!: (result: StudioHfTreeResult) => void;
    const treeReply = new Promise<StudioHfTreeResult>((resolve) => { finishTree = resolve; });
    invokeMock.mockImplementation((command: string, payload: unknown) => (
      command === "hf_model_tree" ? treeReply : fallback(command, payload)
    ));
    renderPanel();
    expect(invokeMock).toHaveBeenCalledWith("studio_hf_search", {
      query: "__trending__", kind: "model", limit: 40, safetensorsOnly: false,
    });
    const list = within(screen.getByRole("region", { name: "Hub results" }));
    expect(await list.findByText(mlx.repo_id)).toBeVisible();
    expect(list.getAllByText(/^(mlx-community|org)\//).map((item) => item.textContent))
      .toEqual([mlx.repo_id, gguf.repo_id]);
    expect(list.queryByRole("button", { pressed: true })).not.toBeInTheDocument();
    expect(invokeMock).not.toHaveBeenCalledWith("hf_model_tree", expect.anything());

    const row = list.getByRole("button", { name: /sample-gguf/ });
    fireEvent.click(row);
    expect(row).toHaveAttribute("aria-pressed", "true");
    expect(invokeMock).toHaveBeenCalledWith("hf_model_tree", expect.objectContaining({
      repoId: gguf.repo_id, revision: sha, kind: "model",
    }));
    const inspector = within(screen.getByRole("region", { name: "Inspect Quants & Files" }));
    expect(inspector.getByRole("status")).toHaveTextContent("Reading pinned repository files…");
    expect(inspector.queryByRole("option", { name: /Q4_K_M/ })).not.toBeInTheDocument();
    await act(async () => finishTree(tree));
    expect(inspector.queryByRole("status")).not.toBeInTheDocument();
    expect(inspector.getByLabelText("Quantization or safe bundle")).toBeVisible();
    expect(inspector.getByRole("option", { name: /Q4_K_M/ })).toBeInTheDocument();
  });

  it("shows Qwen, Meta, and Google SVG brand marks in live results and selected model details", async () => {
    const models = [
      { repoId: "Qwen/Qwen2.5-7B-Instruct-GGUF", brand: "qwen" },
      { repoId: "bartowski/Llama-3.2-3B-Instruct-GGUF", brand: "meta" },
      { repoId: "bartowski/google_gemma-3-4b-it-GGUF", brand: "google" },
    ];
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((command: string, payload: unknown) => command === "studio_hf_search"
      ? Promise.resolve({ results: models.map(({ repoId }) => ({ ...gguf, repo_id: repoId })) })
      : fallback(command, payload));
    renderPanel();
    const list = within(screen.getByRole("region", { name: "Hub results" }));
    for (const { repoId, brand } of models) {
      const row = (await list.findByText(repoId)).closest("button")!;
      expect(row.querySelector(`[data-brand="${brand}"] svg`)).toBeInTheDocument();
      fireEvent.click(row);
      const inspector = screen.getByRole("region", { name: "Inspect Quants & Files" });
      expect(inspector.querySelector(`[data-brand="${brand}"] svg`)).toBeInTheDocument();
      await within(inspector).findByLabelText("Quantization or safe bundle");
    }
  });

  it.each([
    { avatarDataUrl: "data:image/png;base64,iVBORw0KGgo=", safe: true },
    { avatarDataUrl: "data:image/svg+xml;base64,PHN2Zz4=", safe: false },
    { avatarDataUrl: "https://evil.test/x.png", safe: false },
  ])("accepts only safe author avatars ($avatarDataUrl)", async ({ avatarDataUrl, safe }) => {
    const repoId = "Qwen/sample-avatar";
    const item = { ...gguf, repo_id: repoId, avatar_data_url: avatarDataUrl } satisfies StudioHfSearchItem;
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string, payload: unknown) => command === "studio_hf_search"
      ? { results: [gguf, item] }
      : fallback(command, payload));
    renderPanel();
    const list = await search();
    const row = within(list).getByText(repoId).closest("button")!;
    fireEvent.click(row);
    const inspector = screen.getByRole("region", { name: "Inspect Quants & Files" });
    await within(inspector).findByLabelText("Quantization or safe bundle");
    for (const container of [row, inspector]) {
      const avatar = container.querySelector('[data-brand="qwen"]');
      expect(avatar).toBeInTheDocument();
      if (safe) {
        expect(avatar?.querySelector("img")).toHaveAttribute("src", avatarDataUrl);
        expect(avatar?.querySelector("svg")).toBeNull();
      } else {
        expect(avatar?.querySelector("img")).toBeNull();
        expect(avatar?.querySelector("svg")).toBeInTheDocument();
      }
    }
  });

  it("debounces realtime search until typing pauses", async () => {
    vi.useFakeTimers();
    renderPanel();
    const input = screen.getByPlaceholderText("e.g. Qwen2.5-0.5B-Instruct");
    expect(screen.queryByRole("button", { name: /^Search$/ })).not.toBeInTheDocument();
    invokeMock.mockClear();

    fireEvent.change(input, { target: { value: "sam" } });
    await act(async () => vi.advanceTimersByTimeAsync(100));
    fireEvent.change(input, { target: { value: "  sample  " } });
    await act(async () => vi.advanceTimersByTimeAsync(199));
    expect(invokeMock).not.toHaveBeenCalledWith("studio_hf_search", expect.anything());

    await act(async () => vi.advanceTimersByTimeAsync(1));
    expect(invokeMock.mock.calls.filter(([command]) => command === "studio_hf_search")).toEqual([
      ["studio_hf_search", { query: "sample", kind: "model", limit: 20, safetensorsOnly: false }],
    ]);
    const list = within(screen.getByRole("region", { name: "Hub results" }));
    expect(list.getByText(safetensors.repo_id)).toBeVisible();
  });

  it("searches immediately on form submission and returns to live Trending when cleared", async () => {
    vi.useFakeTimers();
    renderPanel();
    const input = screen.getByPlaceholderText("e.g. Qwen2.5-0.5B-Instruct");
    const list = within(screen.getByRole("region", { name: "Hub results" }));
    await act(async () => {
      fireEvent.change(input, { target: { value: "sample" } });
      fireEvent.submit(input.closest("form")!);
      expect(invokeMock).toHaveBeenLastCalledWith("studio_hf_search", {
        query: "sample", kind: "model", limit: 20, safetensorsOnly: false,
      });
    });
    expect(list.getByText(safetensors.repo_id)).toBeVisible();
    invokeMock.mockClear();
    await act(async () => vi.advanceTimersByTimeAsync(200));
    expect(invokeMock).not.toHaveBeenCalledWith("studio_hf_search", expect.anything());

    await act(async () => fireEvent.click(screen.getByRole("button", { name: "Clear search" })));
    expect(input).toHaveValue("");
    expect(invokeMock).toHaveBeenCalledWith("studio_hf_search", {
      query: "__trending__", kind: "model", limit: 40, safetensorsOnly: false,
    });
    expect(list.getByText(mlx.repo_id)).toBeVisible();
    expect(list.queryByText(safetensors.repo_id)).not.toBeInTheDocument();
  });

  it.each(["typing", "kind"])("ignores an older live search reply after a %s change", async (change) => {
    vi.useFakeTimers();
    const dataset = { ...gguf, kind: "dataset", repo_id: "org/sample-dataset" } satisfies StudioHfSearchItem;
    const fallback = invokeMock.getMockImplementation()!;
    let finishTrending!: (result: { results: StudioHfSearchItem[] }) => void;
    const trendingReply = new Promise<{ results: StudioHfSearchItem[] }>((resolve) => { finishTrending = resolve; });
    invokeMock.mockImplementation((command: string, payload?: { query?: string; kind?: string }) => {
      if (command === "studio_hf_search" && payload?.query === "__trending__") {
        return payload.kind === "dataset" ? Promise.resolve({ results: [dataset] }) : trendingReply;
      }
      return fallback(command, payload);
    });
    renderPanel();
    const list = within(screen.getByRole("region", { name: "Hub results" }));
    if (change === "typing") {
      fireEvent.change(screen.getByPlaceholderText("e.g. Qwen2.5-0.5B-Instruct"), { target: { value: "sample" } });
    } else {
      await act(async () => fireEvent.change(screen.getByRole("combobox", { name: "Type" }), { target: { value: "dataset" } }));
      expect(list.getByText(dataset.repo_id)).toBeVisible();
    }

    await act(async () => finishTrending({ results: [mlx] }));
    expect(list.queryByText(mlx.repo_id)).not.toBeInTheDocument();
    await act(async () => vi.advanceTimersByTimeAsync(200));
    expect(list.getByText(change === "typing" ? gguf.repo_id : dataset.repo_id)).toBeVisible();
  });

  it.each([
    { kind: "dataset", hubKind: "dataset", item: { ...gguf, kind: "dataset", repo_id: "org/sample-dataset" } },
    { kind: "lora", hubKind: "model", item: { ...safetensors, repo_id: "org/sample-adapter", tags: ["lora"] } },
  ] as const)("respects the $kind kind when browsing the Hub", async ({ kind, hubKind, item }) => {
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string, payload: unknown) => command === "studio_hf_search"
      ? { results: [gguf, item] }
      : fallback(command, payload));
    renderPanel();
    fireEvent.change(screen.getByRole("combobox", { name: "Type" }), { target: { value: kind } });
    expect(invokeMock).toHaveBeenCalledWith("studio_hf_search", {
      query: "__trending__", kind: hubKind, limit: 40, safetensorsOnly: false,
    });
    const list = within(screen.getByRole("region", { name: "Hub results" }));
    expect(await list.findByText(item.repo_id)).toBeVisible();
    expect(list.queryByText(gguf.repo_id)).toBeNull();
  });

  it("filters safe results and sorts by downloads, likes, and smallest weight size", async () => {
    renderPanel();
    for (const name of ["Compatible Models", "GGUF", "Safetensors", "VLM", "Whisper", "Vietnamese"]) {
      expect(screen.getByRole("button", { name })).toBeVisible();
    }
    expect(screen.getByRole("button", { name: "Compatible Models" })).toHaveAttribute("aria-pressed", "true");
    const list = await search();
    const repoOrder = () => within(list).getAllByText(/^org\/sample-/).map((element) => element.textContent);
    const sort = screen.getByRole("combobox", { name: "Sort by" });
    expect(sort).toHaveDisplayValue("Downloads");
    expect(repoOrder()).toEqual([gguf.repo_id, safetensors.repo_id]);
    fireEvent.change(sort, { target: { value: "likes" } });
    expect(repoOrder()).toEqual([safetensors.repo_id, gguf.repo_id]);
    fireEvent.change(sort, { target: { value: "downloads" } });
    expect(repoOrder()).toEqual([gguf.repo_id, safetensors.repo_id]);
    fireEvent.change(sort, { target: { value: "smallest" } });
    expect(repoOrder()).toEqual([safetensors.repo_id, gguf.repo_id]);
    fireEvent.click(screen.getByRole("button", { name: "GGUF" }));
    expect(repoOrder()).toEqual([gguf.repo_id]);
    fireEvent.click(screen.getByRole("button", { name: "VLM" }));
    expect(repoOrder()).toEqual([safetensors.repo_id]);
    fireEvent.click(screen.getByRole("button", { name: "Vietnamese" }));
    expect(repoOrder()).toEqual([gguf.repo_id]);
  });

  it("opens a selected result, downloads its pinned quant, and imports into Impact", async () => {
    renderPanel();
    const list = await search();
    expect(await screen.findByText("VRAM 8.00 GiB")).toBeVisible();
    fireEvent.click(within(list).getByRole("button", { name: /sample-gguf/ }));
    const inspector = screen.getByRole("region", { name: "Inspect Quants & Files" });
    const quantSelect = await within(inspector).findByLabelText("Quantization or safe bundle");
    expect((quantSelect as HTMLSelectElement).options[0].text).toContain("Q4_K_M");
    expect(within(inspector).getByText("Fits in GPU memory")).toHaveAttribute("data-fit-tier", "FULL_GPU_FIT");
    expect(within(inspector).getByText("Blocked files (1)")).toBeVisible();
    expect(within(inspector).getByRole("link", { name: /Open on Web/ })).toHaveAttribute(
      "href",
      `https://huggingface.co/${gguf.repo_id}`,
    );
    expect(invokeMock).toHaveBeenCalledWith("hf_model_tree", {
      repoId: gguf.repo_id, revision: sha, kind: "model", ramMb: 16384, vramMb: 8192, unified: false,
    });
    fireEvent.click(within(inspector).getByRole("button", { name: /^Download Quant/ }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_hf_pull", {
      repoId: gguf.repo_id, revision: sha, kind: "model", files: filePath,
    }));
    fireEvent.click(await within(inspector).findByRole("button", { name: "Import to Forge Impact" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("impact_import_artifact", { path: localDir + "/" + filePath }));
  });

  it("renders README headings, lists, and inline formatting with plain-text links", async () => {
    renderModelWithReadmes({
      [gguf.repo_id]: "# Title\n\n## Highlights\n- Fast\n\nUse **bold** and `code`.\n\nSee [docs](https://example.com).",
    });

    const card = await screen.findByTestId("hf-readme-card");
    const readme = within(card);
    expect(readme.getByRole("heading", { level: 5, name: "Title" })).toBeVisible();
    expect(readme.getByRole("heading", { level: 5, name: "Highlights" })).toBeVisible();
    expect(readme.getByRole("listitem")).toHaveTextContent(/^Fast$/);
    expect(card.querySelector("strong")).toHaveTextContent(/^bold$/);
    expect(card.querySelector("code")).toHaveTextContent(/^code$/);
    expect(readme.getByText("See docs.")).toBeVisible();
    expect(card.querySelector("a")).toBeNull();
  });

  it("strips raw HTML, comments, and badges from the README", async () => {
    renderModelWithReadmes({
      [gguf.repo_id]: [
        "Safe README text",
        "<script>alert(1)</script>",
        "<img src=x onerror=alert(1)>",
        '<a href="https://example.com">Raw link</a>',
        "<!-- secret -->",
        "![badge](https://example.com/badge.svg)",
        "[![linked badge](https://example.com/badge.svg)](https://example.com)",
      ].join("\n\n"),
    });

    const card = await screen.findByTestId("hf-readme-card");
    expect(within(card).getByText("Safe README text")).toBeVisible();
    expect(card.querySelector("script, img, a")).toBeNull();
    expect(card).not.toHaveTextContent(/<\/?(?:script|img|a)\b|secret|badge/);
  });

  it("previews ten README blocks, toggles the full text, and resets on model change", async () => {
    const firstBlocks = Array.from({ length: 12 }, (_, index) => `First model block ${index + 1}`);
    const secondBlocks = Array.from({ length: 11 }, (_, index) => `Second model block ${index + 1}`);
    const rerenderModel = renderModelWithReadmes({
      [gguf.repo_id]: firstBlocks.join("\n\n"),
      [safetensors.repo_id]: secondBlocks.join("\n\n"),
    });
    const blockTexts = (card: HTMLElement) => Array.from(
      card.querySelectorAll(".hf-readme-body > *"), (block) => block.textContent,
    );

    const firstCard = await screen.findByTestId("hf-readme-card");
    const firstReadme = within(firstCard);
    const expand = firstReadme.getByRole("button", { name: "Show full README" });
    expect(expand).toHaveAttribute("aria-expanded", "false");
    expect(blockTexts(firstCard)).toEqual(firstBlocks.slice(0, 10));

    fireEvent.click(expand);
    const collapse = firstReadme.getByRole("button", { name: "Show less" });
    expect(collapse).toHaveAttribute("aria-expanded", "true");
    expect(blockTexts(firstCard)).toEqual(firstBlocks);

    fireEvent.click(collapse);
    expect(blockTexts(firstCard)).toEqual(firstBlocks.slice(0, 10));
    fireEvent.click(firstReadme.getByRole("button", { name: "Show full README" }));
    rerenderModel(safetensors);

    await screen.findByText(secondBlocks[0]);
    const secondCard = screen.getByTestId("hf-readme-card");
    expect(within(secondCard).getByRole("button", { name: "Show full README" }))
      .toHaveAttribute("aria-expanded", "false");
    expect(blockTexts(secondCard)).toEqual(secondBlocks.slice(0, 10));
  });

  it.each([
    { variant: "empty", markdown: "" },
    { variant: "omitted", markdown: undefined },
  ])("hides the README card when readme_markdown is $variant", async ({ markdown }) => {
    renderModelWithReadmes({ [gguf.repo_id]: markdown });
    expect(await screen.findByRole("heading", { name: "Repository files" })).toBeVisible();
    expect(screen.queryByTestId("hf-readme-card")).not.toBeInTheDocument();
  });

  it("shows progress and cancels a queued download in the Downloads tab", async () => {
    queue = [{
      download_id: downloadId, status: "downloading", repo_id: gguf.repo_id,
      file: filePath, downloaded_bytes: 1024, total_bytes: 2048,
    }];
    renderPanel();
    fireEvent.click(screen.getByRole("tab", { name: /^Downloads/ }));
    const downloads = within(screen.getByRole("region", { name: "Download Queue" }));
    expect(await downloads.findByText("1.0 KiB / 2.0 KiB (50%)")).toBeVisible();
    fireEvent.click(downloads.getByRole("button", { name: "Cancel" }));
    expect(invokeMock).toHaveBeenCalledWith("hf_download_cancel", { downloadId, cleanupPartial: true });
    expect(await downloads.findByText("Cancelled")).toBeVisible();
    expect(downloads.queryByRole("button", { name: "Cancel" })).toBeNull();
  });

  it("uses the verified library paths in the Library tab for base model selection and Impact", async () => {
    const path = libraryItem().base_model_path;
    mockLibrary([libraryItem()]);
    renderPanel();
    await waitFor(() => expect(screen.getByRole("tab", { name: "Library (1)" })).toBeVisible());
    fireEvent.click(screen.getByRole("tab", { name: "Library (1)" }));
    const library = within(await screen.findByRole("region", { name: "Pulled Library" }));
    fireEvent.click(library.getByRole("button", { name: "Use as base model" }));
    await waitFor(() => expect(onSelectBaseModel).toHaveBeenCalledWith(path));
    fireEvent.click(library.getByRole("button", { name: "Import to Forge Impact" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("impact_import_artifact", { path }));
  });

  it("keeps search and the pinned pull available with older or rejected probe and queue replies", async () => {
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string, payload: unknown) => {
      if (command === "studio_local_probe") return {};
      if (command === "hf_downloads_list") throw new Error("Unavailable");
      return fallback(command, payload);
    });
    renderPanel();
    expect(screen.getByText("Memory information unavailable")).toBeVisible();
    const list = await search();
    fireEvent.click(within(list).getByRole("button", { name: /sample-gguf/ }));
    const inspector = within(screen.getByRole("region", { name: "Inspect Quants & Files" }));
    await inspector.findByLabelText("Quantization or safe bundle");
    fireEvent.click(await inspector.findByRole("button", { name: /^Download Quant/ }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_hf_pull", {
      repoId: gguf.repo_id, revision: sha, kind: "model", files: filePath,
    }));
  });
});

describe("Local model library", () => {
  it("imports via the native picker with no path from the webview", async () => {
    const fallback = invokeMock.getMockImplementation()!;
    let added = false;
    invokeMock.mockImplementation(async (command: string, payload?: Record<string, string>) => {
      if (command === "hf_import_gguf") {
        added = true;
        return { local_dir: localDir };
      }
      if (command === "hf_downloads_list" && added) return {
        downloads: [], pulled_datasets: [], pulled_models: [{
          repo_id: "", revision: "", local_dir: localDir, total_bytes: 300,
          base_model_path: localDir + "/local-test.gguf",
          gguf_origin: { source: "unknown", repo_id: null, revision: null, base_models: [],
            file_count: 1, files: [{ filename: "local-test.gguf", sha256: "3".repeat(64) }] },
        }],
      };
      return fallback(command, payload);
    });
    renderPanel();
    fireEvent.click(await screen.findByRole("tab", { name: "Library (0)" }));
    fireEvent.click(screen.getByRole("button", { name: "Import local GGUF" }));
    const toggle = await screen.findByText(hfBrowserStrings.en.provenance);
    fireEvent.click(toggle);
    expect(screen.getByText(hfBrowserStrings.en.unknownSource)).toBeVisible();
    expect(screen.getByText("3".repeat(64))).toBeVisible();
    const picked = invokeMock.mock.calls.find(([name]) => name === "hf_import_gguf");
    expect(picked?.[1]).toBeUndefined();
  });

  it("never substitutes a different quant for a missing linked file", async () => {
    render(
      <LanguageProvider><HfModelBrowser item={{ ...gguf, linked_file: "missing.gguf" }}
        hardware={{}} pulling={false} onPull={vi.fn()} /></LanguageProvider>,
    );
    expect(await screen.findByRole("alert")).toHaveTextContent(hfBrowserStrings.en.missingQuant);
    expect(screen.queryByRole("combobox")).toBeNull();
  });
});

describe("GGUF preflight", () => {
  it.each(["disk", "memory", "unknown"])("distinguishes %s constraints", async (scenario) => {
    const selected = {
      ...tree.gguf_variants[0], size_bytes: scenario === "unknown" ? 0 : 5000,
      hardware_fit: { ...hardwareFit, fit_tier: scenario === "memory" ? "TOO_LARGE" : "UNKNOWN" },
    };
    invokeMock.mockResolvedValue({ ...tree, gguf_variants: [selected], free_disk_bytes: scenario === "disk" ? 0 : null });
    render(<LanguageProvider><HfModelBrowser item={{ ...gguf, license: "" }}
      hardware={{}} pulling={false} onPull={vi.fn()} /></LanguageProvider>);
    const region = within(await screen.findByRole("region", { name: hfBrowserStrings.en.beforeDownload }));
    expect(region.getByText(sha)).toBeVisible();
    expect(region.getByText(hfBrowserStrings.en.trainingSeparate)).toBeVisible();
    const button = screen.getByRole("button", { name: /^Download Quant/ });
    if (scenario === "disk") {
      expect(region.getByRole("alert")).toHaveTextContent(hfBrowserStrings.en.diskLow);
      expect(button).toBeDisabled();
    } else if (scenario === "memory") {
      expect(region.getByText(hfBrowserStrings.en.memoryLow)).toBeVisible();
      expect(button).toBeEnabled();
    } else {
      expect(region.getByText(/File size: Unknown/)).toBeVisible();
      expect(region.getByText(/License: Unknown/)).toBeVisible();
      expect(region.getByText(/4,096 tokens: Unknown/)).toBeVisible();
    }
  });
});

describe("Optional engine in the model library", () => {
  it("does not start a missing engine or prevent local import", async () => {
    renderPanel();
    fireEvent.click(await screen.findByRole("tab", { name: "Library (0)" }));
    expect(await screen.findByText(/Optional engine not installed/)).toBeVisible();
    expect(screen.getByRole("button", { name: "Import local GGUF" })).toBeEnabled();
    expect(screen.queryByRole("button", { name: "Start engine check" })).toBeNull();
    expect(invokeMock).not.toHaveBeenCalledWith("local_runtime_control", { action: "start" });
  });

  it("only sends fixed start and stop requests, never a renderer-supplied file", async () => {
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string, payload?: { action?: string }) =>
      command === "local_runtime_control" ? { phase: payload?.action === "start" ? "ready" : "stopped",
        build: "fixture-1" } : fallback(command, payload));
    renderPanel();
    fireEvent.click(await screen.findByRole("tab", { name: "Library (0)" }));
    fireEvent.click(await screen.findByRole("button", { name: "Start engine check" }));
    expect(await screen.findByText(/fixture-1 · Ready/)).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Stop engine" }));
    expect(await screen.findByText(/fixture-1 · Stopped/)).toBeVisible();
    expect(invokeMock).toHaveBeenCalledWith("local_runtime_control", { action: "start" });
    expect(invokeMock).toHaveBeenCalledWith("local_runtime_control", { action: "stop" });
  });
});

const q8 = "quants/sample-Q8_0.gguf";
function libraryItem(name = filePath) {
  const dir = localDir + (name === q8 ? "-q8" : "");
  const id = (name === q8 ? "8" : "4").repeat(64);
  return {
    repo_id: gguf.repo_id, kind: "model", revision: sha, local_dir: dir,
    base_model_path: dir + "/" + name, artifact_path: dir + "/" + name,
    file_count: 1, total_bytes: 5000, gguf_verify_id: id,
    gguf_origin: { source: "hub", repo_id: gguf.repo_id, revision: sha, base_models: [] as string[],
      file_count: 1, files: [{ filename: name, sha256: id }] },
  };
}

function mockLibrary(rows: ReturnType<typeof libraryItem>[], target?: string, recheck = rows) {
  const fallback = invokeMock.getMockImplementation()!;
  invokeMock.mockImplementation(async (command: string, payload?: { verifyGguf?: string }) => {
    if (command === "studio_hf_search" && target) return { results: [{ ...gguf, linked_file: target }] };
    if (command === "hf_model_tree") return { ...tree, gguf_variants: [
      ...tree.gguf_variants, { ...tree.gguf_variants[0], path: q8, quant: "Q8_0", recommended: false },
    ] };
    if (command === "hf_downloads_list") return {
      downloads: [], pulled_datasets: [], verified_gguf: payload?.verifyGguf,
      pulled_models: payload?.verifyGguf ? recheck.filter((row) => row.gguf_verify_id === payload.verifyGguf) : rows,
    };
    return fallback(command, payload);
  });
}

async function openLinked(target: string) {
  renderPanel();
  const input = screen.getByPlaceholderText("e.g. Qwen2.5-0.5B-Instruct");
  fireEvent.change(input, { target: { value: "https://huggingface.co/" + gguf.repo_id + "/resolve/main/" + target } });
  fireEvent.submit(input.closest("form")!);
  if (target === "missing.gguf") await screen.findByText(hfBrowserStrings.en.missingQuant);
  else await screen.findByRole("region", { name: hfBrowserStrings.en.beforeDownload });
}

describe("Exact GGUF selection", () => {
  it.each([filePath, "missing.gguf"])("never restores cached Q8 for %s", async (target) => {
    mockLibrary([libraryItem(q8)], target);
    await openLinked(target);
    expect(screen.queryByRole("button", { name: "Use as base model" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Import to Forge Impact" })).toBeNull();
    expect(screen.queryByText(hfBrowserStrings.en.downloaded)).toBeNull();
    if (target === "missing.gguf") expect(screen.getByRole("button", { name: "Download" })).toBeDisabled();
  });

  it("restores only the matching Hub snapshot and rechecks both actions offline", async () => {
    const exact = libraryItem();
    mockLibrary([libraryItem(q8), exact], filePath);
    await openLinked(filePath);
    fireEvent.click(screen.getByRole("button", { name: "Use as base model" }));
    await waitFor(() => expect(onSelectBaseModel).toHaveBeenCalledWith(exact.base_model_path));
    fireEvent.click(screen.getByRole("button", { name: "Import to Forge Impact" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("impact_import_artifact", { path: exact.artifact_path }));
    expect(invokeMock.mock.calls.filter(([name, payload]) =>
      name === "hf_downloads_list" && payload?.verifyGguf === exact.gguf_verify_id)).toHaveLength(2);
    expect(invokeMock).not.toHaveBeenCalledWith("studio_hf_pull", expect.anything());
  });

  it("does not use an inconsistent source, kind, pin, or path", async () => {
    const exact = libraryItem();
    mockLibrary([
      { ...exact, kind: "dataset" }, { ...exact, revision: "b".repeat(40) },
      { ...exact, gguf_origin: { ...exact.gguf_origin, repo_id: "other/model" } },
      { ...exact, artifact_path: libraryItem(q8).artifact_path },
    ], filePath);
    await openLinked(filePath);
    expect(screen.queryByRole("button", { name: "Use as base model" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Import to Forge Impact" })).toBeNull();
  });

  it("fails closed when the library changed since display", async () => {
    mockLibrary([libraryItem()], filePath, [libraryItem(q8)]);
    await openLinked(filePath);
    fireEvent.click(screen.getByRole("button", { name: "Use as base model" }));
    expect(await screen.findByRole("alert")).toBeVisible();
    expect(onSelectBaseModel).not.toHaveBeenCalled();
  });

  it("drops previous actions on a quant change and restores only the matching selection", async () => {
    const rows: ReturnType<typeof libraryItem>[] = [];
    mockLibrary(rows);
    renderPanel();
    fireEvent.click(within(await search()).getByRole("button", { name: /sample-gguf/ }));
    await screen.findByRole("region", { name: hfBrowserStrings.en.beforeDownload });
    const select = screen.getByLabelText("Quantization or safe bundle");
    rows.push(libraryItem());
    fireEvent.click(screen.getByRole("button", { name: /^Download Quant/ }));
    await screen.findByRole("button", { name: "Use as base model" });
    fireEvent.change(select, { target: { value: "gguf:" + q8 } });
    expect(screen.queryByRole("button", { name: "Use as base model" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Import to Forge Impact" })).toBeNull();
    fireEvent.change(select, { target: { value: "gguf:" + filePath } });
    expect(screen.getByRole("button", { name: "Use as base model" })).toBeVisible();
  });

  it("redacts provenance and filename previews without changing the path or digest", async () => {
    const marker = "hf_" + "S".repeat(24);
    const row = libraryItem(marker + ".gguf");
    row.repo_id = row.gguf_origin.repo_id = "owner/" + marker;
    row.gguf_origin.base_models = ["parent/" + marker];
    mockLibrary([row]);
    renderPanel();
    fireEvent.click(await screen.findByRole("tab", { name: "Library (1)" }));
    fireEvent.click(await screen.findByText(hfBrowserStrings.en.provenance));
    expect(document.body.textContent).not.toContain(marker);
    expect(screen.getByText(row.gguf_origin.files[0].sha256)).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Use as base model" }));
    await waitFor(() => expect(onSelectBaseModel).toHaveBeenCalledWith(row.base_model_path));
  });

  it("ignores a successful recheck arriving after the user changed quant", async () => {
    const row = libraryItem();
    mockLibrary([row, libraryItem(q8)]);
    const from = invokeMock.getMockImplementation()!;
    let finish!: () => void;
    const wait = new Promise<void>((resolve) => { finish = resolve; });
    invokeMock.mockImplementation(async (command: string, payload?: { verifyGguf?: string }) => {
      if (command === "hf_downloads_list" && payload?.verifyGguf) await wait;
      return from(command, payload);
    });
    renderPanel();
    fireEvent.click(within(await search()).getByRole("button", { name: /sample-gguf/ }));
    fireEvent.click(await screen.findByRole("button", { name: "Use as base model" }));
    fireEvent.change(screen.getByLabelText("Quantization or safe bundle"), { target: { value: "gguf:" + q8 } });
    await act(async () => finish());
    expect(onSelectBaseModel).not.toHaveBeenCalled();
  });
});

describe("Read-only model library fallbacks", () => {
  it.each(["directory", "legacy", "legacy-with-paths"])("blocks both actions for %s rows", async (variant) => {
    const from = invokeMock.getMockImplementation()!;
    const row = variant === "legacy-with-paths" ? libraryItem()
      : { kind: "model", repo_id: gguf.repo_id, revision: sha, local_dir: localDir, total_bytes: 5000 };
    const list = { downloads: [], pulled_models: [row], pulled_datasets: [] };
    invokeMock.mockImplementation(async (command: string, payload: unknown) => {
      if (command === "studio_hf_status") return list;
      if (command === "hf_downloads_list") {
        if (variant === "directory") return list;
        throw new Error("Index unavailable");
      }
      return from(command, payload);
    });
    renderPanel();
    const tab = await screen.findByRole("tab", { name: "Library (1)" });
    fireEvent.click(within(await search()).getByRole("button", { name: /sample-gguf/ }));
    await screen.findByRole("region", { name: hfBrowserStrings.en.beforeDownload });
    expect(screen.queryByRole("button", { name: "Use as base model" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Import to Forge Impact" })).toBeNull();
    fireEvent.click(tab);
    expect(screen.getByText(gguf.repo_id)).toBeVisible();
    expect(screen.queryByRole("button", { name: "Use as base model" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Import to Forge Impact" })).toBeNull();
    expect(onSelectBaseModel).not.toHaveBeenCalled();
    expect(invokeMock).not.toHaveBeenCalledWith("impact_import_artifact", expect.anything());
  });
});

describe("Optional engine recovery", () => {
  it("retries unknown status on tab open and recovers Stop without starting a second process", async () => {
    vi.useFakeTimers();
    const from = invokeMock.getMockImplementation()!;
    let polls = 0;
    invokeMock.mockImplementation(async (command: string, payload?: { action?: string }) => {
      if (command !== "local_runtime_control") return from(command, payload);
      if (payload?.action === "status" && ++polls === 1) throw new Error("Transient failure");
      return { phase: "ready", build: "test" };
    });
    renderPanel();
    await act(async () => fireEvent.click(screen.getByRole("tab", { name: "Library (0)" })));
    expect(screen.getByText(/Status unavailable/)).toBeVisible();
    expect(screen.queryByRole("button", { name: "Start engine check" })).toBeNull();
    await act(async () => vi.advanceTimersByTimeAsync(1000));
    expect(polls).toBe(2);
    expect(screen.getByRole("button", { name: "Stop engine" })).toBeEnabled();
    expect(invokeMock).not.toHaveBeenCalledWith("local_runtime_control", { action: "start" });
  });

  it("retains Stop on a failed status check, then retries the poll", async () => {
    vi.useFakeTimers();
    const fallback = invokeMock.getMockImplementation()!;
    let polls = 0;
    invokeMock.mockImplementation(async (command: string, payload?: { action?: string }) => {
      if (command !== "local_runtime_control") return fallback(command, payload);
      if (payload?.action === "start") return { phase: "loading" };
      if (++polls === 2) throw new Error("status interrupted");
      return { phase: polls === 3 ? "ready" : "stopped" };
    });
    renderPanel();
    await act(async () => fireEvent.click(screen.getByRole("tab", { name: "Library (0)" })));
    await act(async () => fireEvent.click(screen.getByRole("button", { name: "Start engine check" })));
    await act(async () => vi.advanceTimersByTimeAsync(1000));
    expect(screen.getByRole("button", { name: "Stop engine" })).toBeEnabled();
    await act(async () => vi.advanceTimersByTimeAsync(1000));
    expect(screen.getByText(/· Ready/)).toBeVisible();
    await act(async () => fireEvent.click(screen.getByRole("button", { name: "Stop engine" })));
    expect(screen.getByRole("button", { name: "Start engine check" })).toBeVisible();
  });
});

describe("Offline chat compatibility", () => {
  const labels = hfBrowserStrings.en;
  const preset = "smollm2-135m-instruct-b13171-linux-cpu-v1";
  const digest = "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d";

  function reference() {
    const row = libraryItem();
    row.gguf_origin.files[0].sha256 = digest;
    row.total_bytes = 105454432;
    return row;
  }

  async function check(report?: unknown, language: "en" | "vi" = "en") {
    const row = reference();
    mockLibrary([row], undefined, [Object.assign({}, row, { chat_preflight: report })]);
    const copy = hfBrowserStrings[language];
    // The test host may not expose Web Storage. Seed just the provider's language.
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => key === languageKey ? language : null,
      setItem: vi.fn(),
    });
    try {
      renderPanel();
      fireEvent.click(await screen.findByRole("tab", { name: copy.libraryTab + " (1)" }));
      fireEvent.click(await screen.findByRole("button", { name: copy.checkChat }));
    } finally {
      vi.unstubAllGlobals();
    }
  }

  it.each(["en", "vi"] as const)("reports only a matching profile, not a launch (%s)", async (lang) => {
    await check({ profile: preset, result: "compatible", model_sha256: digest }, lang);
    expect(await screen.findByText(hfBrowserStrings[lang].chatMatch)).toBeVisible();
    expect(onSelectBaseModel).not.toHaveBeenCalled();
    expect(invokeMock.mock.calls.some(([name, args]) => name === "studio_hf_pull"
      || name === "impact_import_artifact" || args?.action === "start")).toBe(false);
  });

  it.each([
    undefined,
    { result: "compatible", model_sha256: digest, profile: "other" },
    { result: "compatible", model_sha256: "0".repeat(64), profile: preset },
    { result: "unexpected raw marker", model_sha256: digest, profile: preset },
  ])("keeps unrecognized or stale evidence unknown", async (report) => {
    await check(report);
    expect(await screen.findByText(labels.chatUnknown)).toBeVisible();
    expect(screen.queryByText(labels.chatMatch)).toBeNull();
    expect(document.body.textContent).not.toContain("unexpected raw marker");
  });

  it.each(["en", "vi"] as const)("keeps Run disabled after an exact file match (%s)", async (lang) => {
    await check({ profile: preset, result: "compatible", model_sha256: digest }, lang);
    const copy = hfBrowserStrings[lang];
    const card = within(await screen.findByRole("region", { name: copy.runReadiness }));
    expect(card.getByText(filePath)).toBeVisible();
    expect(card.getByText(digest)).toBeVisible();
    expect(card.getByText(/100\.6 MiB/)).toBeVisible();
    expect(card.getByText(copy.referenceContext)).toBeVisible();
    expect(card.getByText(/16\.00 GiB/)).toBeVisible();
    const run = card.getByRole("button", { name: copy.runModel });
    expect(run).toBeDisabled();
    expect(run).toHaveAccessibleDescription(copy.runUnavailable);
    expect(invokeMock).toHaveBeenCalledWith("hf_downloads_list", { verifyGguf: reference().gguf_verify_id });
    expect(invokeMock.mock.calls.some(([, args]) => args?.action === "start")).toBe(false);
  });

  it.each(["en", "vi"] as const)("shows an inert chat shell only for the verified row (%s)", async (lang) => {
    await check({ profile: preset, result: "compatible", model_sha256: digest }, lang);
    const copy = hfBrowserStrings[lang];
    const card = within(await screen.findByRole("region", { name: copy.runReadiness }));
    const summary = card.getByText(copy.chatPreview);
    const before = invokeMock.mock.calls.length;
    fireEvent.click(summary);
    const chat = within(card.getByRole("region", { name: copy.chatPreview + " · " + filePath }));
    expect(chat.getByText("df-" + digest)).toBeVisible();
    expect(chat.queryByText(/512|4[.,]096|16[.,]00 GiB/)).toBeNull();
    expect(chat.getAllByText(lang === "vi" ? "Chưa rõ" : "Unknown")).toHaveLength(3);
    expect(chat.getByRole("textbox")).toBeDisabled();
    const buttons = chat.getAllByRole("button");
    expect(buttons).toHaveLength(4);
    for (const button of buttons) {
      expect(button).toBeDisabled();
      expect(button).toHaveAccessibleDescription(lang === "vi"
        ? "Chưa có phiên chat trên máy được xác minh." : "No verified local chat session.");
      fireEvent.click(button);
    }
    fireEvent.click(summary);
    expect(card.getByRole("button", { name: copy.runModel })).toBeDisabled();
    expect(invokeMock.mock.calls.length).toBe(before);
    expect(onSelectBaseModel).not.toHaveBeenCalled();
  });

  it("checks a newly imported local copy without inventing Hub provenance, free RAM or a live engine", async () => {
    const row = reference();
    const manual = { ...row, repo_id: "", revision: "",
      gguf_origin: { ...row.gguf_origin, source: "unknown", repo_id: null, revision: null } };
    let imported = false;
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string, args?: { verifyGguf?: string }) => {
      if (command === "studio_local_probe") return {};
      if (command === "local_runtime_control") return { phase: "ready", context: 8192 };
      if (command === "hf_import_gguf") {
        imported = true;
        return { ok: true, reused: false };
      }
      if (command === "hf_downloads_list") return {
        downloads: [], pulled_datasets: [], verified_gguf: args?.verifyGguf,
        pulled_models: !imported ? [] : !args?.verifyGguf ? [manual] : [{ ...manual,
          chat_preflight: { profile: preset, result: "compatible", model_sha256: digest } }],
      };
      return fallback(command, args);
    });
    renderPanel();
    fireEvent.click(await screen.findByRole("tab", { name: "Library (0)" }));
    fireEvent.click(screen.getByRole("button", { name: labels.importGguf }));
    fireEvent.click(await screen.findByRole("button", { name: labels.checkChat }));
    const card = within(await screen.findByRole("region", { name: labels.runReadiness }));
    expect(card.getByText(digest)).toBeVisible();
    expect(card.getByText(labels.referenceContext)).toBeVisible();
    expect(card.getByText(labels.deviceRam + ": " + labels.preflightUnknown)).toBeVisible();
    fireEvent.click(card.getByText(labels.chatPreview));
    expect(card.getByText("df-" + digest)).toBeVisible();
    expect(card.queryByText(/8192/)).toBeNull();
    expect(card.getByRole("textbox")).toBeDisabled();
    expect(card.getByRole("button", { name: labels.runModel })).toBeDisabled();
    expect(invokeMock.mock.calls.some(([, args]) => args?.action === "start")).toBe(false);
  });

  it.each(["missing", "ambiguous", "renamed", "other-repo", "other-revision", "extra-file"] as const)(
    "refuses %s evidence despite identical matching model bytes", async (mode) => {
      const row = reference();
      const verified = { ...reference(), chat_preflight: { profile: preset, result: "compatible", model_sha256: digest } };
      const origin = verified.gguf_origin;
      if (mode === "renamed") origin.files[0].filename = q8;
      if (mode === "other-repo") origin.repo_id = "other/model";
      if (mode === "other-revision") origin.revision = "c".repeat(40);
      if (mode === "extra-file") origin.files.push({ filename: q8, sha256: digest });
      mockLibrary([row], undefined, mode === "missing" ? [] : mode === "ambiguous" ? [verified, verified] : [verified]);
      renderPanel();
      fireEvent.click(await screen.findByRole("tab", { name: "Library (1)" }));
      fireEvent.click(screen.getByRole("button", { name: labels.checkChat }));
      expect(await screen.findByText(labels.checkFailed)).toBeVisible();
      expect(screen.queryByText(labels.chatMatch)).toBeNull();
      expect(screen.queryByRole("region", { name: labels.runReadiness })).toBeNull();
    },
  );

  it("retires a pending check when reimport replaces a manifest in the same folder", async () => {
    const first = reference();
    const replacement = { ...first, gguf_verify_id: "c".repeat(64) };
    const report = { profile: preset, result: "compatible", model_sha256: digest };
    const fallback = invokeMock.getMockImplementation()!;
    let finish!: () => void;
    const pending = new Promise<void>((resolve) => { finish = resolve; });
    let active = first;
    invokeMock.mockImplementation(async (name: string, args?: { verifyGguf?: string }) => {
      if (name === "hf_import_gguf") {
        active = replacement;
        return { ok: true, reused: true };
      }
      if (name !== "hf_downloads_list") return fallback(name, args);
      const snapshot = active;
      if (args?.verifyGguf === first.gguf_verify_id) await pending;
      return { downloads: [], pulled_datasets: [], verified_gguf: args?.verifyGguf,
        pulled_models: args?.verifyGguf ? [{ ...snapshot, chat_preflight: report }] : [snapshot] };
    });
    renderPanel();
    fireEvent.click(await screen.findByRole("tab", { name: "Library (1)" }));
    const button = () => screen.getByRole("button", { name: labels.checkChat });
    fireEvent.click(button());
    expect(button()).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: labels.importGguf }));
    await waitFor(() => expect(button()).toBeEnabled());
    await act(async () => finish());
    expect(screen.queryByRole("region", { name: labels.runReadiness })).toBeNull();
    expect(screen.queryByText(labels.checkFailed)).toBeNull();
    fireEvent.click(button());
    expect(await screen.findByRole("button", { name: labels.runModel })).toBeDisabled();
    expect(invokeMock.mock.calls.filter(([cmd, args]) =>
      cmd === "hf_downloads_list" && args?.verifyGguf).map(([, args]) => args.verifyGguf))
      .toEqual([first.gguf_verify_id, replacement.gguf_verify_id]);
  });

  it.each(["success", "failure"] as const)(
    "keeps the replacement Verify pending after the retired request settles (%s)", async (retired) => {
      const first = reference();
      const replacement = { ...first, gguf_verify_id: "c".repeat(64) };
      const report = { profile: preset, result: "compatible", model_sha256: digest };
      const privateMarker = "retired-verification-private-detail";
      const fallback = invokeMock.getMockImplementation()!;
      function deferred() {
        let resolve!: (value: unknown) => void;
        let reject!: (reason: Error) => void;
        const promise = new Promise<unknown>((yes, no) => { resolve = yes; reject = no; });
        return { promise, resolve, reject };
      }
      const oldCheck = deferred();
      const currentCheck = deferred();
      let active = first;
      const list = (row: typeof first, verified = false) => ({
        downloads: [], pulled_datasets: [], verified_gguf: verified ? row.gguf_verify_id : undefined,
        pulled_models: [verified ? { ...row, chat_preflight: report } : row],
      });
      invokeMock.mockImplementation(async (command: string, args?: { verifyGguf?: string }) => {
        if (command === "hf_import_gguf") {
          active = replacement;
          return { ok: true, reused: true };
        }
        if (command !== "hf_downloads_list") return fallback(command, args);
        if (args?.verifyGguf === first.gguf_verify_id) return oldCheck.promise;
        if (args?.verifyGguf === replacement.gguf_verify_id) return currentCheck.promise;
        return list(active);
      });
      const checks = () => invokeMock.mock.calls.filter(([name, args]) =>
        name === "hf_downloads_list" && args?.verifyGguf).map(([, args]) => args.verifyGguf);
      const viCopy = hfBrowserStrings.vi;
      vi.stubGlobal("localStorage", { getItem: () => null, setItem: vi.fn() });
      try {
        render(<LanguageProvider><LanguageToggle />
          <HuggingFaceHubSearchPullPanel ready onSelectBaseModel={onSelectBaseModel} />
        </LanguageProvider>);
        fireEvent.click(await screen.findByRole("tab", { name: labels.libraryTab + " (1)" }));
        const verifyEn = () => screen.getByRole("button", { name: labels.checkChat });
        fireEvent.click(verifyEn());
        expect(verifyEn()).toBeDisabled();
        fireEvent.click(screen.getByRole("button", { name: labels.importGguf }));
        await waitFor(() => expect(verifyEn()).toBeEnabled());
        fireEvent.click(verifyEn());
        expect(checks()).toEqual([first.gguf_verify_id, replacement.gguf_verify_id]);

        fireEvent.click(screen.getByRole("button", { name: "Toggle test language" }));
        const verifyVi = () => screen.getByRole("button", { name: viCopy.checkChat });
        expect(verifyVi()).toBeDisabled();
        await act(async () => {
          if (retired === "success") oldCheck.resolve(list(first, true));
          else oldCheck.reject(new Error(privateMarker));
        });
        expect(verifyVi()).toBeDisabled();
        expect(screen.getByText(viCopy.chatChecking)).toBeVisible();
        expect(screen.queryByRole("alert")).toBeNull();
        expect(document.body.textContent).not.toContain(privateMarker);
        expect(screen.queryByRole("region", { name: viCopy.runReadiness })).toBeNull();
        expect(checks()).toEqual([first.gguf_verify_id, replacement.gguf_verify_id]);

        await act(async () => currentCheck.resolve(list(replacement, true)));
        expect(verifyVi()).toBeEnabled();
        expect(screen.getByText(viCopy.chatMatch)).toBeVisible();
        const card = within(screen.getByRole("region", { name: viCopy.runReadiness }));
        expect(card.getByRole("button", { name: viCopy.runModel })).toBeDisabled();
        const beforePreview = invokeMock.mock.calls.length;
        fireEvent.click(card.getByText(viCopy.chatPreview));
        expect(card.getByRole("textbox")).toBeDisabled();
        for (const button of card.getAllByRole("button")) expect(button).toBeDisabled();
        expect(invokeMock.mock.calls).toHaveLength(beforePreview);
        expect(checks()).toEqual([first.gguf_verify_id, replacement.gguf_verify_id]);
        expect(invokeMock.mock.calls.some(([, args]) => args?.action === "start")).toBe(false);
      } finally {
        vi.unstubAllGlobals();
      }
    },
  );

  it.each(["en", "vi"] as const)("retires an open preview on same-file manifest replacement (%s)", async (lang) => {
    const copy = hfBrowserStrings[lang];
    const report = { profile: preset, result: "compatible", model_sha256: digest };
    const first = reference();
    const replacement = { ...first, gguf_verify_id: "c".repeat(64) };
    const checks = () => invokeMock.mock.calls.filter(([cmd, args]) =>
      cmd === "hf_downloads_list" && args?.verifyGguf).map(([, args]) => args.verifyGguf);
    await check(report, lang);
    const old = await screen.findByRole("region", { name: copy.runReadiness });
    const summary = within(old).getByText(copy.chatPreview);
    fireEvent.click(summary);
    expect(summary.closest("details")).toHaveAttribute("open");

    // Same directory, filename, length and content digest; only the manifest ID changes.
    mockLibrary([replacement], undefined, [Object.assign({}, replacement, { chat_preflight: report })]);
    invokeMock.mockResolvedValueOnce({ ok: true, reused: true });
    fireEvent.click(screen.getByRole("button", { name: copy.importGguf }));
    await waitFor(() => expect(old).not.toBeInTheDocument());
    expect(invokeMock).toHaveBeenCalledWith("hf_import_gguf", undefined);
    expect(screen.queryByText(copy.chatPreview)).toBeNull();
    expect(screen.queryByRole("button", { name: copy.runModel })).toBeNull();
    expect(checks()).toEqual([first.gguf_verify_id]);

    fireEvent.click(screen.getByRole("button", { name: copy.checkChat }));
    const card = within(await screen.findByRole("region", { name: copy.runReadiness }));
    expect(checks()).toEqual([first.gguf_verify_id, replacement.gguf_verify_id]);
    expect(card.getByRole("button", { name: copy.runModel })).toBeDisabled();
    const fresh = card.getByText(copy.chatPreview);
    expect(fresh.closest("details")).not.toHaveAttribute("open");
    const before = invokeMock.mock.calls.length;
    fireEvent.click(fresh);
    const chat = within(card.getByRole("region", { name: copy.chatPreview + " · " + filePath }));
    expect(chat.getByText("df-" + digest)).toBeVisible();
    expect(chat.getAllByText(lang === "vi" ? "Chưa rõ" : "Unknown")).toHaveLength(3);
    expect(chat.getByRole("textbox")).toBeDisabled();
    expect(chat.getAllByRole("button")).toHaveLength(4);
    for (const button of chat.getAllByRole("button")) expect(button).toBeDisabled();
    expect(invokeMock.mock.calls.length).toBe(before);
    expect(invokeMock.mock.calls.some(([, args]) => args?.action === "start")).toBe(false);
  });

  it("rejects a profile match attached to other model bytes, even if the two reply hashes agree", async () => {
    const row = libraryItem();
    const report = { profile: preset, result: "compatible", model_sha256: row.gguf_origin.files[0].sha256 };
    mockLibrary([row], undefined, [Object.assign({}, row, { chat_preflight: report })]);
    renderPanel();
    fireEvent.click(await screen.findByRole("tab", { name: "Library (1)" }));
    fireEvent.click(screen.getByRole("button", { name: labels.checkChat }));
    expect(await screen.findByText(labels.chatUnknown)).toBeVisible();
    expect(screen.queryByText(labels.chatMatch)).toBeNull();
  });

  it("offers a pinned reference without substituting it or blocking the library", async () => {
    const row = libraryItem(q8);
    const report = { profile: preset, result: "unsupported_template", model_sha256: row.gguf_origin.files[0].sha256 };
    mockLibrary([row], undefined, [Object.assign({}, row, { chat_preflight: report })]);
    renderPanel();
    fireEvent.click(await screen.findByRole("tab", { name: "Library (1)" }));
    fireEvent.click(screen.getByRole("button", { name: labels.checkChat }));
    expect(await screen.findByText(labels.chatTemplate)).toBeVisible();
    fireEvent.click(screen.getByText(labels.chatAlternative));
    expect(screen.getByText(/SmolLM2-135M-Instruct-Q4_K_M.gguf/)).toBeVisible();
    expect(onSelectBaseModel).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Use as base model" }));
    await waitFor(() => expect(onSelectBaseModel).toHaveBeenCalledWith(row.base_model_path));
    fireEvent.click(screen.getByRole("button", { name: "Import to Forge Impact" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("impact_import_artifact", { path: row.artifact_path }));
    expect(invokeMock).not.toHaveBeenCalledWith("studio_hf_pull", expect.anything());
  });

  it("clears old evidence on a failed recheck; verification failures are not profile mismatches", async () => {
    await check({ profile: preset, result: "compatible", model_sha256: digest });
    await screen.findByText(labels.chatMatch);
    invokeMock.mockRejectedValueOnce(new Error("synthetic-private-marker"));
    fireEvent.click(screen.getByRole("button", { name: labels.checkChat }));
    expect(await screen.findByText(labels.checkFailed)).toBeVisible();
    expect(screen.queryByText(labels.chatMatch)).toBeNull();
    expect(screen.queryByRole("region", { name: labels.runReadiness })).toBeNull();
    expect(document.body.textContent).not.toContain("synthetic-private-marker");
    expect(screen.getByRole("button", { name: labels.checkChat })).toBeEnabled();
  });

  it("keeps the selected GGUF and Run preview on a presentation-only language change", async () => {
    const row = libraryItem(q8);
    row.gguf_origin.files[0].sha256 = digest;
    row.total_bytes = 105454432;
    mockLibrary([row], undefined, [Object.assign({}, row, { chat_preflight: { profile: preset,
      result: "compatible", model_sha256: digest } })]);
    const fallback = invokeMock.getMockImplementation()!;
    const variant = tree.gguf_variants[0];
    invokeMock.mockImplementation(async (command: string, payload?: { verifyGguf?: string }) =>
      command === "hf_model_tree" ? { ...tree, gguf_variants: [
        variant,
        { ...variant, path: q8, quant: "Q8_0", size_bytes: row.total_bytes, recommended: false },
      ] } : fallback(command, payload));
    const lookups = () => invokeMock.mock.calls.filter(([command]) =>
      command === "studio_hf_search" || command === "hf_model_tree").length;
    const viCopy = hfBrowserStrings.vi;
    vi.stubGlobal("localStorage", { getItem: () => null, setItem: vi.fn() });
    try {
      render(<LanguageProvider><LanguageToggle />
        <HuggingFaceHubSearchPullPanel ready onSelectBaseModel={onSelectBaseModel} />
      </LanguageProvider>);
      const results = screen.getByRole("region", { name: labels.hubResults });
      fireEvent.click(await within(results).findByRole("button", { name: /sample-gguf/ }));
      const formats = await screen.findByLabelText(labels.selectFormatLabel);
      await within(formats).findByRole("option", { name: /Q8_0/ });
      expect(screen.getByLabelText(labels.selectFormatLabel)).toHaveValue("gguf:" + filePath);
      fireEvent.change(screen.getByLabelText(labels.selectFormatLabel), { target: { value: "gguf:" + q8 } });
      expect(screen.getByLabelText(labels.selectFormatLabel)).toHaveValue("gguf:" + q8);
      fireEvent.click(await screen.findByRole("button", { name: labels.checkChat }));
      const checkCard = await screen.findByRole("region", { name: labels.runReadiness });
      fireEvent.click(within(checkCard).getByText(labels.chatPreview));
      const before = lookups();

      await act(async () => fireEvent.click(screen.getByRole("button", { name: "Toggle test language" })));
      expect(lookups()).toBe(before);
      expect(screen.getByLabelText(viCopy.selectFormatLabel)).toHaveValue("gguf:" + q8);
      const localizedCard = within(screen.getByRole("region", { name: viCopy.runReadiness }));
      expect(localizedCard.getByText(digest)).toBeVisible();
      expect(localizedCard.getByRole("button", { name: viCopy.runModel })).toBeDisabled();
      expect(localizedCard.getByRole("textbox")).toBeDisabled();
      expect(invokeMock.mock.calls.filter(([name, args]) =>
        name === "hf_downloads_list" && args?.verifyGguf === row.gguf_verify_id)).toHaveLength(1);
      expect(invokeMock.mock.calls.some(([, args]) => args?.action === "start")).toBe(false);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it.each([true, false])("only restores an explicit GGUF after hardware refresh if it still qualifies (%s)",
    async (available) => {
      const row = libraryItem(q8);
      row.gguf_origin.files[0].sha256 = digest;
      row.total_bytes = 105454432;
      mockLibrary([row], undefined, [Object.assign({}, row, { chat_preflight: { profile: preset,
        result: "compatible", model_sha256: digest } })]);
      const fallback = invokeMock.getMockImplementation()!;
      let finishProbe!: (reply: unknown) => void;
      let finishTree!: (reply: StudioHfTreeResult) => void;
      const probe = new Promise<unknown>((resolve) => { finishProbe = resolve; });
      const refreshed = new Promise<StudioHfTreeResult>((resolve) => { finishTree = resolve; });
      const variant = { ...tree.gguf_variants[0], path: q8, quant: "Q8_0", size_bytes: row.total_bytes, recommended: false };
      invokeMock.mockImplementation(async (command: string, payload?: { verifyGguf?: string; ramMb?: number }) => {
        if (command === "studio_local_probe") return probe;
        if (command === "hf_model_tree") return payload?.ramMb ? refreshed : { ...tree,
          gguf_variants: [...tree.gguf_variants, variant] };
        return fallback(command, payload);
      });
      const checks = () => invokeMock.mock.calls.filter(([name, args]) =>
        name === "hf_downloads_list" && args?.verifyGguf === row.gguf_verify_id).length;
      renderPanel();
      const results = screen.getByRole("region", { name: labels.hubResults });
      fireEvent.click(await within(results).findByRole("button", { name: /sample-gguf/ }));
      await within(await screen.findByLabelText(labels.selectFormatLabel)).findByRole("option", { name: /Q8_0/ });
      fireEvent.change(screen.getByLabelText(labels.selectFormatLabel), { target: { value: "gguf:" + q8 } });
      expect(screen.getByLabelText(labels.selectFormatLabel)).toHaveValue("gguf:" + q8);
      fireEvent.click(await screen.findByRole("button", { name: labels.checkChat }));
      expect(within(await screen.findByRole("region", { name: labels.runReadiness }))
        .getByRole("button", { name: labels.runModel })).toBeDisabled();

      await act(async () => finishProbe({ system_ram_gb: 16, cuda_vram_gb: 8 }));
      expect(invokeMock).toHaveBeenCalledWith("hf_model_tree", expect.objectContaining({ repoId: gguf.repo_id,
        revision: sha, kind: "model", ramMb: 16384 }));
      expect(screen.queryByRole("region", { name: labels.runReadiness })).toBeNull();
      await act(async () => finishTree({ ...tree, gguf_variants: available ? [...tree.gguf_variants, variant] : tree.gguf_variants }));
      expect(screen.getByLabelText(labels.selectFormatLabel)).toHaveValue("gguf:" + (available ? q8 : filePath));
      expect(screen.queryByRole("region", { name: labels.runReadiness })).toBeNull();
      expect(checks()).toBe(1);
      if (available) {
        fireEvent.click(screen.getByRole("button", { name: labels.checkChat }));
        expect(within(await screen.findByRole("region", { name: labels.runReadiness }))
          .getByRole("button", { name: labels.runModel })).toBeDisabled();
        expect(checks()).toBe(2);
      } else {
        expect(screen.queryByRole("button", { name: labels.checkChat })).toBeNull();
      }
      expect(invokeMock.mock.calls.some(([, args]) => args?.action === "start")).toBe(false);
    });

  it("localizes a malformed pending repository reply without reopening the request", async () => {
    const fallback = invokeMock.getMockImplementation()!;
    let finish!: (reply: unknown) => void;
    const pending = new Promise<unknown>((resolve) => { finish = resolve; });
    invokeMock.mockImplementation((command: string, payload: unknown) =>
      command === "hf_model_tree" ? pending : fallback(command, payload));
    const calls = () => invokeMock.mock.calls.filter(([name]) => name === "hf_model_tree").length;
    const messages = translationCatalogs();
    vi.stubGlobal("localStorage", { getItem: () => null, setItem: vi.fn() });
    try {
      render(<LanguageProvider><LanguageToggle />
        <HfModelBrowser item={gguf} hardware={{}} pulling={false} onPull={async () => undefined} />
      </LanguageProvider>);
      expect(calls()).toBe(1);
      fireEvent.click(screen.getByRole("button", { name: "Toggle test language" }));
      await act(async () => finish({}));
      expect(screen.getByRole("alert")).toHaveTextContent(messages.vi["common.error.action"]);
      fireEvent.click(screen.getByRole("button", { name: "Toggle test language" }));
      expect(screen.getByRole("alert")).toHaveTextContent(messages.en["common.error.action"]);
      expect(calls()).toBe(1);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("localizes a failed compatibility check in the current language without checking again", async () => {
    const row = reference();
    mockLibrary([row]);
    const fallback = invokeMock.getMockImplementation()!;
    let reject!: (error: Error) => void;
    const pending = new Promise<never>((_, fail) => { reject = fail; });
    invokeMock.mockImplementation(async (name: string, args?: { verifyGguf?: string }) =>
      name === "hf_downloads_list" && args?.verifyGguf ? pending : fallback(name, args));
    const checks = () => invokeMock.mock.calls.filter(([name, args]) =>
      name === "hf_downloads_list" && args?.verifyGguf);
    const vietnamese = hfBrowserStrings.vi;
    vi.stubGlobal("localStorage", { getItem: () => null, setItem: vi.fn() });
    try {
      render(<LanguageProvider>
        <LanguageToggle />
        <HuggingFaceHubSearchPullPanel ready onSelectBaseModel={onSelectBaseModel} />
      </LanguageProvider>);
      fireEvent.click(await screen.findByRole("tab", { name: labels.libraryTab + " (1)" }));
      fireEvent.click(await screen.findByRole("button", { name: labels.checkChat }));
      fireEvent.click(screen.getByRole("button", { name: "Toggle test language" }));
      expect(screen.getByRole("button", { name: vietnamese.checkChat })).toBeDisabled();
      expect(checks()).toHaveLength(1);

      await act(async () => reject(new Error("synthetic-private-locale-marker")));
      expect(await screen.findByText(vietnamese.checkFailed)).toHaveAttribute("role", "alert");
      expect(screen.queryByText(labels.checkFailed)).toBeNull();
      expect(screen.queryByRole("region", { name: vietnamese.runReadiness })).toBeNull();
      expect(document.body.textContent).not.toContain("synthetic-private-locale-marker");
      fireEvent.click(screen.getByRole("button", { name: "Toggle test language" }));
      expect(screen.getByText(labels.checkFailed)).toHaveAttribute("role", "alert");
      expect(screen.queryByText(vietnamese.checkFailed)).toBeNull();
      expect(screen.getByRole("button", { name: labels.checkChat })).toBeEnabled();
      expect(checks()).toHaveLength(1);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("ignores late verification even after switching back, then checks the selected file afresh", async () => {
    const row = reference();
    const report = { profile: preset, result: "compatible", model_sha256: digest };
    mockLibrary([row, libraryItem(q8)], undefined, [Object.assign({}, row, { chat_preflight: report })]);
    const fallback = invokeMock.getMockImplementation()!;
    let finish!: () => void;
    const wait = new Promise<void>((resolve) => { finish = resolve; });
    invokeMock.mockImplementation(async (command: string, payload?: { verifyGguf?: string }) => {
      if (command === "hf_downloads_list" && payload?.verifyGguf) await wait;
      if (command === "hf_model_tree") return { ...tree, gguf_variants: [
        { ...tree.gguf_variants[0], size_bytes: row.total_bytes },
        { ...tree.gguf_variants[0], path: q8, quant: "Q8_0", recommended: false },
      ] };
      return fallback(command, payload);
    });
    renderPanel();
    fireEvent.click(within(await search()).getByRole("button", { name: /sample-gguf/ }));
    fireEvent.click(await screen.findByRole("button", { name: labels.checkChat }));
    fireEvent.change(screen.getByLabelText("Quantization or safe bundle"), { target: { value: "gguf:" + q8 } });
    fireEvent.change(screen.getByLabelText("Quantization or safe bundle"), { target: { value: "gguf:" + filePath } });
    await act(async () => finish());
    expect(screen.queryByText(labels.chatMatch)).toBeNull();
    expect(screen.queryByRole("region", { name: labels.runReadiness })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: labels.checkChat }));
    expect(await screen.findByRole("region", { name: labels.runReadiness })).toBeVisible();
    expect(invokeMock.mock.calls.filter(([name, args]) =>
      name === "hf_downloads_list" && args?.verifyGguf === row.gguf_verify_id)).toHaveLength(2);
  });
});
