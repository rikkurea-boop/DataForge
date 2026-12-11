import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { HfModelBrowser } from "./HfModelBrowser";
import { hfBrowserStrings } from "./hfBrowserStrings";
import { HuggingFaceHubSearchPullPanel } from "./HuggingFaceHubPanel";
import type { StudioHfDownload, StudioHfSearchItem, StudioHfTreeResult } from "./desktopIpc";
import { LanguageProvider } from "./i18n";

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
  onSelectBaseModel.mockClear();
  invokeMock.mockReset();
  invokeMock.mockImplementation(async (command: string, payload?: { query?: string; repoId?: string }) => {
    switch (command) {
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
        return { downloads: queue, pulled_models: [], pulled_datasets: [] };
      case "hf_download_cancel":
        queue = queue.map((download) => ({ ...download, status: "cancelled" }));
        return { ok: true, download: queue[0] };
      case "studio_hf_pull":
        return { repo_id: gguf.repo_id, local_dir: localDir, total_bytes: 5000, files: [{ path: filePath }] };
      default:
        return {};
    }
  });
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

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
    expect(invokeMock).toHaveBeenCalledWith("impact_import_artifact", { path: `${localDir}/${filePath}` });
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
    const fallback = invokeMock.getMockImplementation()!;
    const path = `${localDir}/${filePath}`;
    invokeMock.mockImplementation(async (command: string) => command === "hf_downloads_list" ? {
      downloads: [],
      pulled_models: [{
        repo_id: gguf.repo_id, revision: sha, kind: "model", local_dir: localDir, total_bytes: 5000,
        artifact_path: path, base_model_path: path,
      }],
    } : fallback(command));
    renderPanel();
    await waitFor(() => expect(screen.getByRole("tab", { name: "Library (1)" })).toBeVisible());
    fireEvent.click(screen.getByRole("tab", { name: "Library (1)" }));
    const library = within(await screen.findByRole("region", { name: "Pulled Library" }));
    fireEvent.click(library.getByRole("button", { name: "Use as Base Model" }));
    expect(onSelectBaseModel).toHaveBeenCalledWith(path);
    fireEvent.click(library.getByRole("button", { name: "Import to Forge Impact" }));
    expect(invokeMock).toHaveBeenCalledWith("impact_import_artifact", { path });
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
