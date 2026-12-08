import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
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
  invokeMock.mockImplementation(async (command: string) => {
    switch (command) {
      case "studio_hf_status":
        return { authenticated: true, username: "model_tester", pulled_models: [], pulled_datasets: [] };
      case "studio_local_probe":
        return { system_ram_gb: 16, cuda_vram_gb: 8, apple_silicon: false, accelerator: "cuda" };
      case "studio_hf_search":
        return { results: [gguf, safetensors] };
      case "hf_model_tree":
        return tree;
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

afterEach(cleanup);

function renderPanel() {
  return render(
    <LanguageProvider><HuggingFaceHubSearchPullPanel ready onSelectBaseModel={onSelectBaseModel} /></LanguageProvider>,
  );
}

async function search() {
  fireEvent.change(screen.getByPlaceholderText("e.g. Qwen2.5-0.5B-Instruct"), { target: { value: "sample" } });
  fireEvent.click(screen.getByRole("button", { name: "Search" }));
  await screen.findByText(gguf.repo_id);
}

describe("Hugging Face model browser", () => {
  it("keeps English and Vietnamese browser strings in parity", () => {
    expect(Object.keys(hfBrowserStrings.vi).sort()).toEqual(Object.keys(hfBrowserStrings.en).sort());
    expect(Object.values(hfBrowserStrings.vi).every((label) => label.trim().length > 0)).toBe(true);
    expect(hfBrowserStrings.vi.downloadQuant).toBe("Tải bản lượng tử hóa");
  });

  it("filters safe results and sorts by downloads, likes, and smallest weight size", async () => {
    renderPanel();
    expect(await screen.findByText("HF Connected: model_tester")).toBeVisible();
    for (const name of ["All Safe", "GGUF", "Safetensors", "VLM", "Whisper", "Vietnamese"]) {
      expect(screen.getByRole("button", { name })).toBeVisible();
    }
    await search();
    const repoOrder = () => screen.getAllByText(/^org\/sample-/).map((element) => element.textContent);
    expect(repoOrder()).toEqual([gguf.repo_id, safetensors.repo_id]);
    fireEvent.change(screen.getByLabelText("Sort by"), { target: { value: "likes" } });
    expect(repoOrder()).toEqual([safetensors.repo_id, gguf.repo_id]);
    fireEvent.change(screen.getByLabelText("Sort by"), { target: { value: "smallest" } });
    expect(repoOrder()).toEqual([safetensors.repo_id, gguf.repo_id]);
    fireEvent.click(screen.getByRole("button", { name: "GGUF" }));
    expect(repoOrder()).toEqual([gguf.repo_id]);
    fireEvent.click(screen.getByRole("button", { name: "VLM" }));
    expect(repoOrder()).toEqual([safetensors.repo_id]);
    fireEvent.click(screen.getByRole("button", { name: "Vietnamese" }));
    expect(repoOrder()).toEqual([gguf.repo_id]);
  });

  it("inspects pinned quants, downloads one path, and imports the verified GGUF into Impact", async () => {
    renderPanel();
    await search();
    expect(await screen.findByText("VRAM 8.00 GiB")).toBeVisible();
    fireEvent.click(screen.getAllByRole("button", { name: "Inspect Quants & Files" })[0]);
    const inspector = screen.getByRole("region", { name: "Inspect Quants & Files" });
    expect(await within(inspector).findByText("Q4_K_M")).toBeVisible();
    expect(within(inspector).getByText("Fits in GPU memory")).toHaveAttribute("data-fit-tier", "FULL_GPU_FIT");
    expect(within(inspector).getByText("Recommended")).toBeVisible();
    expect(within(inspector).getByText("Blocked files (1)")).toBeVisible();
    expect(invokeMock).toHaveBeenCalledWith("hf_model_tree", {
      repoId: gguf.repo_id, revision: sha, kind: "model", ramMb: 16384, vramMb: 8192, unified: false,
    });
    fireEvent.click(within(inspector).getByRole("button", { name: "Download Quant" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_hf_pull", {
      repoId: gguf.repo_id, revision: sha, kind: "model", files: filePath,
    }));
    fireEvent.click(await within(inspector).findByRole("button", { name: "Import to Forge Impact" }));
    expect(invokeMock).toHaveBeenCalledWith("impact_import_artifact", { path: `${localDir}/${filePath}` });
  });

  it("shows progress and cancels a queued download", async () => {
    queue = [{
      download_id: downloadId, status: "downloading", repo_id: gguf.repo_id,
      file: filePath, downloaded_bytes: 1024, total_bytes: 2048,
    }];
    renderPanel();
    const downloads = within(screen.getByRole("region", { name: "Download Queue" }));
    expect(await downloads.findByText("1.0 KiB / 2.0 KiB")).toBeVisible();
    fireEvent.click(downloads.getByRole("button", { name: "Cancel" }));
    expect(invokeMock).toHaveBeenCalledWith("hf_download_cancel", { downloadId, cleanupPartial: true });
    expect(await downloads.findByText("Cancelled")).toBeVisible();
    expect(downloads.queryByRole("button", { name: "Cancel" })).toBeNull();
  });

  it("uses the verified library paths for base model selection and Impact", async () => {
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
    const library = within(await screen.findByRole("region", { name: "Pulled Library" }));
    fireEvent.click(library.getByRole("button", { name: "Use as Base Model" }));
    expect(onSelectBaseModel).toHaveBeenCalledWith(path);
    fireEvent.click(library.getByRole("button", { name: "Import to Forge Impact" }));
    expect(invokeMock).toHaveBeenCalledWith("impact_import_artifact", { path });
  });

  it("keeps search and the pinned pull available with older or rejected probe and queue replies", async () => {
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_local_probe") return {};
      if (command === "hf_downloads_list") throw new Error("Unavailable");
      return fallback(command);
    });
    renderPanel();
    expect(screen.getByText("Memory information unavailable")).toBeVisible();
    await search();
    fireEvent.click(screen.getAllByRole("button", { name: "Pull (Pinned SHA)" })[0]);
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_hf_pull", {
      repoId: gguf.repo_id, revision: sha, kind: "model",
    }));
  });
});
