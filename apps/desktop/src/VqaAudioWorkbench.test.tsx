import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { StudioBundleAsset, StudioBundleGetResult, StudioBundleManifest } from "./desktopIpc";
import { EvalLabV4Panel } from "./EvalLabV4Panel";
import { LanguageProvider, languageKey } from "./i18n";
import { VqaAudioWorkbench } from "./VqaAudioWorkbench";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

const image: StudioBundleAsset = {
  asset_digest: `sha256:${"a".repeat(64)}`, rel_path: "page.png",
  media_type: "image/png", byte_size: 42, split: "val", split_group: "page", artifact_id: "artifact-a",
};
const largeImage: StudioBundleAsset = {
  ...image, asset_digest: `sha256:${"b".repeat(64)}`, rel_path: "large.png", byte_size: 262_145,
};
const audio: StudioBundleAsset = {
  ...image, asset_digest: `sha256:${"c".repeat(64)}`, rel_path: "speech.wav",
  media_type: "audio/wav", split: "test", byte_size: 80_000,
};
const imageBundle: StudioBundleManifest = {
  bundle_id: "mmb-images", schema_version: "dataforge.multimodal.bundle.v1", modality: "vlm", bundle_digest: "sha256:images",
  manifest_artifact_id: "manifest-image", total_asset_bytes: 262_187, created_at: "2026-12-07T00:00:00Z",
  shards: [], assets: [image, largeImage], split_counts: { val: 1 },
};
const audioBundle: StudioBundleManifest = {
  ...imageBundle, bundle_id: "mmb-audio", modality: "audio_stt", assets: [audio], split_counts: { test: 1 },
};
const previewUri = "data:image/png;base64,iVBORw0KGgo=";
const images: StudioBundleGetResult = {
  bundle: imageBundle,
  held_out_samples: [{
    sample_id: "page-val", split: "val", prompt: "Read the label", reference: "Hà Nội",
    asset_refs: [image], messages: [{ role: "user", content: "Read the label" }],
  }],
};
const speech: StudioBundleGetResult = {
  bundle: audioBundle,
  held_out_samples: [{
    sample_id: "speech-test", split: "test", prompt: "", reference: "Xin chào",
    asset_refs: [audio], messages: [{ role: "user", content: [{ type: "audio", ...audio }] }],
  }],
};

let storage: Map<string, string>;
beforeEach(() => {
  storage = new Map();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, value),
  });
  invokeMock.mockReset();
  invokeMock.mockImplementation(async (command: string, args: Record<string, unknown>) => {
    switch (command) {
      case "studio_bundles_list": {
        const bundles = [imageBundle, audioBundle]
          .filter((bundle) => !args.modality || bundle.modality === args.modality)
          .map((bundle) => ({ ...bundle, sample_count: 1 }));
        return { bundles, count: bundles.length };
      }
      case "studio_bundles_get":
        if (args.bundleId === audioBundle.bundle_id) {
          return args.includeWaveform ? {
            bundle: audioBundle,
            waveform_preview: { available: true, duration_ms: 2000, peaks: [0.25, 1, 0.5], sample_rate: 8000, channels: 1 },
          } : speech;
        }
        if (args.previewAssetDigest) {
          const large = args.previewAssetDigest === largeImage.asset_digest;
          return {
            bundle: imageBundle,
            asset_preview: { truncated: large, metadata: {}, ...(large ? {} : { data_uri: previewUri }) },
          };
        }
        return images;
      case "studio_vlm_finetune_launch":
        return { run: { run_id: "vlm-run-1" }, plan_digest: "sha256:plan" };
      case "studio_eval_results_list":
        return { results: [] };
      case "studio_eval_run_rubric":
        return {
          eval_id: "eval-vqa", overall_score: 100, pass_rate: 1, passed_count: 1, sample_count: 1, samples: [],
        };
      default:
        throw new Error(`Unexpected command ${command}`);
    }
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("VqaAudioWorkbench", () => {
  it.each([
    ["en", "VQA & Audio Workbench", "Bundle", "Media asset", "Image preview", "1 MiB IPC cap", "Validation", "Thumbnail omitted"],
    ["vi", "Hỏi đáp hình ảnh và âm thanh", "Gói dữ liệu", "Tệp hình ảnh hoặc âm thanh", "Ảnh xem trước",
      "Giới hạn IPC 1 MiB", "Kiểm định", "Ảnh vượt giới hạn"],
  ])("loads capped thumbnails and held-out samples in %s", async (
    language, title, bundleLabel, assetLabel, thumbnail, cap, validation, truncated,
  ) => {
    storage.set(languageKey, language);
    render(<LanguageProvider><VqaAudioWorkbench startCollapsed /></LanguageProvider>);
    const heading = screen.getByRole("heading", { name: title });
    expect(heading).toBeVisible();
    expect(invokeMock).not.toHaveBeenCalled();
    fireEvent.click(heading);
    await screen.findByRole("option", { name: /mmb-images/ });
    fireEvent.change(screen.getByRole("combobox", { name: bundleLabel }), { target: { value: imageBundle.bundle_id } });
    expect(await screen.findByRole("img", { name: `${thumbnail} · page.png` })).toHaveAttribute("src", previewUri);
    expect(screen.getByText(cap)).toBeVisible();
    expect(invokeMock).toHaveBeenCalledWith("studio_bundles_get", { bundleId: imageBundle.bundle_id, includeHeldOutSamples: true });
    expect(invokeMock).toHaveBeenCalledWith("studio_bundles_get", {
      bundleId: imageBundle.bundle_id, previewAssetDigest: image.asset_digest, previewMaxBytes: 262_144,
    });
    fireEvent.click(screen.getByText(`${validation} · page-val`));
    expect(screen.getByText("Hà Nội")).toBeInTheDocument();
    fireEvent.change(screen.getByRole("combobox", { name: assetLabel }), { target: { value: largeImage.rel_path } });
    expect(await screen.findByText(new RegExp(truncated))).toHaveTextContent("256 KiB");
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("filters audio bundles and moves the waveform cursor with pointer and keyboard control", async () => {
    render(<LanguageProvider><VqaAudioWorkbench /></LanguageProvider>);
    fireEvent.change(screen.getByRole("combobox", { name: "Bundle modality" }), { target: { value: "audio_stt" } });
    await screen.findByRole("option", { name: /mmb-audio/ });
    expect(screen.queryByRole("option", { name: /mmb-images/ })).not.toBeInTheDocument();
    fireEvent.change(screen.getByRole("combobox", { name: "Bundle" }), { target: { value: audioBundle.bundle_id } });
    const waveform = await screen.findByRole("img", { name: "Audio waveform" });
    expect(waveform.tagName.toLowerCase()).toBe("svg");
    expect(invokeMock).toHaveBeenCalledWith("studio_bundles_list", { modality: "audio_stt" });
    expect(invokeMock).toHaveBeenCalledWith("studio_bundles_get", {
      bundleId: audioBundle.bundle_id, previewAssetDigest: audio.asset_digest, includeWaveform: true, previewMaxBytes: 1,
    });
    vi.spyOn(waveform, "getBoundingClientRect").mockReturnValue(new DOMRect(20, 0, 400, 72));
    fireEvent(waveform, new MouseEvent("pointermove", { clientX: 320, bubbles: true }));
    expect(screen.getByRole("status", { name: "Waveform cursor time" })).toHaveTextContent("1.50 s / 2.00 s");
    fireEvent.change(screen.getByRole("slider", { name: "Waveform cursor time" }), { target: { value: "500" } });
    expect(screen.getByRole("status", { name: "Waveform cursor time" })).toHaveTextContent("0.50 s / 2.00 s");
    expect(screen.getByText("Test · speech-test")).toBeVisible();
  });

  it("requires an explicit Unsloth opt-in and validates the optional revision", async () => {
    render(<LanguageProvider><VqaAudioWorkbench executionMode="local" /></LanguageProvider>);
    await screen.findByRole("option", { name: /mmb-images/ });
    fireEvent.change(screen.getByRole("combobox", { name: "Bundle" }), { target: { value: imageBundle.bundle_id } });
    const optIn = await screen.findByRole("checkbox", { name: /Allow Unsloth/ });
    expect(optIn).not.toBeChecked();
    const revision = screen.getByRole("textbox", { name: /Model revision/ });
    const launch = screen.getByRole("button", { name: "Launch VLM fine-tuning" });
    fireEvent.change(revision, { target: { value: "main" } });
    fireEvent.click(launch);
    expect(invokeMock.mock.calls.some(([command]) => command === "studio_vlm_finetune_launch")).toBe(false);

    fireEvent.change(revision, { target: { value: "" } });
    fireEvent.click(launch);
    expect(await screen.findByText("Run created · vlm-run-1")).toBeVisible();
    expect(invokeMock).toHaveBeenCalledWith("studio_vlm_finetune_launch", {
      bundleId: imageBundle.bundle_id, baseModel: "Qwen/Qwen2.5-VL-3B-Instruct", allowUnslothLgpl: false, executionMode: "local",
    });

    fireEvent.click(optIn);
    const pinnedRevision = "d".repeat(40);
    fireEvent.change(revision, { target: { value: pinnedRevision } });
    fireEvent.click(launch);
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_vlm_finetune_launch", expect.objectContaining({
      allowUnslothLgpl: true, modelRevision: pinnedRevision,
    })));
  });
});

describe("Eval Lab multimodal rubric", () => {
  it("offers all twelve rules and sends word ranges and speech normalization with model output", async () => {
    render(<LanguageProvider><EvalLabV4Panel runs={[]} /></LanguageProvider>);
    const select = screen.getByRole<HTMLSelectElement>("combobox", { name: "Rule type" });
    expect(Array.from(select.options, ({ value }) => value)).toEqual([
      "exact_match", "contains", "not_contains", "regex", "json_valid", "json_schema",
      "min_length", "max_length", "token_overlap", "word_count", "max_wer", "max_cer",
    ]);
    fireEvent.change(select, { target: { value: "word_count" } });
    fireEvent.change(screen.getByRole("spinbutton", { name: "Minimum words" }), { target: { value: "2" } });
    fireEvent.change(screen.getByRole("spinbutton", { name: "Maximum words" }), { target: { value: "7" } });
    for (const [index, kind, profile] of [[2, "max_wer", "vi_asr_v1"], [3, "max_cer", "strict_unicode_v1"]]) {
      fireEvent.click(screen.getByRole("button", { name: "Add Rule" }));
      const rule = within(screen.getByRole("group", { name: `Rule ${index}` }));
      fireEvent.change(rule.getByRole("combobox", { name: "Rule type" }), { target: { value: kind } });
      fireEvent.change(rule.getByRole("spinbutton", { name: /Maximum error rate/ }), { target: { value: "0.25" } });
      const normalization = rule.getByRole<HTMLSelectElement>("combobox", { name: "Text normalization profile" });
      expect(Array.from(normalization.options, ({ value }) => value)).toEqual(["legacy_v1", "strict_unicode_v1", "vi_asr_v1"]);
      fireEvent.change(normalization, { target: { value: profile } });
    }

    fireEvent.change(screen.getByRole("textbox", { name: "Bundle ID" }), { target: { value: audioBundle.bundle_id } });
    fireEvent.click(screen.getByRole("button", { name: "Load Held-Out Samples from Bundle" }));
    await screen.findByText(/Add each model prediction/);
    const editor = screen.getByRole<HTMLTextAreaElement>("textbox", { name: /Samples \(JSON/ });
    const loaded = JSON.parse(editor.value);
    expect(loaded).toEqual([{ sample_id: "speech-test", prompt: "Transcribe the audio.", reference: "Xin chào" }]);
    const evaluate = screen.getByRole("button", { name: "Run Rubric Evaluation" });
    fireEvent.click(evaluate);
    expect(screen.getByRole("alert")).toHaveTextContent("explicit output string");
    expect(invokeMock.mock.calls.some(([command]) => command === "studio_eval_run_rubric")).toBe(false);

    const samples = [{ ...loaded[0], output: "xin chào" }];
    fireEvent.change(editor, { target: { value: JSON.stringify(samples) } });
    fireEvent.click(evaluate);
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Confirm" }));
    expect(await screen.findByText("Overall score")).toBeVisible();
    expect(invokeMock).toHaveBeenCalledWith("studio_eval_run_rubric", expect.objectContaining({
      samples,
      rubric: expect.objectContaining({ rules: [
        { rule_id: "rule-1", kind: "word_count", weight: 1, target: "2..7" },
        { rule_id: "rule-2", kind: "max_wer", weight: 1, threshold: 0.25, normalization_profile: "vi_asr_v1" },
        { rule_id: "rule-3", kind: "max_cer", weight: 1, threshold: 0.25, normalization_profile: "strict_unicode_v1" },
      ] }),
    }));
  });
});
