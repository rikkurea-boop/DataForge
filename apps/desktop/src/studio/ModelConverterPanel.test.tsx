import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, waitFor, cleanup } from "@testing-library/react";
import { ModelConverterPanel } from "./ModelConverterPanel";
import {
  convertCheckToolchains,
  convertInspectModel,
  convertLearnRecipe,
  convertPreflight,
  convertRecipes,
  convertRunModel,
  toCliPresetId,
} from "./converterIpc";
import {
  DEFAULT_CONVERSION_OPTIONS,
  type CompressionRecipe,
  type ConversionJob,
  type ConversionRequest,
  type LearnRecipeResponse,
  type ModelInspection,
  type PreflightReport,
  type VerificationSummary,
} from "./modelConverterTypes";

const mockInvoke = vi.fn();
vi.mock("@tauri-apps/api/core", () => ({
  invoke: (...args: unknown[]) => mockInvoke(...args),
}));

describe("ModelConverterPanel", () => {
  const mockInspect: ModelInspection = {
    source_path: "/models/qwen2.5-7b-instruct",
    format: "safetensors",
    architecture: "Qwen2ForCausalLM",
    size_bytes: 14_500_000_000,
    parameter_count: 7_600_000_000,
    dtype: "bfloat16",
  };

  const mockPreflightOk: PreflightReport = {
    ready: true,
    disk_free_bytes: 120_000_000_000,
    disk_required_bytes: 8_000_000_000,
    disk_ok: true,
    ram_available_bytes: 32_000_000_000,
    ram_required_bytes: 16_000_000_000,
    ram_ok: true,
    warnings: [],
    errors: [],
  };

  const mockJobCompleted: ConversionJob = {
    job_id: "conv_123456",
    status: "completed",
    preset_id: "gguf_q4_k_m",
    source_path: "/models/qwen2.5-7b-instruct",
    output_path: "/models/qwen2.5-7b-q4_k_m.gguf",
    output_size_bytes: 4_600_000_000,
    progress: 100,
  };

  const mockVerifyPass: VerificationSummary = {
    job_id: "conv_123456",
    output_path: "/models/qwen2.5-7b-q4_k_m.gguf",
    status: "PASS",
    loadable: true,
    issues: [],
  };

  let onInspect: (sourcePath: string) => Promise<ModelInspection>;
  let onPreflight: (request: ConversionRequest) => Promise<PreflightReport>;
  let onRun: (request: ConversionRequest) => Promise<ConversionJob>;
  let onVerify: (outputPath: string, jobId?: string) => Promise<VerificationSummary>;

  beforeEach(() => {
    mockInvoke.mockReset();
    delete window.__TAURI_INTERNALS__;
    onInspect = vi.fn(async () => mockInspect);
    onPreflight = vi.fn(async () => mockPreflightOk);
    onRun = vi.fn(async () => mockJobCompleted);
    onVerify = vi.fn(async () => mockVerifyPass);
  });

  afterEach(() => {
    delete window.__TAURI_INTERNALS__;
    cleanup();
  });

  it("renders Phase 1 presets and hides advanced options when simpleMode={true}", () => {
    render(
      <ModelConverterPanel
        simpleMode={true}
        locale="vi"
        onInspect={onInspect}
        onPreflight={onPreflight}
        onRun={onRun}
        onVerify={onVerify}
      />
    );

    expect(screen.getByText(/GGUF Q4_K_M/i)).toBeInTheDocument();
    expect(screen.getByText(/MLX 4-bit/i)).toBeInTheDocument();
    expect(screen.getByText(/INT8/i)).toBeInTheDocument();

    expect(screen.queryByText(/Dense\s*→\s*MoE/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/imatrix/i)).not.toBeInTheDocument();
  });

  it("renders advanced presets (Dense → MoE, FP8) when simpleMode={false}", () => {
    render(
      <ModelConverterPanel
        simpleMode={false}
        locale="vi"
        onInspect={onInspect}
        onPreflight={onPreflight}
        onRun={onRun}
        onVerify={onVerify}
      />
    );

    expect(screen.getByText(/Dense\s*→\s*MoE/i)).toBeInTheDocument();
    expect(screen.getByText(/FP8/i)).toBeInTheDocument();
  });

  it("inspects source model, runs preflight on preset selection, and shows PASS after conversion", async () => {
    render(
      <ModelConverterPanel
        simpleMode={true}
        locale="vi"
        onInspect={onInspect}
        onPreflight={onPreflight}
        onRun={onRun}
        onVerify={onVerify}
      />
    );

    const sourceInput = screen.getByRole("textbox");
    fireEvent.change(sourceInput, {
      target: { value: "/models/qwen2.5-7b-instruct" },
    });

    fireEvent.click(screen.getByRole("button", { name: /^Kiểm tra$/i }));

    await waitFor(() => {
      expect(onInspect).toHaveBeenCalledWith("/models/qwen2.5-7b-instruct");
    });

    expect(await screen.findByText(/Qwen2ForCausalLM/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /GGUF Q4_K_M/i }));

    await waitFor(() => {
      expect(onPreflight).toHaveBeenCalled();
    });

    fireEvent.click(screen.getByRole("button", { name: /^Chuyển đổi$/i }));

    await waitFor(() => {
      expect(onRun).toHaveBeenCalledTimes(1);
    });

    expect(await screen.findByText(/\bPASS\b/)).toBeInTheDocument();
  });

  it("clears stale inspection, preflight, job, verification, and error when sourcePath changes", async () => {
    render(
      <ModelConverterPanel
        simpleMode={true}
        locale="en"
        onInspect={onInspect}
        onPreflight={onPreflight}
        onRun={onRun}
        onVerify={onVerify}
      />
    );

    const sourceInput = screen.getByLabelText(/path\/to\/source\/model/i);
    fireEvent.change(sourceInput, { target: { value: "/models/qwen2.5-7b-instruct" } });
    fireEvent.click(screen.getByRole("button", { name: /^Inspect$/i }));

    expect(await screen.findByTestId("inspection-badges")).toBeInTheDocument();
    expect(await screen.findByTestId("preflight-badges")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^Convert$/i }));
    expect(await screen.findByTestId("conversion-result")).toBeInTheDocument();
    expect(await screen.findByText(/\bPASS\b/)).toBeInTheDocument();

    fireEvent.change(sourceInput, { target: { value: "/models/other-model" } });

    expect(screen.queryByTestId("inspection-badges")).not.toBeInTheDocument();
    expect(screen.queryByTestId("preflight-badges")).not.toBeInTheDocument();
    expect(screen.queryByTestId("conversion-result")).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("clamps top_k <= num_experts when num_experts is lowered and re-runs preflight", async () => {
    render(
      <ModelConverterPanel
        simpleMode={false}
        locale="en"
        defaultSourcePath="/models/qwen2.5-7b-instruct"
        onInspect={onInspect}
        onPreflight={onPreflight}
        onRun={onRun}
        onVerify={onVerify}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: /^Inspect$/i }));
    await waitFor(() => expect(onPreflight).toHaveBeenCalledTimes(1));

    const expertsInput = screen.getByLabelText("num_experts") as HTMLInputElement;
    const topKInput = screen.getByLabelText("top_k") as HTMLInputElement;

    fireEvent.change(topKInput, { target: { value: "6" } });
    expect(topKInput.value).toBe("6");

    fireEvent.change(expertsInput, { target: { value: "4" } });
    expect(expertsInput.value).toBe("4");
    expect(topKInput.value).toBe("4");

    await waitFor(() => {
      expect(onPreflight).toHaveBeenLastCalledWith(
        expect.objectContaining({
          options: expect.objectContaining({ num_experts: 4, top_k: 4 }),
        })
      );
    });
  });

  it("displays preflight.errors, preflight.warnings, and verification.issues when non-empty", async () => {
    const blockedPreflight: PreflightReport = {
      ready: false,
      disk_free_bytes: 1_000_000_000,
      disk_required_bytes: 8_000_000_000,
      disk_ok: false,
      ram_available_bytes: 32_000_000_000,
      ram_required_bytes: 16_000_000_000,
      ram_ok: true,
      warnings: ["Lossy 4-bit quantization enabled"],
      errors: ["Insufficient disk space on target volume"],
    };

    const failVerify: VerificationSummary = {
      job_id: "conv_123456",
      output_path: "/models/qwen2.5-7b-q4_k_m.gguf",
      status: "FAIL",
      loadable: false,
      issues: ["GGUF tensor header checksum mismatch"],
    };

    onPreflight = vi
      .fn()
      .mockResolvedValueOnce(blockedPreflight)
      .mockResolvedValueOnce(mockPreflightOk);
    onVerify = vi.fn(async () => failVerify);

    render(
      <ModelConverterPanel
        simpleMode={true}
        locale="en"
        defaultSourcePath="/models/qwen2.5-7b-instruct"
        onInspect={onInspect}
        onPreflight={onPreflight}
        onRun={onRun}
        onVerify={onVerify}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: /^Inspect$/i }));

    expect(await screen.findByText(/Insufficient disk space on target volume/i)).toBeInTheDocument();
    expect(screen.getByText(/Lossy 4-bit quantization enabled/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Convert$/i })).toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: /MLX 4-bit/i }));
    await waitFor(() => expect(screen.getByRole("button", { name: /^Convert$/i })).not.toBeDisabled());

    fireEvent.click(screen.getByRole("button", { name: /^Convert$/i }));
    expect(await screen.findByText(/GGUF tensor header checksum mismatch/i)).toBeInTheDocument();
  });

  it("ignores out-of-order preflight responses during rapid preset switching", async () => {
    let resolveFirst!: (report: PreflightReport) => void;
    let resolveSecond!: (report: PreflightReport) => void;

    onPreflight = vi
      .fn()
      .mockImplementationOnce(() => Promise.resolve(mockPreflightOk))
      .mockImplementationOnce(
        () =>
          new Promise<PreflightReport>((resolve) => {
            resolveFirst = resolve;
          })
      )
      .mockImplementationOnce(
        () =>
          new Promise<PreflightReport>((resolve) => {
            resolveSecond = resolve;
          })
      );

    render(
      <ModelConverterPanel
        simpleMode={true}
        locale="en"
        defaultSourcePath="/models/qwen2.5-7b-instruct"
        onInspect={onInspect}
        onPreflight={onPreflight}
        onRun={onRun}
        onVerify={onVerify}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: /^Inspect$/i }));
    await waitFor(() => expect(onPreflight).toHaveBeenCalledTimes(1));

    fireEvent.click(screen.getByRole("button", { name: /MLX 4-bit/i }));
    fireEvent.click(screen.getByRole("button", { name: /GGUF Q8_0/i }));

    resolveSecond({ ...mockPreflightOk, errors: [], warnings: ["Latest preset ready"] });
    expect(await screen.findByText("Latest preset ready")).toBeInTheDocument();

    resolveFirst({
      ...mockPreflightOk,
      ready: false,
      errors: ["Stale preset error should be ignored"],
    });

    await waitFor(() => {
      expect(screen.queryByText("Stale preset error should be ignored")).not.toBeInTheDocument();
    });
    expect(screen.getByText("Latest preset ready")).toBeInTheDocument();
  });

  it("shows base_model_path input for LoRA merge preset and syncs defaultSourcePath until manually edited", async () => {
    const { rerender } = render(
      <ModelConverterPanel
        simpleMode={true}
        locale="en"
        defaultSourcePath="/models/initial"
        onInspect={onInspect}
        onPreflight={onPreflight}
        onRun={onRun}
        onVerify={onVerify}
      />
    );

    const sourceInput = screen.getByLabelText(/path\/to\/source\/model/i) as HTMLInputElement;
    expect(sourceInput.value).toBe("/models/initial");

    rerender(
      <ModelConverterPanel
        simpleMode={true}
        locale="en"
        defaultSourcePath="/models/updated-from-prop"
        onInspect={onInspect}
        onPreflight={onPreflight}
        onRun={onRun}
        onVerify={onVerify}
      />
    );
    expect(sourceInput.value).toBe("/models/updated-from-prop");

    fireEvent.change(sourceInput, { target: { value: "/models/manual-edit" } });
    rerender(
      <ModelConverterPanel
        simpleMode={true}
        locale="en"
        defaultSourcePath="/models/should-not-overwrite"
        onInspect={onInspect}
        onPreflight={onPreflight}
        onRun={onRun}
        onVerify={onVerify}
      />
    );
    expect(sourceInput.value).toBe("/models/manual-edit");

    fireEvent.click(screen.getByRole("button", { name: /Merge LoRA/i }));
    const baseInput = screen.getByTestId("base-model-path-input") as HTMLInputElement;
    fireEvent.change(baseInput, { target: { value: "/models/base-llama" } });
    fireEvent.click(screen.getByRole("button", { name: /^Convert$/i }));

    await waitFor(() => {
      expect(onRun).toHaveBeenCalledWith(
        expect.objectContaining({
          preset_id: "merge_lora",
          options: expect.objectContaining({ base_model_path: "/models/base-llama" }),
        })
      );
    });
  });

  it("loads recipes, selects a recipe, learns a new recipe, and renders NEEDS_HEALING badge", async () => {
    const builtinRecipe: CompressionRecipe = {
      id: "unsloth-dynamic-2.0",
      name: "Unsloth Dynamic 2.0",
      target_format: "gguf",
      base_quantization: "Q4_K_M",
      use_imatrix: true,
      rules: [
        { pattern: "token_embd", quantization: "Q6_K" },
        { pattern: "output", quantization: "Q6_K" },
      ],
      builtin: true,
    };

    const learnedRecipe: CompressionRecipe = {
      id: "qwen-custom-q4",
      name: "Qwen Custom Q4",
      target_format: "gguf",
      base_quantization: "Q4_K_M",
      use_imatrix: true,
      rules: [
        { pattern: "token_embd", quantization: "Q6_K" },
        { pattern: "output", quantization: "Q6_K" },
        { pattern: "attn_v", quantization: "Q5_K_M" },
        { pattern: "ffn_down", quantization: "Q5_K_M" },
        { pattern: "ffn_gate", quantization: "Q4_K_M" },
      ],
      builtin: false,
    };

    let currentRecipes: CompressionRecipe[] = [builtinRecipe];
    const onListRecipes = vi.fn(async () => [...currentRecipes]);
    const onLearnRecipe = vi.fn(async (): Promise<LearnRecipeResponse> => {
      currentRecipes = [builtinRecipe, learnedRecipe];
      return { recipe: learnedRecipe, saved_path: "/tmp/qwen-custom-q4.json" };
    });
    const onRunNeedsHealing = vi.fn(async (): Promise<ConversionJob> => ({
      ...mockJobCompleted,
      metadata: { needs_healing: true, quality_verdict: "WARN" },
    }));

    render(
      <ModelConverterPanel
        simpleMode={true}
        locale="en"
        defaultSourcePath="/models/qwen2.5-7b-instruct"
        onInspect={onInspect}
        onPreflight={onPreflight}
        onRun={onRunNeedsHealing}
        onVerify={onVerify}
        onListRecipes={onListRecipes}
        onLearnRecipe={onLearnRecipe}
      />
    );

    const recipeSelect = (await screen.findByLabelText(/^Recipe$/i)) as HTMLSelectElement;
    await waitFor(() => {
      expect(screen.getByRole("option", { name: "Unsloth Dynamic 2.0" })).toBeInTheDocument();
    });

    fireEvent.change(recipeSelect, { target: { value: "unsloth-dynamic-2.0" } });
    expect(screen.getByTestId("recipe-summary-badge")).toHaveTextContent("Q4_K_M · 2 rules");

    fireEvent.click(screen.getByTestId("toggle-learn-recipe-btn"));
    const learnInput = screen.getByTestId("learn-recipe-input");
    fireEvent.change(learnInput, { target: { value: "/models/ref-q4.gguf" } });
    fireEvent.click(screen.getByTestId("learn-recipe-submit"));

    await waitFor(() => {
      expect(onLearnRecipe).toHaveBeenCalledWith("/models/ref-q4.gguf");
    });

    await waitFor(() => {
      expect(recipeSelect.value).toBe("qwen-custom-q4");
    });
    expect(screen.getByTestId("recipe-summary-badge")).toHaveTextContent("Q4_K_M · 5 rules");

    fireEvent.click(screen.getByRole("button", { name: /^Convert$/i }));
    await waitFor(() => {
      expect(onRunNeedsHealing).toHaveBeenCalledWith(
        expect.objectContaining({
          options: expect.objectContaining({ recipe_id: "qwen-custom-q4" }),
        })
      );
    });

    expect(await screen.findByTestId("needs-healing-badge")).toHaveTextContent("NEEDS_HEALING");
  });
});

describe("converterIpc", () => {
  beforeEach(() => {
    mockInvoke.mockReset();
    delete window.__TAURI_INTERNALS__;
  });

  afterEach(() => {
    delete window.__TAURI_INTERNALS__;
  });

  it("maps all preset IDs in toCliPresetId and handles web preview cleanly", async () => {
    expect(toCliPresetId("gguf_q4_k_m")).toBe("gguf-q4_k_m");
    expect(toCliPresetId("gguf_q5_k_m")).toBe("gguf-q5_k_m");
    expect(toCliPresetId("gguf_q8_0")).toBe("gguf-q8_0");
    expect(toCliPresetId("mlx_4bit")).toBe("mlx-4bit");
    expect(toCliPresetId("merge_lora")).toBe("merge_lora");
    expect(toCliPresetId("int8")).toBe("int8");
    expect(toCliPresetId("nf4_4bit")).toBe("nf4_4bit");
    expect(toCliPresetId("fp8")).toBe("fp8");
    expect(toCliPresetId("dense_to_moe")).toBe("dense_to_moe");

    const inspected = await convertInspectModel({ sourcePath: "/models/demo" });
    expect(inspected.architecture).toMatch(/Preview/i);
  });

  it("normalizes toolchain arrays, disk null/zero preflight, and blocked run blockers", async () => {
    window.__TAURI_INTERNALS__ = {};

    mockInvoke.mockResolvedValueOnce([
      { name: "llama-quantize", kind: "binary", available: true, path_or_version: "/usr/bin/llama-quantize" },
      { name: "mlx_lm", kind: "python_package", available: false, path_or_version: null },
    ]);
    const tc = await convertCheckToolchains();
    expect(tc.ready).toBe(true);
    expect(tc.toolchains).toHaveLength(2);
    expect(tc.toolchains[0].path).toBe("/usr/bin/llama-quantize");

    mockInvoke.mockResolvedValueOnce({
      status: "ready",
      available_disk_bytes: null,
      estimated_output_bytes: 4_000_000_000,
      blockers: [],
      warnings: [],
    });
    const nullDiskPreflight = await convertPreflight({
      source_path: "/models/demo",
      preset_id: "dense_to_moe",
      target_format: "moe_safetensors",
      options: {
        ...DEFAULT_CONVERSION_OPTIONS,
        group_size: 32,
        allow_lossy: true,
        imatrix: true,
        imatrix_path: "/tmp/imatrix.dat",
        num_experts: 8,
        top_k: 12,
      },
    });
    expect(nullDiskPreflight.disk_ok).toBe(true);
    expect(nullDiskPreflight.warnings.some((w) => /disk space/i.test(w))).toBe(true);
    expect(mockInvoke).toHaveBeenLastCalledWith("convert_preflight", {
      req: expect.objectContaining({
        presetId: "dense_to_moe",
        groupSize: 32,
        allowLossy: true,
        imatrix: true,
        imatrixPath: "/tmp/imatrix.dat",
        experts: 8,
        topK: 8,
      }),
    });

    mockInvoke.mockResolvedValueOnce({
      status: "ready",
      available_disk_bytes: 0,
      estimated_output_bytes: 4_000_000_000,
      blockers: [],
      warnings: [],
    });
    const zeroDiskPreflight = await convertPreflight({
      source_path: "/models/demo",
      preset_id: "gguf_q4_k_m",
      target_format: "gguf",
      options: DEFAULT_CONVERSION_OPTIONS,
    });
    expect(zeroDiskPreflight.disk_ok).toBe(false);
    expect(zeroDiskPreflight.ready).toBe(false);

    mockInvoke.mockResolvedValueOnce({
      status: "blocked",
      output_dir: "/models/out-blocked",
      output_size_bytes: 0,
      plan: { blockers: ["Missing llama-quantize", "Source path missing"] },
    });
    const blockedRun = await convertRunModel({
      source_path: "/models/demo",
      preset_id: "gguf_q4_k_m",
      target_format: "gguf",
      options: DEFAULT_CONVERSION_OPTIONS,
    });
    expect(blockedRun.status).toBe("failed");
    expect(blockedRun.output_path).toBe("/models/out-blocked");
    expect(blockedRun.error).toContain("Missing llama-quantize");
    expect(blockedRun.error).toContain("Source path missing");
  });

  it("loads fallback SOTA recipes in web mode and forwards recipeId & learn_recipe in Tauri mode", async () => {
    const webRecipes = await convertRecipes();
    expect(webRecipes.length).toBe(4);
    expect(webRecipes.every((r) => r.builtin)).toBe(true);
    expect(webRecipes.map((r) => r.id)).toEqual([
      "unsloth_dynamic_q4",
      "sota_iq4_xs_imatrix",
      "mlx_mixed_high_quality",
      "mlx_q6_near_lossless",
    ]);

    const webLearned = await convertLearnRecipe("/models/qwen3-4b.gguf");
    expect(webLearned.recipe.builtin).toBe(false);
    expect(webLearned.recipe.rules.length).toBeGreaterThan(0);

    window.__TAURI_INTERNALS__ = {};
    mockInvoke.mockResolvedValueOnce({
      recipe: {
        id: "learned-1",
        name: "Learned 1",
        target_format: "gguf",
        base_quantization: "Q4_K_M",
        rules: [{ pattern: "output", quantization: "Q6_K" }],
        builtin: false,
      },
      saved_path: "/tmp/learned-1.json",
    });

    const tauriLearned = await convertLearnRecipe("/models/ref.gguf", "learned-1", "Learned 1");
    expect(mockInvoke).toHaveBeenLastCalledWith("convert_learn_recipe", {
      sourcePath: "/models/ref.gguf",
      recipeId: "learned-1",
      name: "Learned 1",
    });
    expect(tauriLearned.recipe.id).toBe("learned-1");

    mockInvoke.mockResolvedValueOnce({
      job_id: "conv-heal",
      status: "completed",
      output_path: "/models/out.gguf",
      output_size_bytes: 1024,
      metadata: { needs_healing: true, quality_verdict: "NEEDS_HEALING" },
    });
    const runRes = await convertRunModel({
      source_path: "/models/demo",
      preset_id: "gguf_q4_k_m",
      target_format: "gguf",
      options: { ...DEFAULT_CONVERSION_OPTIONS, recipe_id: "learned-1" },
    });
    expect(mockInvoke).toHaveBeenLastCalledWith("convert_run_model", {
      req: expect.objectContaining({ recipeId: "learned-1" }),
    });
    expect(runRes.metadata?.needs_healing).toBe(true);
  });
});
