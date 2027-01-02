import { invoke } from "@tauri-apps/api/core";
import { mapDesktopIpcError } from "../desktopIpc";
import {
  DEFAULT_CONVERSION_OPTIONS,
  type CompressionRecipe,
  type CompressionRecipeRule,
  type ConversionJob,
  type ConversionRequest,
  type ConversionResultMetadata,
  type LearnRecipeResponse,
  type ModelFormat,
  type ModelInspection,
  type PreflightReport,
  type VerificationStatus,
  type VerificationSummary,
} from "./modelConverterTypes";

export interface ConvertPreset {
  id: string;
  label: string;
  targetFormat: string;
  quantization?: string;
  description?: string;
}

export interface ConvertPresetsResponse {
  presets: ConvertPreset[];
  fallback?: boolean;
}

export interface ToolchainStatus {
  name: string;
  kind?: string;
  available: boolean;
  version?: string | null;
  path?: string | null;
  path_or_version?: string | null;
  error?: string | null;
}

export interface ConvertToolchainsResponse {
  toolchains: ToolchainStatus[];
  ready: boolean;
  fallback?: boolean;
}

export interface ConvertInspectRequest {
  sourcePath: string;
}

export interface ConvertPreflightRequest {
  sourcePath: string;
  presetId: string;
  outputPath?: string;
  baseModelPath?: string;
  recipeId?: string;
  groupSize?: number;
  allowLossy?: boolean;
  imatrix?: boolean;
  imatrixPath?: string;
  experts?: number;
  topK?: number;
}

export interface ConvertRunRequest {
  sourcePath: string;
  presetId: string;
  outputPath: string;
  baseModelPath?: string;
  recipeId?: string;
  dryRun?: boolean;
  groupSize?: number;
  allowLossy?: boolean;
  imatrix?: boolean;
  imatrixPath?: string;
  experts?: number;
  topK?: number;
}

export interface ConvertVerifyRequest {
  outputPath: string;
}

declare global {
  interface Window {
    __TAURI_INTERNALS__?: unknown;
  }
}

export function isTauriRuntime(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.__TAURI_INTERNALS__ !== "undefined"
  );
}

async function invokeOrFallback<T>(
  command: string,
  payload: Record<string, unknown> | undefined,
  fallbackFactory: () => T
): Promise<T> {
  if (!isTauriRuntime()) {
    return fallbackFactory();
  }
  try {
    return await invoke<T>(command, payload);
  } catch (error) {
    throw mapDesktopIpcError(error, true);
  }
}

function normalizeModelFormat(raw: unknown): ModelFormat {
  const val = String(raw ?? "unknown").toLowerCase();
  if (val.includes("safetensor") || val === "hf_safetensors" || val === "hf") return "safetensors";
  if (val.includes("gguf")) return "gguf";
  if (val.includes("mlx")) return "mlx";
  if (val.includes("lora")) return "lora_adapter";
  if (val.includes("onnx")) return "onnx";
  if (val.includes("pytorch") || val.includes("bin")) return "pytorch";
  return "unknown";
}

const PANEL_TO_CLI_PRESET_ID: Record<string, string> = {
  gguf_q4_k_m: "gguf-q4_k_m",
  gguf_q5_k_m: "gguf-q5_k_m",
  gguf_q8_0: "gguf-q8_0",
  mlx_4bit: "mlx-4bit",
  merge_lora: "merge_lora",
  int8: "int8",
  nf4_4bit: "nf4_4bit",
  fp8: "fp8",
  dense_to_moe: "dense_to_moe",
};

export function toCliPresetId(panelPresetId: string): string {
  return PANEL_TO_CLI_PRESET_ID[panelPresetId] ?? panelPresetId;
}

function buildSafeAdvancedPayload(request: ConversionRequest): {
  groupSize?: number;
  allowLossy: boolean;
  imatrix: boolean;
  imatrixPath?: string;
  experts?: number;
  topK?: number;
} {
  const opts = request.options ?? DEFAULT_CONVERSION_OPTIONS;
  const groupSize =
    typeof opts.group_size === "number" &&
    Number.isFinite(opts.group_size) &&
    opts.group_size > 0
      ? Math.trunc(opts.group_size)
      : undefined;
  const allowLossy = Boolean(opts.allow_lossy);
  const imatrix = Boolean(opts.imatrix);
  const imatrixPath =
    imatrix && typeof opts.imatrix_path === "string" && opts.imatrix_path.trim().length > 0
      ? opts.imatrix_path.trim()
      : undefined;

  const isMoe =
    request.target_format === "moe_safetensors" ||
    request.preset_id.includes("moe") ||
    opts.num_experts !== DEFAULT_CONVERSION_OPTIONS.num_experts ||
    opts.top_k !== DEFAULT_CONVERSION_OPTIONS.top_k;

  let experts: number | undefined;
  let topK: number | undefined;
  if (isMoe) {
    if (typeof opts.num_experts === "number" && Number.isFinite(opts.num_experts)) {
      experts = Math.max(2, Math.trunc(opts.num_experts));
    }
    if (typeof opts.top_k === "number" && Number.isFinite(opts.top_k)) {
      const normalizedTopK = Math.max(1, Math.trunc(opts.top_k));
      topK = experts !== undefined ? Math.min(normalizedTopK, experts) : normalizedTopK;
    }
  }

  return {
    groupSize,
    allowLossy,
    imatrix,
    imatrixPath,
    experts,
    topK,
  };
}

export async function convertListPresets(): Promise<ConvertPresetsResponse> {
  const raw = await invokeOrFallback<unknown>(
    "convert_list_presets",
    undefined,
    () => ({
      fallback: true,
      presets: [
        {
          id: "gguf-q4_k_m",
          label: "GGUF Q4_K_M",
          targetFormat: "gguf",
          quantization: "Q4_K_M",
        },
        {
          id: "mlx-4bit",
          label: "MLX 4-bit",
          targetFormat: "mlx",
          quantization: "4bit",
        },
      ],
    })
  );

  if (Array.isArray(raw)) {
    return {
      presets: raw.map((item) => {
        const rec = item as Record<string, unknown>;
        return {
          id: String(rec.id ?? ""),
          label: String(rec.name ?? rec.label ?? rec.id ?? ""),
          targetFormat: String(rec.target_format ?? rec.targetFormat ?? "gguf"),
          quantization: rec.quantization ? String(rec.quantization) : undefined,
          description: rec.description ? String(rec.description) : undefined,
        };
      }),
    };
  }
  return raw as ConvertPresetsResponse;
}

function normalizeToolchainItem(item: unknown): ToolchainStatus {
  const rec = (item && typeof item === "object" ? item : {}) as Record<string, unknown>;
  const kind = typeof rec.kind === "string" ? rec.kind : undefined;
  const pathOrVersion =
    rec.path_or_version != null ? String(rec.path_or_version) : null;
  const version =
    rec.version !== undefined
      ? rec.version != null
        ? String(rec.version)
        : null
      : kind === "python_package"
        ? pathOrVersion
        : null;
  const path =
    rec.path !== undefined
      ? rec.path != null
        ? String(rec.path)
        : null
      : kind === "binary"
        ? pathOrVersion
        : null;

  return {
    name: String(rec.name ?? rec.backend ?? ""),
    kind,
    available: Boolean(rec.available),
    version,
    path,
    path_or_version: pathOrVersion,
    error: rec.error != null ? String(rec.error) : null,
  };
}

export async function convertCheckToolchains(): Promise<ConvertToolchainsResponse> {
  const raw = await invokeOrFallback<unknown>(
    "convert_check_toolchains",
    undefined,
    () => ({
      fallback: true,
      ready: false,
      toolchains: [
        {
          name: "dataforge-cli",
          available: false,
          version: null,
          path: null,
          error: "Tauri desktop runtime is not available in web/test mode.",
        },
      ],
    })
  );

  if (Array.isArray(raw)) {
    const toolchains = raw.map(normalizeToolchainItem);
    return {
      toolchains,
      ready: toolchains.some((t) => t.available),
    };
  }

  const obj = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const toolchains = Array.isArray(obj.toolchains)
    ? obj.toolchains.map(normalizeToolchainItem)
    : [];
  const ready =
    typeof obj.ready === "boolean"
      ? obj.ready
      : toolchains.some((t) => t.available);

  return {
    toolchains,
    ready,
    ...(typeof obj.fallback === "boolean" ? { fallback: obj.fallback } : {}),
  };
}

export async function convertInspectModel(
  req: ConvertInspectRequest
): Promise<ModelInspection> {
  const raw = await invokeOrFallback<Record<string, unknown>>(
    "convert_inspect_model",
    { req },
    () => ({
      source_path: req.sourcePath,
      detected_format: req.sourcePath.toLowerCase().endsWith(".gguf")
        ? "gguf"
        : "safetensors",
      architecture: "Preview (Web Mode)",
      total_size_bytes: 0,
      file_count: 1,
      is_lora_adapter: false,
      base_model_hint: null,
    })
  );

  return {
    source_path: String(raw.source_path ?? req.sourcePath),
    format: normalizeModelFormat(raw.detected_format ?? raw.format),
    architecture: String(raw.architecture ?? raw.model_type ?? "Unknown"),
    size_bytes: Number(raw.total_size_bytes ?? raw.size_bytes ?? 0),
    is_lora: Boolean(raw.is_lora_adapter ?? raw.is_lora ?? false),
    base_model_path: (raw.base_model_hint ?? raw.base_model_path ?? null) as string | null,
    files_count: Number(raw.file_count ?? raw.files_count ?? 0),
  };
}

export const BUILTIN_SOTA_RECIPES: readonly CompressionRecipe[] = [
  {
    id: "unsloth_dynamic_q4",
    name: "Unsloth Dynamic Q4_K_M (2.0 Style)",
    target_format: "gguf",
    base_quantization: "Q4_K_M",
    group_size: null,
    use_imatrix: true,
    source_kind: "builtin",
    rules: [
      { pattern: "token_embd", quantization: "Q6_K" },
      { pattern: "output", quantization: "Q6_K" },
      { pattern: "attn_v", quantization: "Q6_K" },
      { pattern: "ffn_down", quantization: "Q5_K" },
      { pattern: "ffn_gate_inp", quantization: "F32" },
    ],
    builtin: true,
    description: "Dynamic mixed-precision GGUF Q4_K_M recipe preserving embeddings and sensitive projections.",
  },
  {
    id: "sota_iq4_xs_imatrix",
    name: "SOTA IQ4_XS + imatrix (High Quality / Compact)",
    target_format: "gguf",
    base_quantization: "IQ4_XS",
    group_size: null,
    use_imatrix: true,
    source_kind: "builtin",
    rules: [
      { pattern: "token_embd", quantization: "Q6_K" },
      { pattern: "output", quantization: "Q6_K" },
      { pattern: "attn_v", quantization: "Q6_K" },
      { pattern: "ffn_gate_inp", quantization: "F32" },
    ],
    builtin: true,
    description: "Importance-matrix calibrated IQ4_XS recipe keeping sensitive projections at elevated precision.",
  },
  {
    id: "mlx_mixed_high_quality",
    name: "MLX Mixed-Bit High Quality (4-bit Base + 6/8-bit Sensitive)",
    target_format: "mlx",
    base_quantization: "4-bit",
    group_size: 64,
    use_imatrix: false,
    source_kind: "builtin",
    rules: [
      { pattern: "embed_tokens", bits: 6 },
      { pattern: "lm_head", bits: 8 },
      { pattern: "v_proj", bits: 6 },
      { pattern: "o_proj", bits: 6 },
    ],
    builtin: true,
    description: "Apple Silicon MLX mixed-bit recipe using 4-bit base weights while protecting sensitive layers.",
  },
  {
    id: "mlx_q6_near_lossless",
    name: "MLX 6-bit Near-Lossless (8-bit LM Head)",
    target_format: "mlx",
    base_quantization: "6-bit",
    group_size: 64,
    use_imatrix: false,
    source_kind: "builtin",
    rules: [
      { pattern: "lm_head", bits: 8 },
    ],
    builtin: true,
    description: "Near-lossless 6-bit MLX quantization with group_size=64 and 8-bit LM head.",
  },
];

function normalizeRecipe(item: unknown): CompressionRecipe {
  const rec = (item && typeof item === "object" ? item : {}) as Record<string, unknown>;
  const rules = Array.isArray(rec.rules)
    ? (rec.rules as CompressionRecipeRule[])
    : [];
  return {
    id: String(rec.id ?? ""),
    name: String(rec.name ?? rec.id ?? ""),
    target_format: String(rec.target_format ?? rec.targetFormat ?? "gguf"),
    base_quantization:
      rec.base_quantization != null
        ? String(rec.base_quantization)
        : rec.baseQuantization != null
          ? String(rec.baseQuantization)
          : undefined,
    group_size:
      typeof rec.group_size === "number"
        ? rec.group_size
        : typeof rec.groupSize === "number"
          ? rec.groupSize
          : null,
    use_imatrix: Boolean(rec.use_imatrix ?? rec.useImatrix ?? false),
    source_kind: rec.source_kind != null ? String(rec.source_kind) : undefined,
    rules,
    builtin: Boolean(rec.builtin ?? false),
    description: rec.description != null ? String(rec.description) : undefined,
  };
}

export async function convertRecipes(): Promise<CompressionRecipe[]> {
  const raw = await invokeOrFallback<unknown>(
    "convert_recipes",
    undefined,
    () => ({ recipes: BUILTIN_SOTA_RECIPES })
  );
  if (Array.isArray(raw)) {
    return raw.map(normalizeRecipe);
  }
  const obj = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  if (Array.isArray(obj.recipes)) {
    return obj.recipes.map(normalizeRecipe);
  }
  return [...BUILTIN_SOTA_RECIPES];
}

export async function convertLearnRecipe(
  sourcePath: string,
  recipeId?: string,
  name?: string
): Promise<LearnRecipeResponse> {
  const trimmedSource = sourcePath.trim();
  const baseName =
    trimmedSource
      .replace(/\/+$/, "")
      .split(/[\\/]/)
      .pop()
      ?.replace(/\.[^.]+$/, "") || "learned-model";
  const slug =
    (recipeId?.trim() || baseName)
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, "-")
      .replace(/^-+|-+$/g, "") || "learned-recipe";

  const raw = await invokeOrFallback<Record<string, unknown>>(
    "convert_learn_recipe",
    {
      sourcePath: trimmedSource,
      recipeId: recipeId?.trim() || undefined,
      name: name?.trim() || undefined,
    },
    () => ({
      recipe: {
        id: slug,
        name: name?.trim() || `Learned: ${baseName}`,
        target_format: trimmedSource.toLowerCase().endsWith(".gguf") ? "gguf" : "mlx",
        base_quantization: trimmedSource.toLowerCase().endsWith(".gguf") ? "Q4_K_M" : "4bit",
        group_size: trimmedSource.toLowerCase().endsWith(".gguf") ? null : 64,
        use_imatrix: trimmedSource.toLowerCase().endsWith(".gguf"),
        source_kind: "learned",
        rules: [
          { pattern: "token_embd", quantization: "Q6_K" },
          { pattern: "output", quantization: "Q6_K" },
          { pattern: "attn_v", quantization: "Q5_K_M" },
          { pattern: "ffn_down", quantization: "Q5_K_M" },
          { pattern: "ffn_gate", quantization: "Q4_K_M" },
        ],
        builtin: false,
        description: `Learned from ${baseName}`,
      },
      saved_path: `.dataforge/recipes/${slug}.json`,
    })
  );

  const rawRecipe =
    raw.recipe && typeof raw.recipe === "object" ? raw.recipe : raw;
  return {
    recipe: normalizeRecipe(rawRecipe),
    saved_path: raw.saved_path != null ? String(raw.saved_path) : undefined,
  };
}

export async function convertPreflight(
  request: ConversionRequest
): Promise<PreflightReport> {
  const opts = request.options ?? DEFAULT_CONVERSION_OPTIONS;
  const advanced = buildSafeAdvancedPayload(request);
  const payload: ConvertPreflightRequest = {
    sourcePath: request.source_path,
    presetId: toCliPresetId(request.preset_id),
    outputPath: opts.output_path?.trim() || undefined,
    baseModelPath: opts.base_model_path?.trim() || undefined,
    recipeId: opts.recipe_id?.trim() || undefined,
    groupSize: advanced.groupSize,
    allowLossy: advanced.allowLossy,
    imatrix: advanced.imatrix,
    imatrixPath: advanced.imatrixPath,
    experts: advanced.experts,
    topK: advanced.topK,
  };

  const raw = await invokeOrFallback<Record<string, unknown>>(
    "convert_preflight",
    { req: payload },
    () => ({
      status: "ready",
      available_disk_bytes: 120 * 1024 * 1024 * 1024,
      estimated_output_bytes: 4 * 1024 * 1024 * 1024,
      blockers: [],
      warnings: ["Web preview mode: desktop runtime required to run real conversion."],
    })
  );

  const blockers = Array.isArray(raw.blockers)
    ? raw.blockers.map(String)
    : Array.isArray(raw.errors)
      ? raw.errors.map(String)
      : [];
  const warnings = Array.isArray(raw.warnings) ? raw.warnings.map(String) : [];

  const rawPreflight =
    raw.preflight && typeof raw.preflight === "object"
      ? (raw.preflight as Record<string, unknown>)
      : undefined;
  const rawDisk =
    raw.available_disk_bytes ?? raw.disk_free_bytes ?? rawPreflight?.disk_free_bytes;
  const hasDiskInfo = typeof rawDisk === "number" && Number.isFinite(rawDisk);
  const diskFree = hasDiskInfo ? rawDisk : 0;

  const rawReq =
    raw.estimated_output_bytes ?? raw.disk_required_bytes ?? raw.estimated_peak_disk_bytes ?? 0;
  const diskReq =
    typeof rawReq === "number" && Number.isFinite(rawReq) && rawReq >= 0 ? rawReq : 0;

  const diskInsufficientMentioned = blockers.some((b) => /insufficient disk|disk space/i.test(b));
  let diskOk: boolean;
  if (typeof raw.disk_ok === "boolean") {
    diskOk = raw.disk_ok;
  } else if (hasDiskInfo) {
    diskOk = diskFree >= diskReq;
  } else {
    diskOk = !diskInsufficientMentioned;
    if (!warnings.some((w) => /disk space/i.test(w))) {
      warnings.push("Available disk space is unavailable; verify free space before converting.");
    }
  }

  const rawRamAvail = raw.ram_available_bytes ?? 16 * 1024 * 1024 * 1024;
  const ramAvailable =
    typeof rawRamAvail === "number" && Number.isFinite(rawRamAvail)
      ? rawRamAvail
      : 16 * 1024 * 1024 * 1024;
  const rawRamReq = raw.ram_required_bytes ?? Math.max(diskReq, 4 * 1024 * 1024 * 1024);
  const ramRequired =
    typeof rawRamReq === "number" && Number.isFinite(rawRamReq)
      ? rawRamReq
      : Math.max(diskReq, 4 * 1024 * 1024 * 1024);
  const ramOk = typeof raw.ram_ok === "boolean" ? raw.ram_ok : true;

  const ready =
    typeof raw.ready === "boolean"
      ? raw.ready
      : (typeof raw.ok === "boolean" ? raw.ok : String(raw.status ?? "") === "ready") &&
        blockers.length === 0 &&
        diskOk;

  return {
    ready,
    disk_free_bytes: diskFree,
    disk_required_bytes: diskReq,
    disk_ok: diskOk,
    ram_available_bytes: ramAvailable,
    ram_required_bytes: ramRequired,
    ram_ok: ramOk,
    warnings,
    errors: blockers,
  };
}

export async function convertRunModel(
  request: ConversionRequest
): Promise<ConversionJob> {
  const opts = request.options ?? DEFAULT_CONVERSION_OPTIONS;
  const advanced = buildSafeAdvancedPayload(request);
  const defaultOut =
    opts.output_path?.trim() ||
    `${request.source_path.replace(/\/+$/, "")}-${request.preset_id}`;
  const payload: ConvertRunRequest = {
    sourcePath: request.source_path,
    presetId: toCliPresetId(request.preset_id),
    outputPath: defaultOut,
    baseModelPath: opts.base_model_path?.trim() || undefined,
    recipeId: opts.recipe_id?.trim() || undefined,
    dryRun: false,
    groupSize: advanced.groupSize,
    allowLossy: advanced.allowLossy,
    imatrix: advanced.imatrix,
    imatrixPath: advanced.imatrixPath,
    experts: advanced.experts,
    topK: advanced.topK,
  };

  const raw = await invokeOrFallback<Record<string, unknown>>(
    "convert_run_model",
    { req: payload },
    () => ({
      job_id: "web-preview",
      status: "failed",
      output_path: defaultOut,
      output_size_bytes: 0,
      error: "Desktop Tauri runtime is required to execute model conversion.",
    })
  );

  const ok = raw.status === "completed" || raw.success === true;
  const plan =
    raw.plan && typeof raw.plan === "object"
      ? (raw.plan as Record<string, unknown>)
      : undefined;
  const blockers = Array.isArray(plan?.blockers)
    ? plan.blockers.map(String).filter(Boolean)
    : Array.isArray(raw.blockers)
      ? raw.blockers.map(String).filter(Boolean)
      : [];

  const explicitError =
    typeof raw.error === "string" && raw.error.trim().length > 0
      ? raw.error.trim()
      : typeof raw.message === "string" && raw.message.trim().length > 0
        ? raw.message.trim()
        : null;

  let errorText: string | null = null;
  if (!ok) {
    if (explicitError) {
      errorText = explicitError;
    } else if (blockers.length > 0) {
      errorText = blockers.join("; ");
    } else if (raw.status === "blocked") {
      errorText = "Conversion blocked by preflight checks.";
    } else if (typeof raw.failed_step === "string" && raw.failed_step.trim()) {
      errorText = `Conversion failed at step: ${raw.failed_step}`;
    } else {
      errorText = "Conversion failed";
    }
  }

  const resolvedOutputPath = String(raw.output_path ?? raw.output_dir ?? defaultOut);
  const rawSize = raw.output_size_bytes ?? raw.total_size_bytes ?? 0;
  const outputSizeBytes =
    typeof rawSize === "number" && Number.isFinite(rawSize) ? rawSize : 0;

  const rawMeta =
    raw.metadata && typeof raw.metadata === "object"
      ? (raw.metadata as Record<string, unknown>)
      : undefined;
  const needsHealing = Boolean(rawMeta?.needs_healing ?? raw.needs_healing ?? false);
  const qualityVerdict =
    typeof rawMeta?.quality_verdict === "string"
      ? rawMeta.quality_verdict
      : typeof raw.quality_verdict === "string"
        ? raw.quality_verdict
        : undefined;
  const metadata: ConversionResultMetadata | undefined =
    rawMeta || needsHealing || qualityVerdict
      ? {
          ...(rawMeta ?? {}),
          ...(needsHealing ? { needs_healing: true } : {}),
          ...(qualityVerdict ? { quality_verdict: qualityVerdict } : {}),
        }
      : undefined;

  return {
    job_id: String(raw.job_id ?? `conv-${Date.now()}`),
    status: ok ? "completed" : "failed",
    preset_id: request.preset_id,
    source_path: request.source_path,
    output_path: resolvedOutputPath,
    output_size_bytes: outputSizeBytes,
    progress: ok ? 100 : 0,
    error: errorText,
    ...(needsHealing ? { needs_healing: true } : {}),
    ...(qualityVerdict ? { quality_verdict: qualityVerdict } : {}),
    ...(metadata ? { metadata } : {}),
  };
}

export async function convertVerifyModel(
  outputPath: string,
  jobId?: string
): Promise<VerificationSummary> {
  const payload: ConvertVerifyRequest = { outputPath };
  const raw = await invokeOrFallback<Record<string, unknown>>(
    "convert_verify_model",
    { req: payload },
    () => ({
      passed: false,
      output_path: outputPath,
      checks: [
        {
          name: "runtime",
          passed: false,
          detail: "Verification requires the Tauri desktop runtime.",
        },
      ],
    })
  );

  const passed = Boolean(raw.passed ?? raw.verified ?? false);
  const checks = Array.isArray(raw.checks)
    ? (raw.checks as Array<Record<string, unknown>>)
    : [];
  const issues = checks
    .filter((c) => !c.passed)
    .map((c) => String(c.detail ?? c.name ?? "Check failed"));
  const status: VerificationStatus = passed ? "PASS" : "FAIL";

  return {
    job_id: jobId ?? "verify",
    output_path: String(raw.output_path ?? outputPath),
    status,
    loadable: passed,
    metrics: checks.map((c) => ({
      name: String(c.name ?? "check"),
      value: String(c.detail ?? (c.passed ? "OK" : "FAIL")),
      status: c.passed ? "PASS" : "FAIL",
    })),
    issues,
  };
}

export const modelConverterPanelHandlers = {
  onInspect: (sourcePath: string) => convertInspectModel({ sourcePath }),
  onPreflight: (request: ConversionRequest) => convertPreflight(request),
  onRun: (request: ConversionRequest) => convertRunModel(request),
  onVerify: (outputPath: string, jobId?: string) => convertVerifyModel(outputPath, jobId),
  onListRecipes: () => convertRecipes(),
  onLearnRecipe: (sourcePath: string, recipeId?: string, name?: string) =>
    convertLearnRecipe(sourcePath, recipeId, name),
};
