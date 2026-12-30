export type ConverterLocale = 'vi' | 'en';

export type ModelFormat =
  | 'safetensors'
  | 'gguf'
  | 'mlx'
  | 'pytorch'
  | 'onnx'
  | 'lora_adapter'
  | 'unknown';

export type ConversionTargetFormat =
  | 'gguf'
  | 'mlx'
  | 'bitsandbytes'
  | 'fp8'
  | 'merged_safetensors'
  | 'moe_safetensors';

export type VerificationStatus = 'PASS' | 'WARN' | 'FAIL';

export type JobStatus = 'idle' | 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';

export interface ModelInspection {
  source_path: string;
  format: ModelFormat;
  architecture: string;
  parameter_count?: number;
  size_bytes: number;
  dtype?: string;
  num_layers?: number;
  hidden_size?: number;
  vocab_size?: number;
  is_lora?: boolean;
  base_model_path?: string | null;
  files_count?: number;
}

export interface CompressionRecipeRule {
  pattern?: string;
  layer_pattern?: string;
  quantization?: string;
  dtype?: string;
  bits?: number;
  [key: string]: unknown;
}

export interface CompressionRecipe {
  id: string;
  name: string;
  target_format: string;
  base_quantization?: string;
  group_size?: number | null;
  use_imatrix?: boolean;
  source_kind?: string;
  rules: CompressionRecipeRule[];
  builtin: boolean;
  description?: string;
}

export interface LearnRecipeResponse {
  recipe: CompressionRecipe;
  saved_path?: string;
}

export interface ConversionOptions {
  imatrix: boolean;
  imatrix_path?: string;
  group_size: 32 | 64 | 128;
  num_experts: number;
  top_k: number;
  allow_lossy: boolean;
  base_model_path?: string;
  output_path?: string;
  recipe_id?: string;
}

export interface ConversionPreset {
  id: string;
  label: string;
  target_format: ConversionTargetFormat;
  quantization?: string;
  advanced_only: boolean;
  requires_lora?: boolean;
  supports_imatrix?: boolean;
  supports_group_size?: boolean;
  supports_moe?: boolean;
  default_lossy: boolean;
}

export interface PreflightReport {
  ready: boolean;
  disk_free_bytes: number;
  disk_required_bytes: number;
  disk_ok: boolean;
  ram_available_bytes: number;
  ram_required_bytes: number;
  ram_ok: boolean;
  vram_available_bytes?: number;
  warnings: string[];
  errors: string[];
}

export interface ConversionRequest {
  source_path: string;
  preset_id: string;
  target_format: ConversionTargetFormat;
  quantization?: string;
  options: ConversionOptions;
}

export interface ConversionResultMetadata {
  needs_healing?: boolean;
  quality_verdict?: string;
  [key: string]: unknown;
}

export interface ConversionJob {
  job_id: string;
  status: JobStatus;
  preset_id: string;
  source_path: string;
  output_path: string;
  output_size_bytes: number;
  progress: number;
  started_at?: string;
  finished_at?: string;
  duration_ms?: number;
  error?: string | null;
  needs_healing?: boolean;
  quality_verdict?: string;
  metadata?: ConversionResultMetadata;
}

export type ConversionResult = ConversionJob;

export interface VerificationMetric {
  name: string;
  value: string;
  status: VerificationStatus;
}

export interface VerificationSummary {
  job_id: string;
  output_path: string;
  status: VerificationStatus;
  checked_at?: string;
  tensor_count?: number;
  loadable: boolean;
  metrics?: VerificationMetric[];
  issues: string[];
}

export const DEFAULT_CONVERSION_OPTIONS: ConversionOptions = {
  imatrix: false,
  imatrix_path: '',
  group_size: 64,
  num_experts: 8,
  top_k: 2,
  allow_lossy: false,
  base_model_path: '',
  output_path: '',
  recipe_id: '',
};

export const FALLBACK_CONVERSION_PRESETS: readonly ConversionPreset[] = [
  {
    id: 'gguf_q4_k_m',
    label: 'GGUF Q4_K_M',
    target_format: 'gguf',
    quantization: 'Q4_K_M',
    advanced_only: false,
    supports_imatrix: true,
    default_lossy: true,
  },
  {
    id: 'gguf_q8_0',
    label: 'GGUF Q8_0',
    target_format: 'gguf',
    quantization: 'Q8_0',
    advanced_only: false,
    supports_imatrix: true,
    default_lossy: false,
  },
  {
    id: 'mlx_4bit',
    label: 'MLX 4-bit',
    target_format: 'mlx',
    quantization: '4bit',
    advanced_only: false,
    supports_group_size: true,
    default_lossy: true,
  },
  {
    id: 'int8',
    label: 'INT8',
    target_format: 'bitsandbytes',
    quantization: 'int8',
    advanced_only: false,
    default_lossy: true,
  },
  {
    id: 'nf4_4bit',
    label: 'NF4 4-bit',
    target_format: 'bitsandbytes',
    quantization: 'nf4',
    advanced_only: false,
    default_lossy: true,
  },
  {
    id: 'merge_lora',
    label: 'Merge LoRA',
    target_format: 'merged_safetensors',
    advanced_only: false,
    requires_lora: true,
    default_lossy: false,
  },
  {
    id: 'fp8',
    label: 'FP8',
    target_format: 'fp8',
    quantization: 'e4m3fn',
    advanced_only: true,
    default_lossy: true,
  },
  {
    id: 'dense_to_moe',
    label: 'Dense → MoE',
    target_format: 'moe_safetensors',
    advanced_only: true,
    supports_moe: true,
    default_lossy: true,
  },
] as const;

export interface DesktopConverterIpc {
  inspectModel: (sourcePath: string) => Promise<ModelInspection>;
  preflightConversion: (request: ConversionRequest) => Promise<PreflightReport>;
  runConversion: (request: ConversionRequest) => Promise<ConversionJob>;
  verifyConversion: (outputPath: string, jobId?: string) => Promise<VerificationSummary>;
  listRecipes?: () => Promise<CompressionRecipe[]>;
  learnRecipe?: (
    sourcePath: string,
    recipeId?: string,
    name?: string
  ) => Promise<LearnRecipeResponse>;
}

declare global {
  interface Window {
    desktopIpc?: {
      converter?: DesktopConverterIpc;
      invoke?: <TResult = unknown>(channel: string, payload?: unknown) => Promise<TResult>;
    };
  }
}