import type { ProTrainingConfig } from "../desktopIpc";

export const MODEL_PRESETS = [
  { id: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit", labelKey: "studio.modelPresetTinyQwen3" },
  { id: "unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit", labelKey: "studio.modelPresetTinyQwen25" },
  { id: "unsloth/Llama-3.2-1B-Instruct-bnb-4bit", labelKey: "studio.modelPresetSmallLlama" },
  { id: "unsloth/Qwen2.5-3B-Instruct-bnb-4bit", labelKey: "studio.modelPresetFast" },
  { id: "unsloth/Llama-3.2-3B-Instruct-bnb-4bit", labelKey: "studio.modelPresetCompact" },
  { id: "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", labelKey: "studio.modelPresetStrong" },
  { id: "unsloth/gemma-2-2b-it-bnb-4bit", labelKey: "studio.modelPresetLight" },
  { id: "facebook/nllb-200-distilled-600M", labelKey: "studio.modelPresetNllb600m" },
  { id: "Qwen/Qwen2.5-0.5B-Instruct", labelKey: "studio.modelPresetLocalQwen25" },
  { id: "Qwen/Qwen3-0.6B", labelKey: "studio.modelPresetLocalQwen3" },
] as const;

const SEQ2SEQ_MODEL_MARKERS = ["nllb", "m2m100", "mbart", "opus-mt", "helsinki-nlp/", "mt5"];
export const DEFAULT_COLAB_GPU_FALLBACK_ORDER = ["A100", "L4", "T4"];
export const COLAB_GPU_FALLBACK_PRESETS = [DEFAULT_COLAB_GPU_FALLBACK_ORDER.join(","), "A100,L4,G4,T4", "L4,T4"];
export const COLAB_FALLBACK_GPUS = ["H100", "A100", "L4", "G4", "T4"];
export const LORA_RANKS = ["4", "8", "16", "32", "64"];

export const PRO_NUMBER_FIELDS = [
  { key: "lora_alpha", min: 1, step: 1 },
  { key: "lora_dropout", min: 0, max: 0.5, step: "any" },
  { key: "gradient_accumulation_steps", min: 1, max: 128, step: 1 },
  { key: "warmup_ratio", min: 0, max: 0.5, step: "any" },
  { key: "weight_decay", min: 0, max: 0.3, step: "any" },
  { key: "max_grad_norm", min: 0, max: 10, step: "any" },
  { key: "eval_split_ratio", min: 0, max: 0.5, step: "any" },
  { key: "seed", min: 0, max: 2147483647, step: 1 },
] as const;

export const PRO_SELECT_FIELDS = {
  quantization_mode: ["none", "4bit", "8bit"],
  lr_scheduler_type: ["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
  gradient_checkpointing: ["off", "standard", "unsloth"],
} as const satisfies { [K in "quantization_mode" | "lr_scheduler_type" | "gradient_checkpointing"]: readonly NonNullable<ProTrainingConfig[K]>[] };

export const TARGET_MODULE_PRESETS = ["auto", "all_linear", "attention_only", "attention_mlp"] as const;

export const MODEL_STUDIO_DEFAULTS = {
  runtimeSpec: "gpu_t4",
  executionMode: "notebook_fallback",
  localDevice: "auto",
  idleTimeoutMinutes: 30,
  baseModel: MODEL_PRESETS[0].id,
  epochs: "1",
  loraRank: "16",
  learningRate: "0.0002",
  preferenceSource: "pairs",
  lisaLayers: "0",
  steeringTrait: "concise_technical",
  layerFraction: "0.6",
} as const;

export function isSeq2SeqModelName(baseModel: string): boolean {
  const lowered = baseModel.toLowerCase();
  return SEQ2SEQ_MODEL_MARKERS.some((marker) => lowered.includes(marker));
}
