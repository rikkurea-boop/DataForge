import type { TrainingTargetFamily } from "../desktopIpc";

export type HfTaskGroupId =
  | "nlp"
  | "multimodal"
  | "audio"
  | "vision"
  | "tabular"
  | "rl";

export interface HfTaskEntry {
  id: string;
  labelEn: string;
  labelVi: string;
  group: HfTaskGroupId;
  ready: boolean;
  targetFamily?: TrainingTargetFamily;
  sftOnly?: boolean;
}

export interface HfTaskGroup {
  id: HfTaskGroupId;
  labelEn: string;
  labelVi: string;
}

export const HF_TASK_GROUPS: readonly HfTaskGroup[] = [
  { id: "nlp", labelEn: "Natural Language Processing", labelVi: "Xử lý ngôn ngữ tự nhiên (NLP)" },
  { id: "multimodal", labelEn: "Multimodal", labelVi: "Đa phương thức (Multimodal)" },
  { id: "audio", labelEn: "Audio", labelVi: "Âm thanh (Audio)" },
  { id: "vision", labelEn: "Computer Vision", labelVi: "Thị giác máy tính (Vision)" },
  { id: "tabular", labelEn: "Tabular", labelVi: "Dữ liệu bảng (Tabular)" },
  { id: "rl", labelEn: "Reinforcement Learning", labelVi: "Học tăng cường (RL)" },
] as const;

/**
 * Official Hugging Face Tasks taxonomy (6 groups · 47 tasks) aligned with
 * `02_DataForge_Backend_Integration_Guide.md` §4.
 * Only the 5 backend-supported tasks are marked `ready: true`.
 */
export const HF_TASKS: readonly HfTaskEntry[] = [
  // NLP (12)
  { id: "text-generation", labelEn: "Text Generation", labelVi: "Sinh văn bản / Chat / Code", group: "nlp", ready: true, targetFamily: "text_causal" },
  { id: "translation", labelEn: "Translation", labelVi: "Dịch thuật (Seq2Seq)", group: "nlp", ready: true, targetFamily: "text_seq2seq" },
  { id: "summarization", labelEn: "Summarization", labelVi: "Tóm tắt văn bản (Seq2Seq)", group: "nlp", ready: true, targetFamily: "text_seq2seq" },
  { id: "text-classification", labelEn: "Text Classification", labelVi: "Phân loại văn bản", group: "nlp", ready: false },
  { id: "token-classification", labelEn: "Token Classification", labelVi: "Gán nhãn token / NER", group: "nlp", ready: false },
  { id: "feature-extraction", labelEn: "Feature Extraction (Embedding)", labelVi: "Trích xuất đặc trưng (Embedding)", group: "nlp", ready: false },
  { id: "sentence-similarity", labelEn: "Sentence Similarity", labelVi: "Độ tương đồng câu", group: "nlp", ready: false },
  { id: "fill-mask", labelEn: "Fill-Mask", labelVi: "Điền từ khuyết", group: "nlp", ready: false },
  { id: "question-answering", labelEn: "Question Answering", labelVi: "Hỏi đáp trích xuất", group: "nlp", ready: false },
  { id: "text-ranking", labelEn: "Text Ranking (Reranker)", labelVi: "Xếp hạng văn bản (Reranker)", group: "nlp", ready: false },
  { id: "zero-shot-classification", labelEn: "Zero-Shot Classification", labelVi: "Phân loại Zero-Shot", group: "nlp", ready: false },
  { id: "table-question-answering", labelEn: "Table Question Answering", labelVi: "Hỏi đáp trên bảng", group: "nlp", ready: false },

  // Multimodal (9)
  { id: "image-text-to-text", labelEn: "Image-Text-to-Text (VLM)", labelVi: "Ảnh + Chữ → Chữ (VLM)", group: "multimodal", ready: true, targetFamily: "vlm", sftOnly: true },
  { id: "any-to-any", labelEn: "Any-to-Any", labelVi: "Đa phương thức Any-to-Any", group: "multimodal", ready: false },
  { id: "audio-text-to-text", labelEn: "Audio-Text-to-Text", labelVi: "Âm thanh + Chữ → Chữ", group: "multimodal", ready: false },
  { id: "document-question-answering", labelEn: "Document Question Answering", labelVi: "Hỏi đáp tài liệu (DocVQA)", group: "multimodal", ready: false },
  { id: "visual-document-retrieval", labelEn: "Visual Document Retrieval", labelVi: "Truy xuất tài liệu trực quan", group: "multimodal", ready: false },
  { id: "image-text-to-image", labelEn: "Image-Text-to-Image", labelVi: "Ảnh + Chữ → Ảnh", group: "multimodal", ready: false },
  { id: "image-text-to-video", labelEn: "Image-Text-to-Video", labelVi: "Ảnh + Chữ → Video", group: "multimodal", ready: false },
  { id: "video-text-to-text", labelEn: "Video-Text-to-Text", labelVi: "Video + Chữ → Chữ", group: "multimodal", ready: false },
  { id: "visual-question-answering", labelEn: "Visual Question Answering", labelVi: "Hỏi đáp thị giác (VQA)", group: "multimodal", ready: false },

  // Audio (4)
  { id: "automatic-speech-recognition", labelEn: "Automatic Speech Recognition (Whisper)", labelVi: "Nhận dạng giọng nói (Whisper)", group: "audio", ready: true, targetFamily: "whisper" },
  { id: "text-to-speech", labelEn: "Text-to-Speech (TTS)", labelVi: "Tổng hợp giọng nói (TTS)", group: "audio", ready: false },
  { id: "audio-classification", labelEn: "Audio Classification", labelVi: "Phân loại âm thanh", group: "audio", ready: false },
  { id: "audio-to-audio", labelEn: "Audio-to-Audio", labelVi: "Âm thanh → Âm thanh", group: "audio", ready: false },

  // Computer Vision (19)
  { id: "text-to-image", labelEn: "Text-to-Image (Diffusion LoRA)", labelVi: "Tạo ảnh từ văn bản (Diffusion)", group: "vision", ready: false },
  { id: "image-classification", labelEn: "Image Classification", labelVi: "Phân loại ảnh", group: "vision", ready: false },
  { id: "object-detection", labelEn: "Object Detection", labelVi: "Phát hiện đối tượng", group: "vision", ready: false },
  { id: "image-segmentation", labelEn: "Image Segmentation", labelVi: "Phân đoạn ảnh", group: "vision", ready: false },
  { id: "image-to-image", labelEn: "Image-to-Image", labelVi: "Ảnh → Ảnh", group: "vision", ready: false },
  { id: "image-to-text", labelEn: "Image-to-Text", labelVi: "Mô tả ảnh", group: "vision", ready: false },
  { id: "text-to-video", labelEn: "Text-to-Video", labelVi: "Tạo video từ văn bản", group: "vision", ready: false },
  { id: "image-to-video", labelEn: "Image-to-Video", labelVi: "Ảnh → Video", group: "vision", ready: false },
  { id: "video-to-video", labelEn: "Video-to-Video", labelVi: "Video → Video", group: "vision", ready: false },
  { id: "video-classification", labelEn: "Video Classification", labelVi: "Phân loại video", group: "vision", ready: false },
  { id: "depth-estimation", labelEn: "Depth Estimation", labelVi: "Ước lượng độ sâu", group: "vision", ready: false },
  { id: "keypoint-detection", labelEn: "Keypoint Detection", labelVi: "Phát hiện điểm mốc", group: "vision", ready: false },
  { id: "mask-generation", labelEn: "Mask Generation", labelVi: "Tạo mặt nạ (Mask)", group: "vision", ready: false },
  { id: "image-feature-extraction", labelEn: "Image Feature Extraction", labelVi: "Trích xuất đặc trưng ảnh", group: "vision", ready: false },
  { id: "unconditional-image-generation", labelEn: "Unconditional Image Generation", labelVi: "Sinh ảnh không điều kiện", group: "vision", ready: false },
  { id: "zero-shot-image-classification", labelEn: "Zero-Shot Image Classification", labelVi: "Phân loại ảnh Zero-Shot", group: "vision", ready: false },
  { id: "zero-shot-object-detection", labelEn: "Zero-Shot Object Detection", labelVi: "Phát hiện vật thể Zero-Shot", group: "vision", ready: false },
  { id: "text-to-3d", labelEn: "Text-to-3D", labelVi: "Tạo 3D từ văn bản", group: "vision", ready: false },
  { id: "image-to-3d", labelEn: "Image-to-3D", labelVi: "Ảnh → 3D", group: "vision", ready: false },

  // Tabular (2)
  { id: "tabular-classification", labelEn: "Tabular Classification", labelVi: "Phân loại dữ liệu bảng", group: "tabular", ready: false },
  { id: "tabular-regression", labelEn: "Tabular Regression", labelVi: "Hồi quy dữ liệu bảng", group: "tabular", ready: false },

  // RL (1)
  { id: "reinforcement-learning", labelEn: "Reinforcement Learning (GRPO/PPO)", labelVi: "Học tăng cường (GRPO/PPO)", group: "rl", ready: false },
] as const;

export type AutoForgeExportFormatId =
  | "gguf_q4_k_m"
  | "gguf_q8_0"
  | "mlx_4bit"
  | "merge_lora"
  | "lora_adapter"
  | "nf4_4bit"
  | "int8"
  | "fp8"
  | "dense_to_moe";

export interface AutoForgeExportFormatSpec {
  id: AutoForgeExportFormatId;
  label: string;
  llmOnly: boolean;
}

/** 9 backend export presets aligned with `modelConverterTypes.ts` and `02_DataForge_Backend_Integration_Guide.md`. */
export const AUTOFORGE_EXPORT_FORMATS: readonly AutoForgeExportFormatSpec[] = [
  { id: "gguf_q4_k_m", label: "GGUF Q4_K_M", llmOnly: true },
  { id: "gguf_q8_0", label: "GGUF Q8_0", llmOnly: true },
  { id: "mlx_4bit", label: "MLX 4-bit", llmOnly: true },
  { id: "merge_lora", label: "SafeTensors Merged BF16", llmOnly: false },
  { id: "lora_adapter", label: "PEFT LoRA Adapter", llmOnly: false },
  { id: "nf4_4bit", label: "BitsAndBytes NF4 4-bit", llmOnly: false },
  { id: "int8", label: "BitsAndBytes INT8", llmOnly: false },
  { id: "fp8", label: "FP8 e4m3fn", llmOnly: false },
  { id: "dense_to_moe", label: "Dense → MoE", llmOnly: true },
] as const;

export function isExportFormatAllowed(
  formatId: AutoForgeExportFormatId,
  targetFamily: TrainingTargetFamily | undefined,
): boolean {
  const spec = AUTOFORGE_EXPORT_FORMATS.find((f) => f.id === formatId);
  if (!spec) return false;
  if (spec.llmOnly && (targetFamily === "text_seq2seq" || targetFamily === "whisper")) {
    return false;
  }
  return true;
}

export function getHfTaskById(id: string): HfTaskEntry | undefined {
  return HF_TASKS.find((task) => task.id === id);
}
