import type { ProTrainingConfig } from "../desktopIpc";

export type AutoForgeLanguage = "en" | "vi";

export type AutoForgeStageId =
  | "dataset_audit"
  | "hardware_preflight"
  | "train"
  | "export_gguf"
  | "forge_impact_eval";

export type AutoForgeStageStatus =
  | "pending"
  | "planned"
  | "running"
  | "passed"
  | "blocked"
  | "failed"
  | "skipped"
  | "not_executed"
  | "stopped"
  | "unverified";

export type AutoForgeStopReasonId =
  | "missing_project_selection"
  | "missing_dataset"
  | "missing_base_model"
  | "gpu_power_off"
  | "invalid_training_inputs"
  | "mlx_unsupported_options"
  | "split_leakage_detected"
  | "invalid_split"
  | "vram_exceeds_budget"
  | "hardware_insufficient"
  | "hardware_gate_error"
  | "gpu_release_hook_missing"
  | "gpu_release_failed"
  | "gpu_release_unconfirmed"
  | "missing_checkpoint"
  | "checkpoint_invalid"
  | "budget_max_runs_exceeded"
  | "budget_wall_time_exceeded"
  | "budget_cost_exceeded"
  | "no_train_executor"
  | "train_executor_error"
  | "invalid_train_result"
  | "no_export_executor"
  | "export_executor_error"
  | "export_sha_verification_failed"
  | "missing_impact_evidence"
  | "impact_policy_mismatch"
  | "impact_sha_mismatch"
  | "impact_gate_fail"
  | "impact_gate_inconclusive"
  | "impact_gate_stale"
  | "forge_impact_failed"
  | "swap_confirmation_required"
  | "swap_rejected"
  | "user_cancelled"
  | "unverified_evidence";

export interface AutoForgeStageCopy {
  label: string;
  description: string;
  module: string;
}

export interface AutoForgeCopy {
  title: string;
  subtitle: string;
  simpleBadge: string;
  dryRunBadge: string;
  honestyNote: string;
  wizardRegionLabel: string;
  planSectionTitle: string;
  goalLabel: string;
  datasetLabel: string;
  baseModelLabel: string;
  runtimeLabel: string;
  budgetLabel: string;
  budgetValue: string;
  projectLabel: string;
  projectMissing: string;
  datasetMissing: string;
  datasetReadyLabel: string;
  baseModelMissing: string;
  vramLabel: string;
  vramUnknown: string;
  vramStatusLabel: Record<"fits" | "tight" | "exceeds" | "unknown", string>;
  dryRunBtn: string;
  runBtn: string;
  cancelBtn: string;
  runningLabel: string;
  advancedToggleLabel: string;
  advancedRegionLabel: string;
  advancedHint: string;
  runtimeDefaultOption: string;
  enabledOption: string;
  disabledOption: string;
  resetOverridesBtn: string;
  targetModulesHint: string;
  customOverridesCount: string;
  stagesHeading: string;
  stagesNote: string;
  clickToConfigure: string;
  activeStageBadge: string;
  statusLabel: Record<AutoForgeStageStatus, string>;
  stages: Record<AutoForgeStageId, AutoForgeStageCopy>;
  stopBannerTitle: string;
  stopReasons: Record<AutoForgeStopReasonId, string>;
  unknownStopReason: string;
  impactHeading: string;
  impactStatusLabel: string;
  impactVerdict: {
    PASS: string;
    FAIL: string;
    INCONCLUSIVE: string;
    UNVERIFIED: string;
  };
  evidenceVerifiedLabel: string;
  evidenceUnverifiedLabel: string;
  candidateShaLabel: string;
  activeShaLabel: string;
  previousShaLabel: string;
  openImpactBtn: string;
  dryRunReadyMsg: string;
  dryRunBlockedMsg: string;
  launchSubmittedMsg: string;
  launchErrorMsg: string;
  proParams: Record<keyof ProTrainingConfig, string>;
  goalOptions: {
    sft: string;
    dpo: string;
    orpo: string;
  };
  runtimeLabels: Record<string, string>;
  noneOption: string;
}

const en: AutoForgeCopy = {
  title: "AutoForge",
  subtitle: "One plan, one run button, fail-closed checks before promoting any model.",
  simpleBadge: "Simple Mode",
  dryRunBadge: "Preview Only · No Auto-Swap",
  honestyNote: "AutoForge stops at verified export and Forge Impact evaluation. Swap the active model manually outside this pipeline if needed.",
  wizardRegionLabel: "AutoForge one-click fine-tune wizard",
  planSectionTitle: "Dry-Run Plan Summary",
  goalLabel: "Goal / Objective",
  datasetLabel: "Dataset",
  baseModelLabel: "Base Model",
  runtimeLabel: "Runtime Target",
  budgetLabel: "Budget Guard",
  budgetValue: "Max {runs} runs · {minutes} min wall time",
  projectLabel: "Project",
  projectMissing: "No project selected",
  datasetMissing: "No dataset selected",
  datasetReadyLabel: "Ready",
  baseModelMissing: "No base model selected",
  vramLabel: "VRAM Estimate",
  vramUnknown: "Not estimated yet",
  vramStatusLabel: {
    fits: "Fits",
    tight: "Tight",
    exceeds: "Exceeds",
    unknown: "Unknown",
  },
  dryRunBtn: "Preview Dry-Run Plan",
  runBtn: "Run Auto Fine-Tune",
  cancelBtn: "Cancel Run",
  runningLabel: "Running…",
  advancedToggleLabel: "Advanced Settings ({count})",
  advancedRegionLabel: "AutoForge advanced Pro hyperparameters",
  advancedHint: "All {count} Pro training overrides map directly to ProTrainingConfig. Leave blank to keep runtime defaults.",
  runtimeDefaultOption: "Runtime default",
  enabledOption: "Enabled",
  disabledOption: "Disabled",
  resetOverridesBtn: "Reset Pro overrides",
  targetModulesHint: "Presets: auto, all_linear, attention_only, attention_mlp, or comma-separated layers.",
  customOverridesCount: "{count} override(s) active",
  stagesHeading: "Pipeline Stages (AutoForge)",
  stagesNote: "Click any stage card to configure it inline. Stages stay pending or unverified until real executor output and SHA-256 evidence are returned.",
  clickToConfigure: "Click to configure",
  activeStageBadge: "Open",
  statusLabel: {
    pending: "Pending",
    planned: "Planned",
    running: "Running",
    passed: "Passed",
    blocked: "Blocked",
    failed: "Failed",
    skipped: "Skipped",
    not_executed: "Not executed",
    stopped: "Stopped",
    unverified: "Unverified",
  },
  stages: {
    dataset_audit: {
      label: "1. Dataset & Base Model",
      description: "Import or pick a dataset, check splits, and choose the base model & objective.",
      module: "bundle_dedup + split_guard",
    },
    hardware_preflight: {
      label: "2. Hardware & GPU Release",
      description: "Probe hardware, release Local AI GPU memory, and pick Local, SSH GPU, or GPU Cloud (Colab / Kaggle).",
      module: "preflight + training_handoff",
    },
    train: {
      label: "3. Fine-Tune",
      description: "Set core parameters (or Pro overrides), launch training, and monitor live progress.",
      module: "resume_contract + service_training",
    },
    export_gguf: {
      label: "4. Export & SHA-256",
      description: "Export candidate artifact (GGUF / notebook) and verify SHA-256 digest.",
      module: "finetune_export + training_handoff",
    },
    forge_impact_eval: {
      label: "5. Forge Impact Gate",
      description: "Compare candidate against baseline using Forge Impact policy and exact SHA binding.",
      module: "impact.gate",
    },
  },
  stopBannerTitle: "Run paused / blocked (fail-closed)",
  stopReasons: {
    missing_project_selection: "No active project is selected. Select or initialize a project before running AutoForge.",
    missing_dataset: "No training dataset or preference pair source is ready. Select a dataset before launching.",
    missing_base_model: "No base model is selected. Pick a library model or enter a Hugging Face repo ID.",
    gpu_power_off: "GPU power toggle is OFF. Enable GPU power before launching training.",
    invalid_training_inputs: "One or more training inputs (epochs, LoRA rank, or preference beta) are invalid.",
    mlx_unsupported_options: "Apple MLX mode does not support DPO/ORPO objectives or checkpoint resume in this flow.",
    split_leakage_detected: "Train/validation split leakage detected. Fix overlapping rows before training.",
    invalid_split: "Train/validation split is invalid or incomplete.",
    vram_exceeds_budget: "Estimated VRAM exceeds the available GPU budget. Lower rank, context, or batch size.",
    hardware_insufficient: "Available hardware does not meet minimum memory or runtime requirements.",
    hardware_gate_error: "Hardware preflight probe failed. Verify serving endpoint and device access.",
    gpu_release_hook_missing: "Same-GPU serving runtime is active, but no GPU release hook is configured.",
    gpu_release_failed: "Failed to release serving runtime VRAM before training.",
    gpu_release_unconfirmed: "GPU memory release could not be confirmed. Refusing to start training.",
    missing_checkpoint: "Requested resume checkpoint does not exist.",
    checkpoint_invalid: "Checkpoint manifest or integrity check failed.",
    budget_max_runs_exceeded: "Budget limit reached: maximum number of runs exceeded.",
    budget_wall_time_exceeded: "Budget limit reached: maximum wall time exceeded.",
    budget_cost_exceeded: "Budget limit reached: maximum cost exceeded.",
    no_train_executor: "No live training executor is attached to this AutoForge run.",
    train_executor_error: "Training executor reported an error.",
    invalid_train_result: "Training executor returned an invalid result payload.",
    no_export_executor: "No export executor is attached to produce a verified candidate artifact.",
    export_executor_error: "Candidate export failed.",
    export_sha_verification_failed: "Exported candidate SHA-256 verification failed.",
    missing_impact_evidence: "Forge Impact evaluation evidence is missing. Candidate cannot be promoted.",
    impact_policy_mismatch: "Forge Impact policy digest does not match this pipeline run.",
    impact_sha_mismatch: "Forge Impact evidence SHA-256 does not match the candidate or baseline artifact.",
    impact_gate_fail: "Forge Impact gate returned FAIL. Keep the current serving alias.",
    impact_gate_inconclusive: "Forge Impact gate returned INCONCLUSIVE. Gather more verified evidence before swapping.",
    impact_gate_stale: "Forge Impact evidence is stale relative to the current policy or model digest.",
    forge_impact_failed: "Forge Impact gate failed. Promotion is blocked.",
    swap_confirmation_required: "Explicit operator confirmation is required before switching the serving alias.",
    swap_rejected: "ModelSwapController rejected the alias transition.",
    user_cancelled: "Run cancelled by user.",
    unverified_evidence: "Evidence is unverified or incomplete. Refusing to mark passed or promote.",
  },
  unknownStopReason: "Stopped due to an unrecognized guard condition: {reason}",
  impactHeading: "Forge Impact Evaluation",
  impactStatusLabel: "Gate Verdict",
  impactVerdict: {
    PASS: "PASS",
    FAIL: "FAIL",
    INCONCLUSIVE: "INCONCLUSIVE",
    UNVERIFIED: "UNVERIFIED",
  },
  evidenceVerifiedLabel: "Evidence verified",
  evidenceUnverifiedLabel: "Evidence not verified",
  candidateShaLabel: "Candidate SHA-256",
  activeShaLabel: "Active SHA-256",
  previousShaLabel: "Rollback target SHA-256",
  openImpactBtn: "Open Forge Impact",
  dryRunReadyMsg: "Local preflight checks look ready. Export and Forge Impact remain unverified until executed.",
  dryRunBlockedMsg: "Dry-run blocked before training. Review the stop reason above.",
  launchSubmittedMsg: "Fine-tune launch dispatched. Downstream export and Forge Impact stages remain unverified.",
  launchErrorMsg: "Could not launch Auto Fine-Tune: {error}",
  proParams: {
    lora_alpha: "LoRA alpha",
    lora_dropout: "LoRA dropout",
    target_modules: "Target modules",
    gradient_accumulation_steps: "Gradient accumulation steps",
    lr_scheduler_type: "LR scheduler",
    warmup_ratio: "Warmup ratio",
    weight_decay: "Weight decay",
    max_grad_norm: "Max grad norm",
    seed: "Random seed",
    optim: "Optimizer",
    quantization_mode: "Quantization mode",
    gradient_checkpointing: "Gradient checkpointing",
    neftune_noise_alpha: "NEFTune noise alpha",
    packing: "Sequence packing",
    eval_split_ratio: "Eval split ratio",
    eval_steps: "Eval steps",
    early_stopping_patience: "Early stopping patience",
    load_best_model_at_end: "Load best model at end",
  },
  goalOptions: {
    sft: "SFT (Supervised Fine-Tuning)",
    dpo: "DPO (Direct Preference Optimization)",
    orpo: "ORPO (Odds Ratio Preference Optimization)",
  },
  runtimeLabels: {
    notebook_fallback: "Colab Notebook",
    colab_api: "Colab API",
    kaggle_api: "Kaggle GPU",
    local: "Local GPU",
    local_mlx: "Apple MLX",
    ssh_remote: "SSH Remote GPU",
  },
  noneOption: "None",
};

const vi: AutoForgeCopy = {
  title: "AutoForge",
  subtitle: "Một kế hoạch, một nút chạy, kiểm tra fail-closed trước khi nâng cấp mô hình.",
  simpleBadge: "Chế độ đơn giản",
  dryRunBadge: "Xem trước · Không tự đổi mô hình",
  honestyNote: "AutoForge dừng ở bước xuất mô hình và kiểm định Forge Impact. Nếu cần đổi mô hình đang dùng, bạn có thể tự thực hiện bên ngoài pipeline này.",
  wizardRegionLabel: "Trình hướng dẫn tinh chỉnh một chạm AutoForge",
  planSectionTitle: "Tóm tắt kế hoạch chạy thử (Dry-Run)",
  goalLabel: "Mục tiêu huấn luyện",
  datasetLabel: "Bộ dữ liệu",
  baseModelLabel: "Mô hình nền",
  runtimeLabel: "Hạ tầng chạy",
  budgetLabel: "Giới hạn ngân sách",
  budgetValue: "Tối đa {runs} lượt · {minutes} phút",
  projectLabel: "Dự án",
  projectMissing: "Chưa chọn dự án",
  datasetMissing: "Chưa chọn bộ dữ liệu",
  datasetReadyLabel: "Sẵn sàng",
  baseModelMissing: "Chưa chọn mô hình nền",
  vramLabel: "Ước lượng VRAM",
  vramUnknown: "Chưa ước lượng",
  vramStatusLabel: {
    fits: "Đủ bộ nhớ",
    tight: "Sát ngưỡng",
    exceeds: "Vượt ngưỡng",
    unknown: "Chưa rõ",
  },
  dryRunBtn: "Xem trước kế hoạch",
  runBtn: "Chạy tự động tinh chỉnh",
  cancelBtn: "Hủy lượt chạy",
  runningLabel: "Đang chạy…",
  advancedToggleLabel: "Cấu hình nâng cao ({count})",
  advancedRegionLabel: "Siêu tham số Pro nâng cao của AutoForge",
  advancedHint: "Toàn bộ {count} tham số Pro ánh xạ trực tiếp tới ProTrainingConfig. Để trống để dùng mặc định.",
  runtimeDefaultOption: "Mặc định runtime",
  enabledOption: "Bật",
  disabledOption: "Tắt",
  resetOverridesBtn: "Đặt lại cấu hình Pro",
  targetModulesHint: "Mẫu nhanh: auto, all_linear, attention_only, attention_mlp hoặc danh sách phân tách bằng dấu phẩy.",
  customOverridesCount: "Đang ghi đè {count} tham số",
  stagesHeading: "Các bước pipeline (AutoForge)",
  stagesNote: "Bấm vào từng thẻ bước để mở cài đặt ngay bên dưới. Trạng thái giữ chờ hoặc chưa xác minh tới khi có kết quả và SHA-256 thật.",
  clickToConfigure: "Bấm để thiết lập",
  activeStageBadge: "Đang mở",
  statusLabel: {
    pending: "Chờ",
    planned: "Đã lập kế hoạch",
    running: "Đang chạy",
    passed: "Đạt",
    blocked: "Bị chặn",
    failed: "Thất bại",
    skipped: "Bỏ qua",
    not_executed: "Chưa thực thi",
    stopped: "Đã dừng",
    unverified: "Chưa xác minh",
  },
  stages: {
    dataset_audit: {
      label: "1. Dữ liệu & Mô hình nền",
      description: "Nhập hoặc chọn bộ dữ liệu, kiểm tra tách tập và chọn mô hình nền & mục tiêu.",
      module: "bundle_dedup + split_guard",
    },
    hardware_preflight: {
      label: "2. Phần cứng & Giải phóng GPU",
      description: "Kiểm tra phần cứng, giải phóng GPU Local AI và chọn Local, SSH GPU hoặc GPU Cloud (Colab / Kaggle).",
      module: "preflight + training_handoff",
    },
    train: {
      label: "3. Huấn luyện",
      description: "Chỉnh thông số cơ bản (hoặc Pro), chạy tinh chỉnh và theo dõi tiến độ trực tiếp.",
      module: "resume_contract + service_training",
    },
    export_gguf: {
      label: "4. Xuất & SHA-256",
      description: "Xuất mô hình ứng viên (GGUF / notebook) và xác minh mã băm SHA-256.",
      module: "finetune_export + training_handoff",
    },
    forge_impact_eval: {
      label: "5. Kiểm định Forge Impact",
      description: "So sánh ứng viên với mô hình gốc theo chính sách Forge Impact và SHA-256.",
      module: "impact.gate",
    },
  },
  stopBannerTitle: "Lượt chạy tạm dừng / bị chặn (fail-closed)",
  stopReasons: {
    missing_project_selection: "Chưa chọn dự án hoạt động. Hãy chọn hoặc khởi tạo dự án trước khi chạy AutoForge.",
    missing_dataset: "Chưa có bộ dữ liệu hoặc cặp ưu tiên sẵn sàng. Hãy chọn bộ dữ liệu trước khi chạy.",
    missing_base_model: "Chưa chọn mô hình nền. Hãy chọn từ thư viện hoặc nhập repo Hugging Face.",
    gpu_power_off: "Công tắc GPU đang TẮT. Hãy bật nguồn GPU trước khi chạy huấn luyện.",
    invalid_training_inputs: "Một số thông số huấn luyện (epochs, LoRA rank hoặc beta) không hợp lệ.",
    mlx_unsupported_options: "Chế độ Apple MLX chưa hỗ trợ DPO/ORPO hoặc tiếp tục từ checkpoint trong luồng này.",
    split_leakage_detected: "Phát hiện rò rỉ dữ liệu giữa train và validation. Hãy xử lý dòng trùng trước khi chạy.",
    invalid_split: "Cách chia tập train/validation không hợp lệ hoặc chưa đầy đủ.",
    vram_exceeds_budget: "VRAM ước lượng vượt quá ngân sách GPU. Hãy giảm rank, context hoặc batch size.",
    hardware_insufficient: "Phần cứng hiện tại không đáp ứng yêu cầu bộ nhớ hoặc runtime tối thiểu.",
    hardware_gate_error: "Kiểm tra phần cứng thất bại. Hãy kiểm tra endpoint phục vụ và quyền truy cập thiết bị.",
    gpu_release_hook_missing: "Máy chủ đang chiếm cùng GPU nhưng chưa có hook giải phóng VRAM.",
    gpu_release_failed: "Không thể giải phóng VRAM của runtime đang phục vụ trước khi huấn luyện.",
    gpu_release_unconfirmed: "Không xác nhận được việc giải phóng bộ nhớ GPU. Từ chối bắt đầu huấn luyện.",
    missing_checkpoint: "Không tìm thấy checkpoint được yêu cầu để tiếp tục.",
    checkpoint_invalid: "Manifest checkpoint hoặc kiểm tra toàn vẹn thất bại.",
    budget_max_runs_exceeded: "Đã chạm giới hạn ngân sách: vượt quá số lượt chạy tối đa.",
    budget_wall_time_exceeded: "Đã chạm giới hạn ngân sách: vượt quá thời gian tối đa.",
    budget_cost_exceeded: "Đã chạm giới hạn ngân sách: vượt quá chi phí tối đa.",
    no_train_executor: "Chưa có bộ thực thi huấn luyện trực tiếp gắn vào lượt chạy AutoForge này.",
    train_executor_error: "Bộ thực thi huấn luyện báo lỗi.",
    invalid_train_result: "Bộ thực thi huấn luyện trả về kết quả không hợp lệ.",
    no_export_executor: "Chưa có bộ thực thi xuất mô hình để tạo tệp ứng viên đã xác minh.",
    export_executor_error: "Xuất mô hình ứng viên thất bại.",
    export_sha_verification_failed: "Xác minh SHA-256 của mô hình ứng viên thất bại.",
    missing_impact_evidence: "Thiếu bằng chứng đánh giá Forge Impact. Không thể nâng cấp mô hình.",
    impact_policy_mismatch: "Digest chính sách Forge Impact không khớp với lượt chạy này.",
    impact_sha_mismatch: "SHA-256 bằng chứng Forge Impact không khớp với mô hình ứng viên hoặc mô hình gốc.",
    impact_gate_fail: "Cổng Forge Impact trả về FAIL. Giữ nguyên mô hình đang phục vụ.",
    impact_gate_inconclusive: "Cổng Forge Impact trả về INCONCLUSIVE. Cần thêm bằng chứng trước khi chuyển.",
    impact_gate_stale: "Bằng chứng Forge Impact đã cũ so với chính sách hoặc SHA mô hình hiện tại.",
    forge_impact_failed: "Cổng Forge Impact thất bại. Đã chặn nâng cấp mô hình.",
    swap_confirmation_required: "Cần xác nhận thủ công trước khi thay mô hình đang dùng.",
    swap_rejected: "ModelSwapController đã từ chối thay mô hình đang dùng.",
    user_cancelled: "Người dùng đã hủy lượt chạy.",
    unverified_evidence: "Bằng chứng chưa được xác minh hoặc chưa đầy đủ. Không đánh dấu đạt hay nâng cấp.",
  },
  unknownStopReason: "Đã dừng do điều kiện bảo vệ chưa nhận diện: {reason}",
  impactHeading: "Kiểm định Forge Impact",
  impactStatusLabel: "Kết luận cổng",
  impactVerdict: {
    PASS: "PASS (Đạt)",
    FAIL: "FAIL (Không đạt)",
    INCONCLUSIVE: "INCONCLUSIVE (Chưa đủ kết luận)",
    UNVERIFIED: "UNVERIFIED (Chưa xác minh)",
  },
  evidenceVerifiedLabel: "Đã xác minh bằng chứng",
  evidenceUnverifiedLabel: "Chưa xác minh bằng chứng",
  candidateShaLabel: "SHA-256 ứng viên",
  activeShaLabel: "SHA-256 đang chạy",
  previousShaLabel: "SHA-256 khôi phục",
  openImpactBtn: "Mở Forge Impact",
  dryRunReadyMsg: "Kiểm tra cục bộ sẵn sàng. Bước xuất và Forge Impact vẫn chưa xác minh cho tới khi chạy thật.",
  dryRunBlockedMsg: "Kế hoạch bị chặn trước khi huấn luyện. Xem lý do dừng ở trên.",
  launchSubmittedMsg: "Đã gửi lệnh chạy tinh chỉnh. Các bước xuất và Forge Impact vẫn chưa xác minh.",
  launchErrorMsg: "Không thể chạy tự động tinh chỉnh: {error}",
  proParams: {
    lora_alpha: "LoRA alpha",
    lora_dropout: "LoRA dropout",
    target_modules: "Các module mục tiêu",
    gradient_accumulation_steps: "Bước tích lũy gradient",
    lr_scheduler_type: "Bộ lập lịch LR",
    warmup_ratio: "Tỷ lệ warmup",
    weight_decay: "Weight decay",
    max_grad_norm: "Chuẩn gradient tối đa",
    seed: "Seed ngẫu nhiên",
    optim: "Bộ tối ưu (Optimizer)",
    quantization_mode: "Chế độ lượng tử hóa",
    gradient_checkpointing: "Gradient checkpointing",
    neftune_noise_alpha: "NEFTune noise alpha",
    packing: "Đóng gói chuỗi (Packing)",
    eval_split_ratio: "Tỷ lệ tách eval",
    eval_steps: "Chu kỳ bước eval",
    early_stopping_patience: "Ngưỡng dừng sớm (Patience)",
    load_best_model_at_end: "Nạp mô hình tốt nhất khi kết thúc",
  },
  goalOptions: {
    sft: "SFT (Tinh chỉnh có giám sát)",
    dpo: "DPO (Tối ưu ưu tiên trực tiếp)",
    orpo: "ORPO (Tối ưu ưu tiên không cần mô hình tham chiếu)",
  },
  runtimeLabels: {
    notebook_fallback: "Colab Notebook",
    colab_api: "Colab API",
    kaggle_api: "Kaggle GPU",
    local: "GPU cục bộ",
    local_mlx: "Apple MLX",
    ssh_remote: "GPU từ xa (SSH)",
  },
  noneOption: "Không có",
};

export function getAutoForgeCopy(language: AutoForgeLanguage): AutoForgeCopy {
  return language === "vi" ? vi : en;
}

export function formatAutoForgeCopy(template: string, vars: Record<string, string | number>): string {
  return template.replace(/\{(\w+)\}/g, (_match, key: string) => String(vars[key] ?? `{${key}}`));
}
