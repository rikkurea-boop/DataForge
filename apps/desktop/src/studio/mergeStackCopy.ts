export type MergeStackLocale = "en" | "vi";

export type MergeMethodId = "tsv_m" | "iso_c" | "ties" | "dare" | "laser";

export type ForgeImpactVerdictId = "PASS" | "FAIL" | "STALE" | "INCONCLUSIVE" | "MISSING";

export interface MergeMethodCopy {
  label: string;
  description: string;
}

export interface MergeStackCopy {
  title: string;
  subtitle: string;
  regionLabel: string;
  stackBadge: string;
  familyLabel: string;
  emptySteps: string;
  addStepHeading: string;
  addStepButton: string;
  stepEnabledLabel: string;
  stepDisabledLabel: string;
  moveUpLabel: string;
  moveDownLabel: string;
  removeStepLabel: string;
  targetsLabel: string;
  targetsPlaceholder: string;
  targetsHint: string;
  params: {
    alpha: string;
    scale: string;
    k_per_task: string;
    density: string;
    drop_rate: string;
    seed: string;
    keep_ratio: string;
    target_rank: string;
  };
  methods: Record<MergeMethodId, MergeMethodCopy>;
  previewTitle: string;
  previewSubtitle: string;
  previewButton: string;
  digestLabel: string;
  noPreviewData: string;
  policyAlertTitle: string;
  policyAlertBody: string;
  policyBlockedBadge: string;
  policyAllowedBadge: string;
  diffColumns: {
    tensor: string;
    normBefore: string;
    normAfter: string;
    deltaNorm: string;
    relativeChange: string;
    rankBefore: string;
    rankAfter: string;
    maxAbsDiff: string;
    status: string;
  };
  gateTitle: string;
  gateVerdictLabel: string;
  gateCurrentDigestLabel: string;
  gateEvaluatedDigestLabel: string;
  gateDigestMatch: string;
  gateDigestMismatch: string;
  gateExportButton: string;
  gateReasons: {
    EXPORT_ALLOWED: string;
    IMPACT_FAIL: string;
    IMPACT_STALE: string;
    IMPACT_INCONCLUSIVE: string;
    IMPACT_MISSING: string;
    DIGEST_MISMATCH: string;
    CURRENT_DIGEST_MISSING: string;
    EVALUATED_DIGEST_MISSING: string;
  };
  verdicts: Record<ForgeImpactVerdictId, string>;
  snapshotsTitle: string;
  snapshotsEmpty: string;
  snapshotActorLabel: string;
  snapshotHashLabel: string;
  undoButton: string;
  confirmUndoPrompt: string;
  confirmUndoButton: string;
  cancelButton: string;
}

const EN_COPY: MergeStackCopy = {
  title: "Weight Surgery & Merge Stack",
  subtitle: "Compose ordered LoRA/spectral surgery steps, inspect norm and effective-rank diffs, and gate GGUF export on verified Forge Impact parity.",
  regionLabel: "Weight surgery merge stack panel",
  stackBadge: "Merge Stack",
  familyLabel: "Model family",
  emptySteps: "No surgery steps in the stack yet. Add a step below to begin previewing diffs.",
  addStepHeading: "Add step",
  addStepButton: "Add Step",
  stepEnabledLabel: "Enabled",
  stepDisabledLabel: "Disabled",
  moveUpLabel: "Move step up",
  moveDownLabel: "Move step down",
  removeStepLabel: "Remove step",
  targetsLabel: "Target tensors",
  targetsPlaceholder: "All policy-allowed tensors",
  targetsHint: "Comma-separated tensor names; leave empty for all allowed tensors.",
  params: {
    alpha: "Alpha",
    scale: "Scale",
    k_per_task: "k / task",
    density: "Density",
    drop_rate: "Drop rate",
    seed: "Seed",
    keep_ratio: "Keep ratio",
    target_rank: "Target rank",
  },
  methods: {
    tsv_m: {
      label: "TSV-M",
      description: "Whiten concatenated task singular subspaces while retaining task magnitudes.",
    },
    iso_c: {
      label: "ISO-C",
      description: "Equalize nonzero singular values across merged task directions to their mean.",
    },
    ties: {
      label: "TIES",
      description: "Trim low-magnitude entries, elect consensus sign, and average agreeing deltas.",
    },
    dare: {
      label: "DARE",
      description: "Randomly drop entries with Bernoulli mask and rescale to preserve expectation.",
    },
    laser: {
      label: "LASER",
      description: "Truncate noisy low-energy singular modes to reduce effective matrix rank.",
    },
  },
  previewTitle: "Preview Diff (Norm / Rank)",
  previewSubtitle: "Non-mutating dry-run comparing Frobenius norm and entropy effective rank.",
  previewButton: "Refresh Preview",
  digestLabel: "Stack digest",
  noPreviewData: "Run a preview to inspect per-tensor norm and effective-rank changes.",
  policyAlertTitle: "Fail-Closed Policy Blocks",
  policyAlertBody: "Protected tensors are never silently dropped. They remain unmodified until removed from targets.",
  policyBlockedBadge: "Blocked",
  policyAllowedBadge: "Allowed",
  diffColumns: {
    tensor: "Tensor",
    normBefore: "Norm before",
    normAfter: "Norm after",
    deltaNorm: "Delta norm",
    relativeChange: "Rel. change",
    rankBefore: "Rank before",
    rankAfter: "Rank after",
    maxAbsDiff: "Max |delta|",
    status: "Policy",
  },
  gateTitle: "Forge Impact Export Gate",
  gateVerdictLabel: "Verdict",
  gateCurrentDigestLabel: "Current SHA-256",
  gateEvaluatedDigestLabel: "Evaluated SHA-256",
  gateDigestMatch: "Digest match",
  gateDigestMismatch: "Digest mismatch",
  gateExportButton: "Export GGUF",
  gateReasons: {
    EXPORT_ALLOWED: "Forge Impact PASS verified against the current stack digest.",
    IMPACT_FAIL: "Export blocked: Forge Impact verdict is FAIL.",
    IMPACT_STALE: "Export blocked: Forge Impact evidence is STALE.",
    IMPACT_INCONCLUSIVE: "Export blocked: Forge Impact verdict is INCONCLUSIVE.",
    IMPACT_MISSING: "Export blocked: Forge Impact evaluation is MISSING.",
    DIGEST_MISMATCH: "Export blocked: evaluated digest does not match current stack digest.",
    CURRENT_DIGEST_MISSING: "Export blocked: current stack digest is missing.",
    EVALUATED_DIGEST_MISSING: "Export blocked: evaluated digest is missing.",
  },
  verdicts: {
    PASS: "PASS",
    FAIL: "FAIL",
    STALE: "STALE",
    INCONCLUSIVE: "INCONCLUSIVE",
    MISSING: "MISSING",
  },
  snapshotsTitle: "Undo Snapshots",
  snapshotsEmpty: "No pre-edit snapshots recorded yet.",
  snapshotActorLabel: "Actor",
  snapshotHashLabel: "SHA-256",
  undoButton: "Undo Snapshot",
  confirmUndoPrompt: "Revert stack matrices to this snapshot and verify SHA-256 parity?",
  confirmUndoButton: "Confirm Revert",
  cancelButton: "Cancel",
};

const VI_COPY: MergeStackCopy = {
  title: "Phẫu Thuật Trọng Số & Merge Stack",
  subtitle: "Sắp xếp các bước gộp LoRA/phổ theo thứ tự, xem trước sai lệch chuẩn Frobenius và hạng hiệu dụng, đồng thời khóa xuất GGUF theo Forge Impact.",
  regionLabel: "Bảng điều khiển Merge Stack phẫu thuật trọng số",
  stackBadge: "Merge Stack",
  familyLabel: "Họ mô hình",
  emptySteps: "Chưa có bước phẫu thuật nào trong stack. Hãy thêm một bước bên dưới để xem trước diff.",
  addStepHeading: "Thêm bước",
  addStepButton: "Thêm bước",
  stepEnabledLabel: "Đang bật",
  stepDisabledLabel: "Đang tắt",
  moveUpLabel: "Đưa bước lên",
  moveDownLabel: "Đưa bước xuống",
  removeStepLabel: "Xóa bước",
  targetsLabel: "Tensor mục tiêu",
  targetsPlaceholder: "Tất cả tensor được chính sách cho phép",
  targetsHint: "Danh sách tensor cách nhau bởi dấu phẩy; để trống để áp dụng cho mọi tensor hợp lệ.",
  params: {
    alpha: "Alpha",
    scale: "Tỉ lệ",
    k_per_task: "k / tác vụ",
    density: "Mật độ",
    drop_rate: "Tỉ lệ bỏ",
    seed: "Seed",
    keep_ratio: "Tỉ lệ giữ",
    target_rank: "Hạng đích",
  },
  methods: {
    tsv_m: {
      label: "TSV-M",
      description: "Làm trắng không gian con kỳ dị của các tác vụ nhưng vẫn giữ độ lớn.",
    },
    iso_c: {
      label: "ISO-C",
      description: "Cân bằng các giá trị kỳ dị khác 0 theo trung bình để giảm lấn át giữa tác vụ.",
    },
    ties: {
      label: "TIES",
      description: "Cắt trọng số nhỏ, chọn dấu đồng thuận và lấy trung bình các delta cùng dấu.",
    },
    dare: {
      label: "DARE",
      description: "Bỏ ngẫu nhiên theo mặt nạ Bernoulli và chuẩn hóa lại để giữ kỳ vọng.",
    },
    laser: {
      label: "LASER",
      description: "Cắt bớt các mode kỳ dị năng lượng thấp để giảm hạng hiệu dụng của ma trận.",
    },
  },
  previewTitle: "Xem trước Diff (Norm / Rank)",
  previewSubtitle: "Chạy thử không sửa đổi dữ liệu để so sánh chuẩn Frobenius và hạng hiệu dụng.",
  previewButton: "Cập nhật xem trước",
  digestLabel: "Mã băm stack",
  noPreviewData: "Hãy chạy xem trước để kiểm tra thay đổi norm và hạng hiệu dụng trên từng tensor.",
  policyAlertTitle: "Tensor bị chặn theo chính sách Fail-Closed",
  policyAlertBody: "Các tensor được bảo vệ không bao giờ bị âm thầm bỏ qua. Chúng giữ nguyên cho đến khi được gỡ khỏi mục tiêu.",
  policyBlockedBadge: "Bị chặn",
  policyAllowedBadge: "Cho phép",
  diffColumns: {
    tensor: "Tensor",
    normBefore: "Norm trước",
    normAfter: "Norm sau",
    deltaNorm: "Delta norm",
    relativeChange: "Thay đổi %",
    rankBefore: "Hạng trước",
    rankAfter: "Hạng sau",
    maxAbsDiff: "Max |delta|",
    status: "Chính sách",
  },
  gateTitle: "Cổng xuất GGUF theo Forge Impact",
  gateVerdictLabel: "Kết luận",
  gateCurrentDigestLabel: "SHA-256 hiện tại",
  gateEvaluatedDigestLabel: "SHA-256 đã đánh giá",
  gateDigestMatch: "Khớp mã băm",
  gateDigestMismatch: "Lệch mã băm",
  gateExportButton: "Xuất GGUF",
  gateReasons: {
    EXPORT_ALLOWED: "Đã xác minh Forge Impact PASS khớp mã băm stack hiện tại.",
    IMPACT_FAIL: "Khóa xuất: kết luận Forge Impact là FAIL.",
    IMPACT_STALE: "Khóa xuất: bằng chứng Forge Impact đã CŨ (STALE).",
    IMPACT_INCONCLUSIVE: "Khóa xuất: kết luận Forge Impact chưa đủ kết luận (INCONCLUSIVE).",
    IMPACT_MISSING: "Khóa xuất: thiếu kết quả đánh giá Forge Impact (MISSING).",
    DIGEST_MISMATCH: "Khóa xuất: mã băm đã đánh giá không khớp mã băm stack hiện tại.",
    CURRENT_DIGEST_MISSING: "Khóa xuất: thiếu mã băm stack hiện tại.",
    EVALUATED_DIGEST_MISSING: "Khóa xuất: thiếu mã băm đã đánh giá.",
  },
  verdicts: {
    PASS: "PASS",
    FAIL: "FAIL",
    STALE: "STALE",
    INCONCLUSIVE: "INCONCLUSIVE",
    MISSING: "MISSING",
  },
  snapshotsTitle: "Snapshot Hoàn Tác",
  snapshotsEmpty: "Chưa có snapshot trước khi chỉnh sửa nào được lưu.",
  snapshotActorLabel: "Tác nhân",
  snapshotHashLabel: "SHA-256",
  undoButton: "Hoàn tác snapshot",
  confirmUndoPrompt: "Khôi phục ma trận stack về snapshot này và xác minh đối khớp SHA-256?",
  confirmUndoButton: "Xác nhận hoàn tác",
  cancelButton: "Hủy",
};

export function getMergeStackCopy(locale: MergeStackLocale): MergeStackCopy {
  return locale === "vi" ? VI_COPY : EN_COPY;
}
