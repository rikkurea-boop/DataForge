export type ForkHistoryLocale = "en" | "vi";

export interface ForkHistoryCopy {
  openButton: string;
  drawerTitle: string;
  drawerSubtitle: string;
  closeLabel: string;
  searchLabel: string;
  searchPlaceholder: string;
  allBranches: string;
  countSummary: (shown: number, total: number) => string;
  emptyState: string;
  servingBadge: string;
  draftBadge: string;
  parentLabel: string;
  rootParent: string;
  previewTitle: string;
  sourceLabel: string;
  deltaLabel: string;
  branchLabel: string;
  noteLabel: string;
  evalLabel: string;
  evidenceReady: string;
  evidenceMissing: string;
  noNote: string;
  noEval: string;
  selectPrompt: string;
  revertCardTitle: string;
  revertCardHint: string;
  branchInputLabel: string;
  branchInputPlaceholder: string;
  revertButton: string;
  branchRequiredError: string;
  revertSuccess: (branch: string) => string;
  serveCardTitle: string;
  serveCardHint: string;
  serveButton: string;
  serveConfirmTitle: string;
  serveConfirmBody: (name: string) => string;
  serveConfirmButton: string;
  serveCancelButton: string;
  serveCancelledNotice: string;
  serveBlockedNoEvidence: string;
  serveSuccess: (name: string) => string;
  actionFailed: string;
  localPreviewNote: string;
  fullscreenEnter: string;
  fullscreenExit: string;
  zoomInLabel: string;
  zoomOutLabel: string;
  zoomResetLabel: string;
  panHint: string;
  compareToggle: string;
  compareExit: string;
  compareTitle: string;
  compareSlotA: string;
  compareSlotB: string;
  compareSwap: string;
  comparePickHint: string;
  compareSectionLineage: string;
  compareSectionDataset: string;
  compareSectionConfig: string;
  compareSectionResults: string;
  compareSameBadge: string;
  compareDiffBadge: string;
  compareNoConfigKeys: string;
}

const en: ForkHistoryCopy = {
  openButton: "Full History & Fork",
  drawerTitle: "Full History & Fork",
  drawerSubtitle: "Start a new branch from a saved milestone. The original branch and serving model stay unchanged.",
  closeLabel: "Close",
  searchLabel: "Search all milestones",
  searchPlaceholder: "Search by milestone, branch, ID, or note…",
  allBranches: "All branches",
  countSummary: (shown, total) => `${shown} of ${total} milestones`,
  emptyState: "No milestones match the current search or branch filter.",
  servingBadge: "Serving",
  draftBadge: "Draft",
  parentLabel: "Parent",
  rootParent: "root",
  previewTitle: "Source & diff preview",
  sourceLabel: "Source",
  deltaLabel: "Changes",
  branchLabel: "Branch",
  noteLabel: "Note",
  evalLabel: "Evaluation",
  evidenceReady: "Evaluation attached",
  evidenceMissing: "Evidence missing — serving blocked",
  noNote: "No note recorded",
  noEval: "No evaluation attached",
  selectPrompt: "Select a milestone to inspect its source, diff, and safe actions.",
  revertCardTitle: "Revert & Branch",
  revertCardHint: "Does NOT change served model",
  branchInputLabel: "New branch name",
  branchInputPlaceholder: "e.g. exp/from-m2",
  revertButton: "Revert & Branch",
  branchRequiredError: "Enter a new branch name before forking.",
  revertSuccess: (branch) => `Created branch "${branch}". Served model unchanged.`,
  serveCardTitle: "Use This Model",
  serveCardHint: "Changes served model (requires verified evidence & confirmation)",
  serveButton: "Use This Model",
  serveConfirmTitle: "Confirm serving model swap",
  serveConfirmBody: (name) => `Switch the active served model to "${name}"? This does not merge weights or push to GitHub.`,
  serveConfirmButton: "Confirm & Serve",
  serveCancelButton: "Cancel",
  serveCancelledNotice: "Cancelled — served model unchanged.",
  serveBlockedNoEvidence: "Cannot serve this milestone without verified evaluation evidence.",
  serveSuccess: (name) => `Serving model switched to "${name}".`,
  actionFailed: "Action could not be completed.",
  localPreviewNote: "Saved checkpoints unavailable. Run history is read-only.",
  fullscreenEnter: "Full screen",
  fullscreenExit: "Exit full screen",
  zoomInLabel: "Zoom in",
  zoomOutLabel: "Zoom out",
  zoomResetLabel: "Reset zoom",
  panHint: "Drag map to pan · Use +/- to zoom",
  compareToggle: "Compare 2 branches",
  compareExit: "Close comparison",
  compareTitle: "Branch comparison",
  compareSlotA: "Branch A",
  compareSlotB: "Branch B",
  compareSwap: "Swap A ↔ B",
  comparePickHint: "Click a second milestone on the map or pick from the lists below. Serving model stays unchanged.",
  compareSectionLineage: "Lineage & Serving",
  compareSectionDataset: "Dataset / Source",
  compareSectionConfig: "Configuration & Changes",
  compareSectionResults: "Results & Evidence",
  compareSameBadge: "Same",
  compareDiffBadge: "Different",
  compareNoConfigKeys: "No structured config fields recorded.",
};

const vi: ForkHistoryCopy = {
  openButton: "Toàn bộ lịch sử & Fork",
  drawerTitle: "Toàn bộ lịch sử & Fork",
  drawerSubtitle: "Chọn một mốc cũ để thử hướng mới. Nhánh gốc và mô hình đang dùng vẫn được giữ nguyên.",
  closeLabel: "Đóng",
  searchLabel: "Tìm trong toàn bộ các mốc",
  searchPlaceholder: "Tìm theo tên mốc, nhánh, mã hoặc ghi chú…",
  allBranches: "Tất cả nhánh",
  countSummary: (shown, total) => `${shown} / ${total} mốc`,
  emptyState: "Không có mốc nào khớp với từ khóa hoặc bộ lọc nhánh hiện tại.",
  servingBadge: "Đang phục vụ",
  draftBadge: "Bản nháp",
  parentLabel: "Mốc cha",
  rootParent: "gốc",
  previewTitle: "Xem trước nguồn & thay đổi",
  sourceLabel: "Nguồn dữ liệu",
  deltaLabel: "Thay đổi",
  branchLabel: "Nhánh",
  noteLabel: "Ghi chú",
  evalLabel: "Đánh giá",
  evidenceReady: "Có kết quả đánh giá",
  evidenceMissing: "Thiếu bằng chứng — đã chặn đổi mô hình",
  noNote: "Chưa có ghi chú",
  noEval: "Chưa có kết quả đánh giá",
  selectPrompt: "Chọn một mốc để xem nguồn, thay đổi và các thao tác an toàn.",
  revertCardTitle: "Quay về (mở nhánh thử)",
  revertCardHint: "Không đổi mô hình đang phục vụ",
  branchInputLabel: "Tên nhánh thử mới",
  branchInputPlaceholder: "vd: exp/tu-m2",
  revertButton: "Quay về (mở nhánh thử)",
  branchRequiredError: "Vui lòng nhập tên nhánh mới trước khi tạo.",
  revertSuccess: (branch) => `Đã tạo nhánh "${branch}". Mô hình đang phục vụ không thay đổi.`,
  serveCardTitle: "Dùng bản này",
  serveCardHint: "Đổi mô hình đang phục vụ (cần bằng chứng & xác nhận)",
  serveButton: "Dùng bản này",
  serveConfirmTitle: "Xác nhận đổi mô hình đang phục vụ",
  serveConfirmBody: (name) => `Chuyển mô hình đang phục vụ sang "${name}"? Thao tác này không gộp trọng số và không đẩy lên GitHub.`,
  serveConfirmButton: "Xác nhận đổi mô hình",
  serveCancelButton: "Hủy",
  serveCancelledNotice: "Đã hủy — mô hình đang phục vụ không thay đổi.",
  serveBlockedNoEvidence: "Không thể dùng bản này khi chưa có bằng chứng đánh giá đã xác minh.",
  serveSuccess: (name) => `Đã chuyển mô hình đang phục vụ sang "${name}".`,
  actionFailed: "Không thể hoàn tất thao tác.",
  localPreviewNote: "Chưa tải được kho mốc. Bạn chỉ có thể xem lịch sử chạy.",
  fullscreenEnter: "Toàn màn hình",
  fullscreenExit: "Thu gọn",
  zoomInLabel: "Phóng to",
  zoomOutLabel: "Thu nhỏ",
  zoomResetLabel: "Đặt lại tỷ lệ",
  panHint: "Kéo thả sơ đồ để di chuyển · Dùng +/- để phóng to/thu nhỏ",
  compareToggle: "So sánh 2 nhánh",
  compareExit: "Đóng so sánh",
  compareTitle: "So sánh hai nhánh",
  compareSlotA: "Nhánh A",
  compareSlotB: "Nhánh B",
  compareSwap: "Đổi A ↔ B",
  comparePickHint: "Bấm mốc thứ hai trên sơ đồ hoặc chọn ở danh sách bên dưới. Mô hình đang phục vụ không thay đổi.",
  compareSectionLineage: "Quan hệ nguồn & phục vụ",
  compareSectionDataset: "Dữ liệu nguồn",
  compareSectionConfig: "Cấu hình & Thay đổi",
  compareSectionResults: "Kết quả & Bằng chứng",
  compareSameBadge: "Giống nhau",
  compareDiffBadge: "Khác nhau",
  compareNoConfigKeys: "Chưa có trường cấu hình chi tiết.",
};

export function getForkHistoryCopy(locale: ForkHistoryLocale = "en"): ForkHistoryCopy {
  return locale === "vi" ? vi : en;
}
