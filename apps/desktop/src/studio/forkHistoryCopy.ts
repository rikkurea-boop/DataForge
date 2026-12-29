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
}

const en: ForkHistoryCopy = {
  openButton: "Full History & Fork",
  drawerTitle: "Full History & Fork",
  drawerSubtitle: "Browse every milestone beyond the 8 most recent runs. Forking a branch never changes the served model.",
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
  evidenceReady: "Verified evidence present",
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
  localPreviewNote: "Live backend IPC not connected; displaying local in-memory history.",
};

const vi: ForkHistoryCopy = {
  openButton: "Toàn bộ lịch sử & Fork",
  drawerTitle: "Toàn bộ lịch sử & Fork",
  drawerSubtitle: "Xem đầy đủ mọi mốc vượt quá 8 lần chạy gần nhất. Tạo nhánh thử không bao giờ đổi mô hình đang phục vụ.",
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
  evidenceReady: "Đã có bằng chứng xác minh",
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
  localPreviewNote: "Chưa kết nối IPC backend trực tiếp; đang hiển thị lịch sử cục bộ trong bộ nhớ.",
};

export function getForkHistoryCopy(locale: ForkHistoryLocale = "en"): ForkHistoryCopy {
  return locale === "vi" ? vi : en;
}
