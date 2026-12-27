import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BehaviorLabPanel, type BehaviorLabPanelProps } from "./BehaviorLabPanel";

afterEach(cleanup);

const item = {
  case_id: "one", prompt: "Thủ đô?", bad_output: "Sai", split: "train", status: "pending", redaction_count: 2,
} as const;
const approved = { ...item, status: "approved", corrected_output: "Hà Nội" } as const;

function setup(overrides: Partial<BehaviorLabPanelProps> = {}) {
  const props: BehaviorLabPanelProps = {
    language: "en", cases: [item], onCapture: vi.fn(), onImport: vi.fn(),
    onReview: vi.fn(), onReplay: vi.fn(), onBuildDataset: vi.fn(), ...overrides,
  };
  const { rerender } = render(<BehaviorLabPanel {...props} />);
  return { props, update: (changes: Partial<BehaviorLabPanelProps>) =>
    rerender(<BehaviorLabPanel {...props} {...changes} />) };
}

function change(label: string, value: string) {
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
}

const button = (name: string) => screen.getByRole("button", { name });

describe("Behavior Lab", () => {
  it("tags a failure explicitly and retains drafts across languages", () => {
    const { props, update } = setup();
    expect(screen.getByRole("region", { name: "Behavior Lab" })).toBeInTheDocument();
    change("Split", "holdout");
    change("Prompt", "Câu hỏi mới");
    change("Failed response", "Lỗi");
    update({ language: "vi" });
    expect(screen.getByRole("region", { name: "Phòng thử nghiệm hành vi" })).toHaveAttribute("lang", "vi");
    expect(screen.getByLabelText("Câu hỏi")).toHaveValue("Câu hỏi mới");
    expect(props.onCapture).not.toHaveBeenCalled();
    fireEvent.click(button("Ghi nhận lỗi"));
    expect(props.onCapture).toHaveBeenCalledWith({ prompt: "Câu hỏi mới", bad_output: "Lỗi", split: "holdout" });
  });

  it("imports only on request and reports redacted fields", () => {
    const { props } = setup();
    expect(button("Import and redact")).toBeDisabled();
    const file = new File(["{}"], "transcript.jsonl");
    fireEvent.change(screen.getByLabelText("Transcript (JSON or JSONL)"), { target: { files: [file] } });
    expect(props.onImport).not.toHaveBeenCalled();
    fireEvent.click(button("Import and redact"));
    expect(props.onImport).toHaveBeenCalledWith(file, "train");
    expect(screen.getByRole("status")).toHaveTextContent("Fields redacted: 2");
  });

  it("approves corrections and allows revocation", () => {
    const { props, update } = setup();
    fireEvent.click(screen.getByText(/Pending · Thủ đô/));
    change("Corrected response", "Hà Nội");
    fireEvent.click(button("Approve"));
    expect(props.onReview).toHaveBeenCalledWith("one", "approved", "Hà Nội");
    update({ cases: [approved] });
    fireEvent.click(button("Revoke approval"));
    expect(props.onReview).toHaveBeenLastCalledWith("one", "pending");
  });

  it("renders model re-run differences and saved-answer comparison safely in EN and VI", () => {
    const { props, update } = setup({
      replayMode: "model_rerun",
      modelVerification: {
        baseline_model_id: "local-a",
        candidate_model_id: "local-a",
        same_model_verified: true,
      },
      diffs: (["fixed", "still_failing", "regressed", "still_passing", "not_scored"] as const).map(outcome => ({
        case_id: outcome, outcome, baseline: { output: "old" }, candidate: { output: "new" },
      })),
    });
    change("Candidate system prompt", "Chỉ JSON");
    change("Top P", "0.8");
    expect(props.onReplay).not.toHaveBeenCalled();
    fireEvent.click(button("Compare saved answers"));
    expect(props.onReplay).toHaveBeenCalledWith({ system_prompt: "Chỉ JSON", temperature: 0, top_p: 0.8 });
    for (const label of ["Fixed", "Still failing", "Regressed", "Still passing", "Not scored"]) {
      expect(screen.getByRole("cell", { name: label })).toBeInTheDocument();
    }
    expect(screen.getByTestId("behavior-replay-mode-banner")).toHaveTextContent("Re-run model");
    update({ language: "vi" });
    expect(screen.getByRole("table", { name: "Chạy lại mô hình" })).toHaveTextContent("Phát sinh lỗi");
    expect(screen.getByText("Đã sửa")).toBeInTheDocument();
    expect(screen.getByText("Vẫn lỗi")).toBeInTheDocument();
    expect(screen.getByRole("cell", { name: "Chưa chấm" })).toBeInTheDocument();

    update({
      language: "en",
      replayMode: "saved_answer_diff",
      recommendation: { action: "config_fix_sufficient", suggest_training: false, reason: "stale" },
    });
    expect(screen.getByTestId("behavior-replay-mode-banner")).toHaveTextContent("Compare saved answers");
    expect(screen.getByRole("cell", { name: "Pass (saved answer)" })).toBeInTheDocument();
    expect(screen.getByText("Confirmed AI improvements: 0")).toBeInTheDocument();
    expect(screen.queryByText(/No training suggested/)).not.toBeInTheDocument();

    update({
      language: "vi",
      replayMode: "saved_answer_diff",
      recommendation: { action: "config_fix_sufficient", suggest_training: false, reason: "stale" },
    });
    expect(screen.getByTestId("behavior-replay-mode-banner")).toHaveTextContent("So đáp án lưu sẵn");
    expect(screen.getByRole("cell", { name: "Đạt (đáp án lưu sẵn)" })).toBeInTheDocument();
    expect(screen.getByText("Số câu xác nhận AI tiến bộ: 0")).toBeInTheDocument();
    expect(screen.queryByText(/Không cần huấn luyện/)).not.toBeInTheDocument();

    update({
      language: "en",
      replayMode: "model_rerun",
      modelVerification: {
        baseline_model_id: "local-a",
        candidate_model_id: "local-a",
        same_model_verified: true,
      },
      verifiedAiFixedCount: 1,
      recommendation: {
        action: "config_fix_sufficient",
        suggest_training: false,
        recommend_keep_config: true,
        verified_ai_fixed_count: 1,
        reason: "verified",
      },
    });
    expect(screen.getByText(/Config fix verified on the same model/)).toBeInTheDocument();
    expect(screen.getByText("Confirmed AI improvements: 1")).toBeInTheDocument();

    update({
      language: "en",
      replayMode: "model_rerun",
      modelVerification: {
        baseline_model_id: "local-a",
        candidate_model_id: "local-b",
        same_model_verified: false,
      },
      verifiedAiFixedCount: 1,
      recommendation: {
        action: "config_fix_sufficient",
        suggest_training: false,
        recommend_keep_config: true,
        reason: "mismatch",
      },
    });
    expect(screen.getByText("Confirmed AI improvements: 0")).toBeInTheDocument();
    expect(screen.queryByText(/Config fix verified on the same model/)).not.toBeInTheDocument();
  });

  it("blocks missing approvals, missing answers and normalized holdout overlap", () => {
    const { props, update } = setup();
    expect(button("Export dataset")).toBeDisabled();
    update({ cases: [{ ...item, status: "approved" }] });
    expect(button("Export dataset")).toBeDisabled();
    update({ cases: [approved, { ...item, case_id: "two", split: "holdout", prompt: " THỦ   ĐÔ? ".normalize("NFD") }] });
    expect(screen.getByRole("alert")).toHaveTextContent("overlap");
    fireEvent.click(button("Export dataset"));
    expect(props.onBuildDataset).not.toHaveBeenCalled();
    update({ cases: [approved], language: "vi" });
    change("Định dạng dữ liệu", "preference");
    fireEvent.click(button("Xuất bộ dữ liệu"));
    expect(props.onBuildDataset).toHaveBeenCalledWith("preference");
  });
});

it("opens Weight Surgery honestly and sends approved sets to Studio with holdout guards", () => {
  const send = vi.fn();
  const sendStudio = vi.fn();
  const holdout = { ...approved, case_id: "private", split: "holdout" as const, prompt: "reserved" };
  const { update } = setup({ cases: [holdout], onSendToSurgery: send, onSendToStudio: sendStudio });
  const surgeryBtn = button("Open Weight Surgery");
  const studioBtn = button("Send approved set to Studio");
  expect(surgeryBtn).toBeDisabled();
  expect(studioBtn).toBeDisabled();
  update({ cases: [approved, { ...item, case_id: "pending" }, holdout] });
  fireEvent.click(surgeryBtn);
  expect(send.mock.calls).toEqual([[{ caseCount: 1, failureCluster: "approved_training_failures" }]]);
  fireEvent.click(studioBtn);
  expect(sendStudio).toHaveBeenLastCalledWith({ format: "sft", objective: "sft" });
  update({ language: "vi", cases: [approved, { ...item, case_id: "pending" }, holdout] });
  expect(button("Mở Phẫu thuật trọng số")).toBeEnabled();
  change("Định dạng dữ liệu", "preference");
  change("Mục tiêu huấn luyện", "orpo");
  fireEvent.click(button("Đưa bộ đã duyệt vào Studio"));
  expect(sendStudio).toHaveBeenLastCalledWith({ format: "preference", objective: "orpo" });
  update({ language: "en", cases: [approved, { ...holdout, prompt: approved.prompt }] });
  expect(surgeryBtn).toBeDisabled();
  expect(button("Send approved set to Studio")).toBeDisabled();
});
