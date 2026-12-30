import { useEffect } from "react";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { type StudioOverview, type StudioRun, desktopIpc } from "./desktopIpc";
import { LanguageProvider, useI18n } from "./i18n";
import { ForkHistoryDrawer, studioRunsToMilestones, type ForkMilestone } from "./studio/ForkHistoryDrawer";
import { RunHistoryCell } from "./studio/RunHistoryCell";

afterEach(cleanup);

function SetVietnamese() {
  const { setLanguage } = useI18n();
  useEffect(() => {
    setLanguage("vi");
  }, [setLanguage]);
  return null;
}

function makeMilestones(count: number): ForkMilestone[] {
  return Array.from({ length: count }, (_, idx) => {
    const num = count - idx; // newest first: M12, M11, ..., M2, M1
    return {
      checkpoint_id: `ckpt-m${num}`,
      name: `M${num}`,
      branch_name: num >= 10 ? "exp/high-lr" : "main",
      parent_checkpoint_id: num > 1 ? `ckpt-m${num - 1}` : null,
      is_serving: num === count,
      created_at: `2026-12-${String(num).padStart(2, "0")}T10:00:00Z`,
      run_id: `run-${num}`,
      note: num === 2 ? "clean general translation baseline" : `iteration ${num}`,
      source_label: `vi-legal@v${num > 6 ? 2 : 1} · qwen3-2b`,
      delta_summary: num === 1 ? "Initial milestone" : `lr=${num}e-4, adapter updated`,
      eval_summary: `bleu=${(0.7 + num * 0.01).toFixed(2)}`,
      evidence_present: num !== 3, // M3 intentionally missing evidence
    };
  });
}

function makeRuns(count: number): StudioRun[] {
  return Array.from({ length: count }, (_, idx) => {
    const num = count - idx;
    return {
      run_id: `run-${num}`,
      kind: "finetune",
      base_model: "qwen3-2b",
      status: "completed",
      execution_mode: "local",
      runtime_spec: "cpu",
      error: null,
      config_summary: {
        milestone_name: `M${num}`,
        branch_name: "main",
        manifest_artifact_id: `ds-${num}`,
        note: num === 2 ? "find-me-beyond-8" : `note-${num}`,
      },
      events: [],
      artifacts: {},
      created_at: `2026-12-${String(num).padStart(2, "0")}T10:00:00Z`,
      updated_at: `2026-12-${String(num).padStart(2, "0")}T11:00:00Z`,
    } as StudioRun;
  });
}

describe("DF-150 ForkHistoryDrawer & RunHistoryCell integration", () => {
  it("preserves 8-item recent strip in RunHistoryCell and opens Full History & Fork drawer with 12+ milestones", async () => {
    const runs = makeRuns(12);
    vi.spyOn(desktopIpc, "studioRunsList").mockResolvedValue({ runs });

    const { container } = render(
      <LanguageProvider>
        <RunHistoryCell
          projectName="Translation"
          overview={{ runs: runs.slice(0, 12), counts: { runs: 12 } } as StudioOverview}
          hasActiveRun={false}
          manualRefresh={vi.fn()}
          busy={false}
          collapsedCells={[]}
          toggleStudioCell={vi.fn()}
          cancellingRunId={null}
          cancelActiveRun={vi.fn()}
          hideTelemetryOutputs
        />
      </LanguageProvider>,
    );

    // Recent strip stays capped at 8 initially
    expect(container.querySelectorAll(".studio-run-item").length).toBe(8);

    // Open Full History & Fork drawer
    fireEvent.click(screen.getByRole("button", { name: "Full History & Fork" }));
    const dialog = screen.getByRole("dialog", { name: "Full History & Fork" });
    expect(dialog).toBeTruthy();

    const list = within(dialog).getByTestId("fork-milestone-list");
    expect(within(list).getAllByRole("button").length).toBe(12);

    // Discover M2 beyond the 8 recent items via search
    fireEvent.change(within(dialog).getByRole("searchbox"), { target: { value: "find-me-beyond-8" } });
    expect(within(list).getAllByRole("button").length).toBe(1);
    expect(within(list).getByText("M2")).toBeTruthy();

    // Escape closes drawer
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("distinguishes Revert & Branch vs Use This Model in EN, supports Cancel without swapping, and blocks missing evidence", async () => {
    const milestones = makeMilestones(12);
    const onRevertAndFork = vi.fn().mockResolvedValue({ ok: true, branchName: "exp/m2-retry" });
    const onRequestServe = vi.fn().mockResolvedValue({ ok: true, servingModelChanged: true });

    render(
      <ForkHistoryDrawer
        open
        onClose={vi.fn()}
        locale="en"
        projectName="Legal VI"
        milestones={milestones}
        onRevertAndFork={onRevertAndFork}
        onRequestServe={onRequestServe}
      />,
    );

    const dialog = screen.getByRole("dialog", { name: "Full History & Fork" });

    // Branch filter pills work
    fireEvent.click(within(dialog).getByRole("button", { name: "exp/high-lr" }));
    const list = within(dialog).getByTestId("fork-milestone-list");
    expect(within(list).getAllByRole("button").length).toBe(3);

    fireEvent.click(within(dialog).getByRole("button", { name: "All branches" }));
    expect(within(list).getAllByRole("button").length).toBe(12);

    // Find and select M2
    fireEvent.change(within(dialog).getByRole("searchbox"), { target: { value: "clean general translation" } });
    fireEvent.click(within(list).getByRole("button", { name: /M2/ }));

    // Action 1: Revert & Branch clearly states it does NOT change served model
    const revertCard = within(dialog).getByTestId("revert-fork-card");
    expect(within(revertCard).getByText("Does NOT change served model")).toBeTruthy();
    fireEvent.change(within(revertCard).getByRole("textbox"), { target: { value: "exp/m2-retry" } });
    fireEvent.click(within(revertCard).getByRole("button", { name: "Revert & Branch" }));

    await screen.findByText(/exp\/m2-retry/);
    expect(onRevertAndFork).toHaveBeenCalledTimes(1);
    expect(onRevertAndFork).toHaveBeenCalledWith(expect.objectContaining({
      checkpointId: "ckpt-m2",
      newBranchName: "exp/m2-retry",
    }));
    expect(onRequestServe).not.toHaveBeenCalled();

    // Action 2: Use This Model opens confirmation; Cancel leaves served model untouched
    let serveCard = within(dialog).getByTestId("serve-model-card");
    expect(within(serveCard).getByText(/Changes served model/)).toBeTruthy();
    fireEvent.click(within(serveCard).getByRole("button", { name: "Use This Model" }));
    const confirmPanel = within(serveCard).getByTestId("serve-confirm-panel");
    fireEvent.click(within(confirmPanel).getByRole("button", { name: "Cancel" }));
    expect(onRequestServe).not.toHaveBeenCalled();
    expect(within(dialog).getByText("Cancelled — served model unchanged.")).toBeTruthy();

    // Confirmed serve with verified evidence calls onRequestServe
    fireEvent.click(within(serveCard).getByRole("button", { name: "Use This Model" }));
    fireEvent.click(within(serveCard).getByRole("button", { name: "Confirm & Serve" }));
    await screen.findByText(/Serving model switched to "M2"/);
    expect(onRequestServe).toHaveBeenCalledTimes(1);
    expect(onRequestServe).toHaveBeenCalledWith(expect.objectContaining({
      checkpointId: "ckpt-m2",
      confirmed: true,
      evidencePresent: true,
    }));

    // Select M3 (missing evidence) -> Confirm & Serve must be disabled
    fireEvent.change(within(dialog).getByRole("searchbox"), { target: { value: "iteration 3" } });
    fireEvent.click(within(list).getByRole("button", { name: /M3/ }));
    serveCard = within(dialog).getByTestId("serve-model-card");
    fireEvent.click(within(serveCard).getByRole("button", { name: "Use This Model" }));
    const confirmBtn = within(serveCard).getByRole("button", { name: "Confirm & Serve" }) as HTMLButtonElement;
    expect(confirmBtn.disabled).toBe(true);
    expect(within(serveCard).getByText(/Cannot serve this milestone without verified evaluation evidence/)).toBeTruthy();
  });

  it("renders complete Vietnamese copy when locale is vi", () => {
    const runs = makeRuns(10);

    render(
      <LanguageProvider>
        <SetVietnamese />
        <RunHistoryCell
          projectName="Dự án VI"
          overview={{ runs, counts: { runs: 10 } } as StudioOverview}
          hasActiveRun={false}
          manualRefresh={vi.fn()}
          busy={false}
          collapsedCells={[]}
          toggleStudioCell={vi.fn()}
          cancellingRunId={null}
          cancelActiveRun={vi.fn()}
          hideTelemetryOutputs
        />
      </LanguageProvider>,
    );

    fireEvent.click(screen.getByRole("button", { name: "Toàn bộ lịch sử & Fork" }));
    const dialog = screen.getByRole("dialog", { name: "Toàn bộ lịch sử & Fork" });
    expect(within(dialog).getByText("Không đổi mô hình đang phục vụ")).toBeTruthy();
    expect(within(dialog).getByText("Đổi mô hình đang phục vụ (cần bằng chứng & xác nhận)")).toBeTruthy();
    expect(within(dialog).getByRole("button", { name: "Dùng bản này" })).toBeTruthy();
    expect(within(dialog).getByRole("button", { name: "Đóng" })).toBeTruthy();

    fireEvent.click(within(dialog).getByRole("button", { name: "Dùng bản này" }));
    expect(within(dialog).getByRole("button", { name: "Hủy" })).toBeTruthy();
  });
});

it("traces only recorded ancestry across sibling branches, including after filtering", () => {
  const nodes = makeMilestones(4);
  nodes[0].parent_checkpoint_id = "ckpt-m2";
  nodes[0].branch_name = "retry";
  render(<ForkHistoryDrawer open milestones={nodes} onClose={vi.fn()} />);
  const map = screen.getByTestId("fork-milestone-list");
  expect(map.querySelectorAll("path")).toHaveLength(3);
  fireEvent.click(within(map).getByText("M4"));
  expect(map.querySelectorAll("path.traced")).toHaveLength(2);
  expect(within(map).getByText("M3").parentElement).not.toHaveClass("traced");
  expect(screen.getByRole("button", {name:"Revert & Branch"})).toBeDisabled();
  fireEvent.click(screen.getByRole("button", {name:"retry"}));
  expect(map.querySelectorAll("path")).toHaveLength(0);
  expect(studioRunsToMilestones(makeRuns(3)).every(m => !m.parent_checkpoint_id)).toBe(true);
});
