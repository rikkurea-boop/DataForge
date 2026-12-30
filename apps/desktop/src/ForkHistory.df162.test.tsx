import { waitFor, act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { buildForkComparison, clampForkZoom } from "./studio/forkCompare";
import { ForkHistoryDrawer, type ForkMilestone } from "./studio/ForkHistoryDrawer";

afterEach(cleanup);

const MILESTONES: ForkMilestone[] = [
  {
    dataset_sha256: "a".repeat(64),
    checkpoint_id: "ckpt-m12",
    name: "M12 · LoRA r32",
    branch_name: "exp/lora-r32",
    parent_checkpoint_id: "ckpt-m2",
    forked_from_checkpoint_id: "ckpt-m2",
    is_serving: false,
    created_at: "2026-12-22T10:00:00Z",
    run_id: "ft-12",
    note: "Higher rank trial",
    source_label: "dataset:jp-vi-v2 · qwen3-2b",
    delta_summary: "epochs=3, lora_r=32, lr=2e-4",
    eval_summary: "domain +4.2% / general +0.1%",
    evidence_present: true,
    config_summary: { epochs: 3, lora_r: 32, learning_rate: "2e-4", loss: 0.8 },
  },
  {
    dataset_sha256: "b".repeat(64),
    checkpoint_id: "ckpt-m10",
    name: "M10 · Stable Serving",
    branch_name: "main",
    parent_checkpoint_id: "ckpt-m2",
    is_serving: true,
    created_at: "2026-12-20T10:00:00Z",
    run_id: "ft-10",
    note: "Currently serving",
    source_label: "dataset:jp-vi-v1 · qwen3-2b",
    delta_summary: "epochs=2, lora_r=16, lr=1e-4",
    eval_summary: "domain +2.5% / general +0.0%",
    evidence_present: true,
    config_summary: { epochs: 2, lora_r: 16, learning_rate: "1e-4", loss: 0.9 },
  },
  {
    checkpoint_id: "ckpt-m2",
    name: "M2 · JP-VI Base",
    branch_name: "main",
    parent_checkpoint_id: null,
    is_serving: false,
    created_at: "2026-12-12T10:00:00Z",
    run_id: "ft-02",
    note: "Root baseline",
    source_label: "dataset:jp-vi-v1 · qwen3-2b",
    delta_summary: "epochs=1, lora_r=16, lr=1e-4",
    eval_summary: "baseline",
    evidence_present: false,
    config_summary: { epochs: 1, lora_r: 16, learning_rate: "1e-4", loss: 1.3 },
  },
];

describe("DF-162 Full-screen Fork Lineage & 2-Branch Comparison", () => {
  it("clamps zoom levels cleanly and computes structured config diffs", () => {
    expect(clampForkZoom(0.1)).toBe(0.5);
    expect(clampForkZoom(3.5)).toBe(2.0);
    expect(clampForkZoom(1.2)).toBe(1.2);
    expect(clampForkZoom(Number.NaN)).toBe(1);

    const diff = buildForkComparison(MILESTONES[0], MILESTONES[1]);
    expect(diff.parentA).toBe("ckpt-m2");
    expect(diff.parentB).toBe("ckpt-m2");
    expect(diff.sameDataset).toBe(false);
    expect(diff.sameEval).toBe(false);
    expect(diff.changedConfigCount).toBe(4);
    expect(diff.configRows.map((r) => r.key)).toEqual(["epochs", "learning_rate", "lora_r", "loss"]);
  });

  it("supports full-screen toggle, zoom controls, drag-to-pan, and 2-branch comparison without swapping serving model", () => {
    const onRequestServe = vi.fn();

    render(
      <ForkHistoryDrawer
        open
        onClose={vi.fn()}
        locale="vi"
        projectName="JP-VI 2B"
        milestones={MILESTONES}
        onRequestServe={onRequestServe}
      />,
    );

    const dialog = screen.getByRole("dialog", { name: "Toàn bộ lịch sử & Fork" });
    expect(dialog).toHaveAttribute("data-fullscreen", "false");

    // Toggle fullscreen on & off
    fireEvent.click(screen.getByTestId("fork-fullscreen-toggle"));
    expect(dialog).toHaveAttribute("data-fullscreen", "true");
    expect(screen.getByTestId("fork-fullscreen-toggle")).toHaveTextContent("Thu gọn");

    // Zoom controls (+ / - / reset + clamp)
    const map = screen.getByTestId("fork-milestone-list");
    expect(screen.getByTestId("fork-zoom-level")).toHaveTextContent("100%");
    fireEvent.click(screen.getByTestId("fork-zoom-in"));
    expect(screen.getByTestId("fork-zoom-level")).toHaveTextContent("120%");
    expect(map).toHaveAttribute("data-zoom", "1.2");
    fireEvent.click(screen.getByTestId("fork-zoom-out"));
    fireEvent.click(screen.getByTestId("fork-zoom-out"));
    expect(screen.getByTestId("fork-zoom-level")).toHaveTextContent("80%");
    fireEvent.click(screen.getByTestId("fork-zoom-reset"));
    expect(screen.getByTestId("fork-zoom-level")).toHaveTextContent("100%");

    // Drag-to-pan on empty canvas updates scrollLeft/scrollTop
    map.scrollLeft = 50;
    map.scrollTop = 40;
    act(() => {
      map.dispatchEvent(new MouseEvent("pointerdown", { bubbles: true, button: 0, clientX: 200, clientY: 150 }));
    });
    expect(map).toHaveAttribute("data-panning", "true");
    act(() => {
      map.dispatchEvent(new MouseEvent("pointermove", { bubbles: true, clientX: 140, clientY: 110 }));
    });
    expect(map.scrollLeft).toBe(110);
    expect(map.scrollTop).toBe(80);
    act(() => {
      map.dispatchEvent(new MouseEvent("pointerup", { bubbles: true, button: 0 }));
    });
    expect(map).toHaveAttribute("data-panning", "false");

    // Open comparison mode and pick two branches
    fireEvent.click(screen.getByTestId("fork-compare-toggle"));
    const panel = screen.getByTestId("fork-compare-panel");
    expect(panel).toBeInTheDocument();
    expect(within(panel).getByText("Quan hệ nguồn & phục vụ")).toBeInTheDocument();
    expect(within(panel).getByText("Dữ liệu nguồn")).toBeInTheDocument();
    expect(within(panel).getByText("Cấu hình & Thay đổi")).toBeInTheDocument();
    expect(within(panel).getByText("Kết quả & Bằng chứng")).toBeInTheDocument();

    // Verify A & B markers exist on the tree map
    expect(map.querySelector('[data-compare-slot="A"]')).not.toBeNull();
    expect(map.querySelector('[data-compare-slot="B"]')).not.toBeNull();

    // Change B to M2 via dropdown and verify diff updates
    fireEvent.change(screen.getByTestId("fork-compare-select-b"), { target: { value: "ckpt-m2" } });
    expect(within(panel).getByText("baseline")).toBeInTheDocument();

    // Swap A <-> B
    fireEvent.click(screen.getByTestId("fork-compare-swap"));
    expect((screen.getByTestId("fork-compare-select-a") as HTMLSelectElement).value).toBe("ckpt-m2");
    expect((screen.getByTestId("fork-compare-select-b") as HTMLSelectElement).value).toBe("ckpt-m12");

    // Clicking another node in compare mode updates B without swapping serving model
    fireEvent.click(within(map).getByRole("button", { name: /M10/ }));
    expect((screen.getByTestId("fork-compare-select-b") as HTMLSelectElement).value).toBe("ckpt-m10");
    expect(onRequestServe).not.toHaveBeenCalled();
  });
});

it("compares dataset bytes and never treats missing evaluations as matching", () => {
  const a = {...MILESTONES[0], eval_summary: null};
  expect(buildForkComparison(a, {...a, dataset_sha256: "b".repeat(64)}).sameDataset).toBe(false);
  expect(buildForkComparison(a, {...a, source_label: "renamed"}).sameDataset).toBe(true);
  expect(buildForkComparison(a, {...a, dataset_sha256: null}).sameDataset).toBeNull();
  expect(buildForkComparison(a, {...a}).sameEval).toBeNull();
  expect(buildForkComparison(a, MILESTONES[1]).sameEval).toBeNull();
});

it("requires a fresh confirmation after changing the training checkpoint", async () => {
  const resume = vi.fn().mockResolvedValue({ok:true, draftId:"ckpt-m2", message:"Step 3"});
  render(<ForkHistoryDrawer open onClose={vi.fn()} onSetup={vi.fn()} milestones={MILESTONES} onContinue={resume} />);
  expect(screen.getByRole("dialog")).toHaveAttribute("data-fullscreen", "true");
  fireEvent.click(screen.getByRole("button", {name:"Resume training"}));
  fireEvent.click(screen.getByRole("button", {name:/M10/}));
  expect(resume).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", {name:"Resume training"}));
  fireEvent.click(screen.getByRole("button", {name:"Confirm local training"}));
  await waitFor(() => expect(screen.getByText("Step 3")).toBeTruthy());
  expect(resume).toHaveBeenCalledWith(MILESTONES[1]);
});
