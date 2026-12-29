import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  MergeStackPanel,
  evaluateExportGateClient,
  type MergeStackPreviewJson,
  type MergeStackStepModel,
  type StackSnapshotSummary,
} from "./studio/MergeStackPanel";
import type { ForgeImpactVerdictId } from "./studio/mergeStackCopy";

const SAMPLE_STEPS: MergeStackStepModel[] = [
  {
    step_id: "step-1-tsv",
    method: "tsv_m",
    enabled: true,
    target_tensors: ["model.layers.0.self_attn.q_proj.weight"],
    alpha: 0.8,
    scale: 1.0,
    k_per_task: 2,
    density: 0.5,
    drop_rate: 0.3,
    seed: 0,
    keep_ratio: 0.8,
    target_rank: null,
  },
  {
    step_id: "step-2-laser",
    method: "laser",
    enabled: true,
    target_tensors: [],
    alpha: 1.0,
    scale: 1.0,
    k_per_task: null,
    density: 0.5,
    drop_rate: 0.3,
    seed: 0,
    keep_ratio: 0.75,
    target_rank: 4,
  },
];

const SAMPLE_PREVIEW: MergeStackPreviewJson = {
  schema: "dataforge.merge_stack.v1",
  family: "llm",
  before_digest: "111111111111aaaa",
  after_digest: "222222222222bbbb",
  has_policy_blocks: true,
  cumulative_diffs: [
    {
      tensor_name: "model.layers.0.self_attn.q_proj.weight",
      before_frobenius_norm: 1.85,
      after_frobenius_norm: 1.72,
      delta_frobenius_norm: 0.21,
      relative_change: 0.113,
      effective_rank_before: 3.4,
      effective_rank_after: 2.9,
      max_abs_diff: 0.0825,
    },
  ],
  blocked_tensors: [
    {
      allowed: false,
      tensor_name: "lm_head.weight",
      model_family: "llm",
      operation: "merge",
      matched_rule: "lm_head",
      reason: "Protected tensor blocked fail-closed",
    },
  ],
};

const SAMPLE_SNAPSHOTS: StackSnapshotSummary[] = [
  {
    snapshot_id: "snap-111111111111-abcd",
    stack_id: "demo-stack",
    created_at: "2026-12-29T03:00:00Z",
    actor: "alice",
    content_digest: "11111111111122223333444455556666",
    tensor_names: ["model.layers.0.self_attn.q_proj.weight"],
  },
];

describe("DF-116 MergeStackPanel", () => {
  afterEach(() => {
    cleanup();
  });

  it("renders EN and VI copy cleanly via copy module", () => {
    const { rerender } = render(
      <MergeStackPanel locale="en" stackId="demo-stack" steps={SAMPLE_STEPS} preview={SAMPLE_PREVIEW} />,
    );
    expect(screen.getByText("Weight Surgery & Merge Stack")).toBeInTheDocument();
    expect(screen.getByText("Preview Diff (Norm / Rank)")).toBeInTheDocument();
    expect(screen.getByText("Fail-Closed Policy Blocks")).toBeInTheDocument();

    rerender(
      <MergeStackPanel locale="vi" stackId="demo-stack" steps={SAMPLE_STEPS} preview={SAMPLE_PREVIEW} />,
    );
    expect(screen.getByText("Phẫu Thuật Trọng Số & Merge Stack")).toBeInTheDocument();
    expect(screen.getByText("Tensor bị chặn theo chính sách Fail-Closed")).toBeInTheDocument();
    expect(screen.getByText("Snapshot Hoàn Tác")).toBeInTheDocument();
  });

  it("supports adding, toggling, reordering, editing parameters, and removing steps", () => {
    function Harness() {
      const [steps, setSteps] = useState<MergeStackStepModel[]>(SAMPLE_STEPS);
      return (
        <MergeStackPanel
          locale="en"
          stackId="demo-stack"
          steps={steps}
          onStepsChange={setSteps}
        />
      );
    }
    render(<Harness />);

    // Add TIES step
    fireEvent.change(screen.getByTestId("merge-stack-add-method"), { target: { value: "ties" } });
    fireEvent.click(screen.getByTestId("merge-stack-add-step"));
    expect(screen.getByTestId("merge-stack-step-step-3-ties")).toBeInTheDocument();

    // Edit alpha on step 1
    const step1 = screen.getByTestId("merge-stack-step-step-1-tsv");
    const alphaInput = within(step1).getByLabelText("Alpha") as HTMLInputElement;
    fireEvent.change(alphaInput, { target: { value: "0.45" } });
    expect(alphaInput.value).toBe("0.45");

    // Toggle step 1 disabled
    const toggleBtn = screen.getByTestId("merge-stack-toggle-step-1-tsv");
    fireEvent.click(toggleBtn);
    expect(toggleBtn).toHaveAttribute("aria-pressed", "false");

    // Reorder step 2 up
    fireEvent.click(screen.getByTestId("merge-stack-up-step-2-laser"));
    const firstStep = screen.getAllByTestId(/^merge-stack-step-/)[0];
    expect(firstStep).toHaveAttribute("data-testid", "merge-stack-step-step-2-laser");

    // Remove step 3
    fireEvent.click(screen.getByTestId("merge-stack-remove-step-3-ties"));
    expect(screen.queryByTestId("merge-stack-step-step-3-ties")).not.toBeInTheDocument();
  });

  it("displays diff table inside overflowX auto container and shows policy-blocked badges", () => {
    render(
      <MergeStackPanel
        locale="en"
        stackId="demo-stack"
        steps={SAMPLE_STEPS}
        preview={SAMPLE_PREVIEW}
      />,
    );
    const scrollBox = screen.getByTestId("merge-stack-diff-scroll");
    expect(scrollBox.style.overflowX).toBe("auto");
    expect(screen.getByTestId("policy-blocked-badge-lm_head.weight")).toHaveTextContent("Blocked: lm_head.weight");
    expect(screen.getByText("1.850")).toBeInTheDocument();
    expect(screen.getByText("1.720")).toBeInTheDocument();
    expect(screen.getByText("11.3%")).toBeInTheDocument();
    expect(screen.getByText("3.40")).toBeInTheDocument();
    expect(screen.getByText("2.90")).toBeInTheDocument();
  });

  it.each<[ForgeImpactVerdictId, string, string | null, boolean, string]>([
    ["PASS", "digest-a", "digest-a", true, "EXPORT_ALLOWED"],
    ["PASS", "digest-a", "digest-b", false, "DIGEST_MISMATCH"],
    ["PASS", "digest-a", null, false, "EVALUATED_DIGEST_MISSING"],
    ["PASS", "", "", false, "CURRENT_DIGEST_MISSING"],
    ["FAIL", "digest-a", "digest-a", false, "IMPACT_FAIL"],
    ["STALE", "digest-a", "digest-a", false, "IMPACT_STALE"],
    ["INCONCLUSIVE", "digest-a", "digest-a", false, "IMPACT_INCONCLUSIVE"],
    ["MISSING", "digest-a", "digest-a", false, "IMPACT_MISSING"],
  ])(
    "gates GGUF export fail-closed for %s (%s vs %s)",
    (verdict, current, evaluated, allowed, reasonCode) => {
      expect(evaluateExportGateClient(verdict, current, evaluated)).toEqual({ allowed, reasonCode });
      const onExport = vi.fn();
      render(
        <MergeStackPanel
          locale="en"
          stackId="demo-stack"
          impactVerdict={verdict}
          currentDigest={current}
          evaluatedDigest={evaluated}
          onExportGguf={onExport}
        />,
      );
      const exportBtn = screen.getByTestId("merge-stack-export-gguf");
      if (allowed) {
        expect(exportBtn).toBeEnabled();
        fireEvent.click(exportBtn);
        expect(onExport).toHaveBeenCalledWith("demo-stack", current);
      } else {
        expect(exportBtn).toBeDisabled();
        fireEvent.click(exportBtn);
        expect(onExport).not.toHaveBeenCalled();
      }
    },
  );

  it("shows snapshot short hash and requires confirmation before reverting", () => {
    const onUndo = vi.fn();
    render(
      <MergeStackPanel
        locale="en"
        stackId="demo-stack"
        snapshots={SAMPLE_SNAPSHOTS}
        onUndoSnapshot={onUndo}
      />,
    );
    const snapId = SAMPLE_SNAPSHOTS[0].snapshot_id;
    expect(screen.getByTestId(`merge-stack-snapshot-${snapId}`)).toHaveTextContent("111111111111…");

    // Click Undo -> opens confirmation (callback not yet called)
    fireEvent.click(screen.getByTestId(`merge-stack-undo-btn-${snapId}`));
    expect(onUndo).not.toHaveBeenCalled();

    // Cancel closes confirmation
    fireEvent.click(screen.getByTestId(`merge-stack-cancel-undo-${snapId}`));
    expect(onUndo).not.toHaveBeenCalled();

    // Open again and confirm
    fireEvent.click(screen.getByTestId(`merge-stack-undo-btn-${snapId}`));
    fireEvent.click(screen.getByTestId(`merge-stack-confirm-undo-${snapId}`));
    expect(onUndo).toHaveBeenCalledWith(snapId);
  });
});
