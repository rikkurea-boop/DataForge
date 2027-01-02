import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { desktopIpc, type StudioOverview, type StudioRun, type EvalSuiteResult } from "./desktopIpc";
import { LanguageProvider } from "./i18n";
import { RunHistoryCell } from "./studio/RunHistoryCell";

afterEach(cleanup);
it("finds an older project run, checks evidence by ID and blocks a missing adapter", async () => {
  const runs = Array.from({ length: 21 }, (_, i) => ({
    run_id: "train-" + i, kind: "finetune", base_model: "model", status: "completed",
    execution_mode: "local", runtime_spec: "cpu", error: null,
    config_summary: { manifest_artifact_id: "source-" + i }, events: [],
    artifacts: { adapter_zip_path: "training.zip" }, unavailable_artifacts: ["adapter_zip_path"],
    created_at: "2026-01-01", updated_at: "2026-01-02",
  } as StudioRun));
  runs[20].status = "failed";
  vi.spyOn(desktopIpc, "studioRunsList").mockResolvedValue({ runs });
  const results = vi.spyOn(desktopIpc, "studioEvalResultsList").mockResolvedValue({
    results: ["train-20", "train-19"].map(run_id => ({
      run_id, eval_id: "eval-" + run_id, suite_name: "Validation",
    } as EvalSuiteResult)),
  });
  render(<LanguageProvider><RunHistoryCell projectName="Translation" overview={{
    runs: runs.slice(0, 20), counts: { runs: 21 },
  } as StudioOverview} hasActiveRun={false} manualRefresh={vi.fn()} busy={false}
    collapsedCells={[]} toggleStudioCell={vi.fn()} cancellingRunId={null}
    cancelActiveRun={vi.fn()} hideTelemetryOutputs /></LanguageProvider>);
  fireEvent.change(screen.getByRole("searchbox"), { target: { value: "source-20" } });
  await screen.findByText("train-20");
  expect(screen.getByRole("button", { name: "Auto-Repair" })).toBeTruthy();
  expect(screen.queryByRole("link")).toBeNull();
  fireEvent.click(screen.getByText("Data, settings and evaluations"));
  await screen.findByText("eval-train-20");
  expect(results).toHaveBeenCalledWith({ runId: "train-20" });
  expect(screen.queryByText("eval-train-19")).toBeNull();
});
