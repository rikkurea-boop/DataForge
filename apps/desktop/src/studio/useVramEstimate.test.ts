// @vitest-environment jsdom
import { createElement } from "react";
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { vramSessionFor, type StudioTrainingObjective, type VramEstimateResult } from "../desktopIpc";
import { ModelStudioPage } from "../StudioPages";
import { useVramEstimate } from "./useVramEstimate";

const { invoke } = vi.hoisted(() => ({ invoke: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke }));

afterEach(() => { cleanup(); invoke.mockReset(); });

const current = { id: "fixture", objective: true };

function setup() {
  return renderHook(
    ({ objective, enabled }: { objective: StudioTrainingObjective; enabled: boolean }) =>
      useVramEstimate({
        objective, baseModel: "acme/Qwen-7B", targetFamily: "text_causal",
        pro_config: { quantization_mode: "4bit", gradient_checkpointing: "standard" },
      }, enabled, current),
    { initialProps: { objective: "sft" as StudioTrainingObjective, enabled: true } },
  );
}

function estimate(min: number): VramEstimateResult {
  return {
    min_gb: min, max_gb: min + 1, status: "fits", available_vram_gb: 24,
    known_model_params_b: 7, warnings: [], assumptions: [],
  };
}

describe("Desktop VRAM objective", () => {
  it("keeps the same Studio workspace safe across ready changes and recalculates the selected objective", async () => {
    invoke.mockImplementation(async (command: string, payload?: { objective: StudioTrainingObjective }) => {
      if (command === "studio_overview") return {
        colab: { client_id: "", default_spec: "gpu_t4", execution_mode: "notebook_fallback", connected: false },
        base_models: [], datasets: [], vectors: [], runs: [], counts: {},
      };
      if (command === "studio_colab_specs") return { specs: [] };
      if (command === "studio_pairs_list") return { pairs: [] };
      if (command === "studio_estimate_vram") return estimate(payload?.objective === "dpo" ? 9 : 5);
      return {};
    });
    const page = (ready: boolean) => createElement(ModelStudioPage, { ready, vramSession: current });
    const { rerender } = render(page(false));
    rerender(page(true));
    fireEvent.change(screen.getByRole("combobox", { name: "Open-weight base model" }), { target: { value: "__custom__" } });
    fireEvent.change(screen.getByRole("textbox", { name: "Open-weight base model" }), { target: { value: "Qwen/Qwen2.5-3B-Instruct" } });
    fireEvent.click(screen.getByRole("button", { name: "Advanced (Pro)" }));
    fireEvent.change(screen.getByRole("combobox", { name: "Quantization mode" }), { target: { value: "4bit" } });
    fireEvent.change(screen.getByRole("combobox", { name: "Gradient checkpointing" }), { target: { value: "standard" } });
    fireEvent.click(screen.getByRole("button", { name: "Estimate VRAM" }));
    await screen.findAllByText(/5–6 GiB/);
    fireEvent.change(screen.getByRole("combobox", { name: "Training objective" }), { target: { value: "dpo" } });
    await screen.findAllByText(/9–10 GiB/);
    expect(invoke.mock.calls.filter(([name]) => name === "studio_estimate_vram")
      .map(([, args]) => args.objective)).toEqual(["sft", "dpo"]);
    rerender(page(false));
    expect(screen.queryByText(/9–10 GiB/)).toBeNull();
  });

  it("keeps the initial estimate manual, then refreshes DPO, ORPO and SFT automatically", async () => {
    const { result, rerender } = setup();
    expect(invoke).not.toHaveBeenCalled();
    invoke.mockResolvedValueOnce(estimate(5));
    await act(() => result.current.estimateVram());
    expect(result.current.estimate?.min_gb).toBe(5);
    for (const [objective, min] of [["dpo", 9], ["orpo", 7], ["sft", 5]] as const) {
      invoke.mockResolvedValueOnce(estimate(min));
      rerender({ objective, enabled: true });
      await waitFor(() => expect(result.current.estimate?.min_gb).toBe(min));
    }
    expect(invoke.mock.calls).toEqual(["sft", "dpo", "orpo", "sft"].map((objective) => [
      "studio_estimate_vram", {
        baseModel: "acme/Qwen-7B", targetFamily: "text_causal", objective,
        proConfig: { quantization_mode: "4bit", gradient_checkpointing: "standard" },
      },
    ]));
  });

  it("hides stale numbers and ignores older responses, including a return to the same objective", async () => {
    let oldSft!: (value: VramEstimateResult) => void;
    let oldDpo!: (value: VramEstimateResult) => void;
    const { result, rerender } = setup();
    invoke.mockResolvedValueOnce(estimate(5));
    await act(() => result.current.estimateVram());
    invoke.mockImplementationOnce(() => new Promise((resolve) => { oldDpo = resolve; }));
    rerender({ objective: "dpo", enabled: true });
    expect(result.current.estimate).toBeUndefined();
    invoke.mockImplementationOnce(() => new Promise((resolve) => { oldSft = resolve; }));
    rerender({ objective: "sft", enabled: true });
    invoke.mockResolvedValueOnce(estimate(7)).mockResolvedValueOnce(estimate(6));
    rerender({ objective: "orpo", enabled: true });
    rerender({ objective: "sft", enabled: true });
    await waitFor(() => expect(result.current.estimate?.min_gb).toBe(6));
    await act(async () => { oldDpo(estimate(9)); oldSft(estimate(4)); });
    expect(result.current.estimate?.min_gb).toBe(6);
    expect(result.current.estimatingVram).toBe(false);
  });

  it("waits for valid input and clears pending state after a failed refresh", async () => {
    const { result, rerender } = setup();
    rerender({ objective: "orpo", enabled: false });
    expect(invoke).not.toHaveBeenCalled();
    invoke.mockRejectedValueOnce(new Error("offline"));
    rerender({ objective: "orpo", enabled: true });
    await waitFor(() => expect(result.current.estimatingVram).toBe(false));
    expect(invoke).toHaveBeenCalledTimes(1);
    expect(result.current.estimate).toBeUndefined();
    invoke.mockResolvedValueOnce(estimate(7));
    await act(() => result.current.estimateVram());
    expect(result.current.estimate?.min_gb).toBe(7);
  });
});

const health = { state: "healthy", dataforgeVersion: "1.0.0", vramSession: "child-1" } as const;

describe("VRAM compatibility", () => {
  it("requires a healthy host + named child + literal true, not protocol or version", () => {
    expect(vramSessionFor(undefined)).toBeUndefined();
    expect(vramSessionFor({ ...health, state: "offline" as "healthy", vramObjective: true })).toBeUndefined();
    expect(vramSessionFor({ ...health, dataforgeVersion: "  ", vramObjective: true })).toBeUndefined();
    expect(vramSessionFor({ ...health, vramSession: undefined, vramObjective: true })?.objective).toBe(false);
    expect(vramSessionFor({ ...health, vramObjective: true })?.objective).toBe(true);
    for (const flag of [undefined, null, false, 1, "true", [], {}]) {
      expect(vramSessionFor({ ...health, dataforgeVersion: "9.9.9", vramObjective: flag })?.objective).toBe(false);
    }
  });

  it("does not send a request without verified health; legacy SFT is the only allowed omission", async () => {
    const { result, rerender } = renderHook(
      ({ connected, objective }: { connected: boolean; objective: StudioTrainingObjective }) =>
        useVramEstimate({ baseModel: "model", objective, targetFamily: "text_causal" }, true,
          connected ? vramSessionFor({ ...health, vramSession: undefined }) : undefined),
      { initialProps: { connected: false, objective: "sft" as StudioTrainingObjective } },
    );
    await act(() => result.current.estimateVram());
    expect(invoke).not.toHaveBeenCalled();
    rerender({ connected: true, objective: "sft" });
    invoke.mockResolvedValueOnce(estimate(5));
    await act(() => result.current.estimateVram());
    expect(result.current.estimate?.min_gb).toBe(5);
    for (const objective of ["dpo", "orpo"] as const) {
      rerender({ connected: true, objective });
      expect(result.current.canEstimate).toBe(false);
      expect(result.current.estimate).toBeUndefined();
      await act(() => result.current.estimateVram());
    }
    expect(invoke.mock.calls).toEqual([["studio_estimate_vram", { baseModel: "model", targetFamily: "text_causal" }]]);
  });

  it("drops results and late replies across reconnects, capability loss, or a new child", async () => {
    const { result, rerender } = renderHook(({ id, supports }: { id: string; supports: boolean }) =>
      useVramEstimate({ baseModel: "model", objective: "dpo", targetFamily: "text_causal" }, true,
        id ? { id, objective: supports } : undefined),
      { initialProps: { id: "one", supports: true } });
    invoke.mockResolvedValueOnce(estimate(5));
    await act(() => result.current.estimateVram());
    expect(result.current.estimate?.min_gb).toBe(5);
    rerender({ id: "two", supports: true });
    expect(result.current.estimate).toBeUndefined();
    let resolveLate!: (value: VramEstimateResult) => void;
    const late = new Promise<VramEstimateResult>((resolve) => { resolveLate = resolve; });
    invoke.mockReturnValueOnce(late);
    act(() => { void result.current.estimateVram(); });
    rerender({ id: "", supports: false });
    expect(result.current.canEstimate).toBe(false);
    expect(result.current.estimatingVram).toBe(false);
    rerender({ id: "three", supports: true });
    await act(async () => { resolveLate(estimate(11)); await late; });
    expect(result.current.estimate).toBeUndefined();
    invoke.mockResolvedValueOnce(estimate(7));
    await act(() => result.current.estimateVram());
    rerender({ id: "three", supports: false });
    expect(result.current.estimate).toBeUndefined();
    expect(result.current.canEstimate).toBe(false);
    expect(invoke).toHaveBeenCalledTimes(3);
  });

  it.each(["text_mlx", "text_seq2seq"] as const)("limits %s to SFT even with a compatible child", async (targetFamily) => {
    const { result, rerender } = renderHook(
      ({ objective }: { objective: StudioTrainingObjective }) =>
        useVramEstimate({ baseModel: "model", objective, targetFamily }, true, current),
      { initialProps: { objective: "sft" as StudioTrainingObjective } },
    );
    invoke.mockResolvedValueOnce(estimate(4));
    await act(() => result.current.estimateVram());
    for (const objective of ["dpo", "orpo"] as const) {
      rerender({ objective });
      expect(result.current.canEstimate).toBe(false);
      await act(() => result.current.estimateVram());
      expect(result.current.estimate).toBeUndefined();
    }
    expect(invoke.mock.calls).toEqual([["studio_estimate_vram", { baseModel: "model", targetFamily, objective: "sft" }]]);
  });
});
