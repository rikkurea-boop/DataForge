import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { isActiveStudioStatus } from "./runStatus";
import { WeightInspectorSection } from "./WeightVectorInspector";

const invoke = vi.hoisted(() => vi.fn());
vi.mock("@tauri-apps/api/core", () => ({ invoke }));
afterEach(() => { cleanup(); invoke.mockReset(); });

async function inspect(warnings?: object[], onApplied = vi.fn()) {
  invoke.mockResolvedValueOnce({
    checkpoint_dir: "/model", source_path: "/model", shard_count: 1, shards: [],
    total_tensors: 3, total_params: 100, total_bytes: 200, estimated_peak_ram_bytes: 100,
    layer_indices: [2, 4], layer_count: 2, hidden_sizes: [16], dtype_counts: { F16: 3 },
    targetable_submodules: ["self_attn.o_proj", "mlp.down_proj", "self_attn.q_proj"],
    super_weight_warnings: warnings,
  });
  render(<WeightInspectorSection runs={[]} selectedAdapterRunId="" droppedWeightPath="/model"
    onOverviewChanged={onApplied} />);
  fireEvent.click(screen.getByText("Inspect Weights"));
  fireEvent.click(await screen.findByText("Weight Surgery Workbench"));
}

const change = (label: RegExp, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
const payload = () => JSON.parse((screen.getByLabelText(/weights_stream_bake/) as HTMLTextAreaElement).value);

it("displays reported outliers without claiming protection", async () => {
  await inspect([{ name: "mlp.down_proj", value: 110, z_score: 12 }]);
  const banner = screen.getByRole("alert").textContent;
  expect(banner).toContain("Super-Weight Guard");
  expect(banner).toContain("No automatic protection");
  expect(banner).toContain("mlp.down_proj");
});

it("requests X-Ray only on demand", async () => {
  await inspect();
  expect(invoke).toHaveBeenCalledTimes(1);
  invoke.mockResolvedValueOnce({ super_weight_warnings: ["down_proj channel 7"] });
  fireEvent.click(screen.getByText("Scan with X-Ray"));
  await screen.findByText("down_proj channel 7");
  expect(invoke).toHaveBeenLastCalledWith("impact_xray", expect.objectContaining({ target: "/model" }));
});

it("omits defaults, rejects invalid indices and limits head surgery to o_proj", async () => {
  await inspect([]);
  change(/Vector ID/, "vec");
  expect(payload()).not.toHaveProperty("preserve_norm");
  expect(payload()).not.toHaveProperty("head_surgery");
  fireEvent.click(screen.getByLabelText("Preserve Row Norm"));
  change(/Protected Retrieval Heads/, "1, 4");
  change(/Total heads/, "4");
  expect(screen.queryByLabelText(/weights_stream_bake/)).toBeNull();
  change(/Protected Retrieval Heads/, "1, 3, 1");
  expect(payload()).toMatchObject({ preserve_norm: true, vector_id: "vec",
    head_surgery: { num_heads: 4, protected_heads: [1, 3] }, target_submodules: ["self_attn.o_proj"] });
  expect(screen.getByLabelText(/SAE Multi/)).toBeDisabled();
  invoke.mockResolvedValueOnce({ output_dir: "/out/guarded" });
  fireEvent.click(screen.getByRole("button", { name: "Apply ViewTuning edits" }));
  await screen.findByText(/Saved.*guarded/);
  expect(invoke).toHaveBeenLastCalledWith("studio_weights_stream_bake", expect.objectContaining({
    preserveNorm: true, vectorId: "vec", targetSubmodules: '["self_attn.o_proj"]',
    headSurgery: JSON.stringify({ num_heads: 4, protected_heads: [1, 3] }),
  }));
});

it("refreshes warnings when the same checkpoint is inspected again", async () => {
  await inspect([{ name: "old outlier" }]);
  const result = await invoke.mock.results[0].value;
  invoke.mockResolvedValueOnce({ ...result, super_weight_warnings: [] });
  fireEvent.click(screen.getByText("Inspect Weights"));
  await screen.findByText("No outliers reported");
  expect(screen.queryByText("old outlier")).toBeNull();
});

it("requires matching nonzero SAE directions and excludes the single vector", async () => {
  await inspect([]);
  change(/Vector ID/, "vec");
  fireEvent.click(screen.getByLabelText(/SAE Multi/));
  change(/equal-length/, "[[1],[0,1]]");
  expect(screen.queryByLabelText(/weights_stream_bake/)).toBeNull();
  change(/equal-length/, "[[1,0],[0,1]]");
  expect(payload().subspace_directions).toEqual([[1,0],[0,1]]);
  expect(payload()).not.toHaveProperty("vector_id");
  invoke.mockResolvedValueOnce({ output_dir: "/out/sae" });
  fireEvent.click(screen.getByRole("button", { name: "Apply ViewTuning edits" }));
  await screen.findByText(/Saved.*sae/);
  expect(invoke).toHaveBeenLastCalledWith("studio_weights_stream_bake", expect.objectContaining({
    subspaceDirections: "[[1,0],[0,1]]", preserveNorm: false,
  }));
  expect(invoke.mock.calls.at(-1)?.[1]).not.toHaveProperty("vectorId");
});

it("offers four merge methods and updates GGUF and MLX rules for the selection", async () => {
  await inspect([]);
  const merge = screen.getByLabelText(/LoRA Spectral Merge/) as HTMLSelectElement;
  expect(Array.from(merge.options, o => o.text)).toEqual(["Iso-C (ICML 2025)", "TSV-M (CVPR 2025)", "TIES", "DARE"]);
  change(/LoRA Spectral Merge/, "DARE");
  expect(merge.value).toBe("DARE");
  screen.getByText(/--tensor-type-file.*mixed_4_6/);
  fireEvent.click(screen.getByLabelText("self_attn.q_proj"));
  fireEvent.click(screen.getByLabelText("mlp.down_proj"));
  change(/^Layer$/, "4");
  const rules = screen.getByText(/Q6_K/).textContent;
  expect(rules).toContain(String.raw`^blk\.4\.attn_output\.weight$=Q8_0`);
  expect(rules).toContain(String.raw`^blk\.4\.attn_q\.weight$=Q6_K`);
  expect(rules).toContain("model.layers.4.self_attn.q_proj → 6 bits");
  expect(rules).not.toContain("ffn_down");
});

it("keeps interrupted training out of active polling", () => {
  expect(isActiveStudioStatus("running_training")).toBe(true);
  expect(isActiveStudioStatus("interrupted")).toBe(false);
});

it("shows all three steps and keeps unsupported guards out of desktop edits", async () => {
  await inspect([]);
  for (const step of ["Step 1: Choose Goal", "Step 2: View & Tune Visually", "Step 3 · Apply and check safeguards"]) {
    expect(screen.getByText(step)).toBeVisible();
  }
  const advanced = screen.getByText("Advanced options and API JSON").closest("details")!;
  expect(advanced.open).toBe(false);
  const apply = screen.getByRole("button", { name: "Apply ViewTuning edits" });
  expect(apply).toBeDisabled();
  change(/Vector ID/, "vec");
  fireEvent.click(screen.getByRole("button", { name: /Behavior Steering/ }));
  expect(payload()).toMatchObject({ preserve_norm: true, alpha: 1,
    target_submodules: ["self_attn.o_proj", "mlp.down_proj"] });
  expect(apply).toBeEnabled();
  fireEvent.click(screen.getByRole("button", { name: /Advanced Multi-Vector SAE/ }));
  expect(advanced.open).toBe(true);
  change(/equal-length/, "[[1,0],[0,1]]");
  expect(payload().subspace_directions).toHaveLength(2);
  expect(apply).toBeEnabled();
  fireEvent.click(screen.getByRole("button", { name: /Quant-Safe Guard/ }));
  expect(screen.getByText(/Q8_0.*MLX.*6 bits/s)).toBeVisible();
  expect(payload()).not.toHaveProperty("subspace_directions");
  expect(invoke).toHaveBeenCalledTimes(1);
});

it("sends the selected vector, alpha and output to desktop and refreshes on success", async () => {
  const refresh = vi.fn();
  await inspect([], refresh);
  const slider = screen.getByRole("slider", { name: "Alpha" });
  expect(slider).toHaveValue("1");
  change(/^Alpha$/, "1.35");
  change(/Vector ID/, " vec ");
  change(/Output Name/, " tuned ");
  expect(payload()).toMatchObject({ alpha: 1.35, output_name: "tuned" });
  invoke.mockResolvedValueOnce({ output_dir: "/out/tuned" });
  fireEvent.click(screen.getByRole("button", { name: "Apply ViewTuning edits" }));
  await screen.findByText(/Saved.*\/out\/tuned/);
  expect(invoke).toHaveBeenLastCalledWith("studio_weights_stream_bake", {
    sourcePath: "/model", preserveNorm: false, mode: "orthogonalize", vectorId: "vec", alpha: "1.35",
    outputName: "tuned", layerIndices: "[2]", targetSubmodules: '["self_attn.o_proj","mlp.down_proj"]',
  });
  expect(refresh).toHaveBeenCalledTimes(1);
});

it("applies layer scale without a vector and reports IPC failure", async () => {
  const refresh = vi.fn();
  await inspect([], refresh);
  fireEvent.click(screen.getByText("Advanced options and API JSON"));
  fireEvent.click(screen.getByLabelText(/Scale layer weights/));
  change(/^Layer scale$/, "0.85");
  expect(payload()).toMatchObject({ mode: "layer_scale", layer_scale: 0.85 });
  invoke.mockRejectedValueOnce(new Error("failed"));
  fireEvent.click(screen.getByRole("button", { name: "Apply ViewTuning edits" }));
  await screen.findByRole("alert");
  expect(invoke).toHaveBeenLastCalledWith("studio_weights_stream_bake", {
    sourcePath: "/model", preserveNorm: false, mode: "layer_scale", layerScale: "0.85",
    layerIndices: "[2]", targetSubmodules: '["self_attn.o_proj","mlp.down_proj"]',
  });
  expect(refresh).not.toHaveBeenCalled();
});
