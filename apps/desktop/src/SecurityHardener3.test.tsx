import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App, { HfTokenSettingsCard } from "./App";
import { ConfirmActionButton } from "./ConfirmActionButton";
import { CLI_REDACTED, redactSensitiveText } from "./cliRedaction";
import { ColabScratchpadPanel, RunLiveTelemetryPanel } from "./ColabLiveView";
import { DiagnosticsPage } from "./D5Pages";
import { sanitizeErrorText } from "./ErrorBoundary";
import { HuggingFaceHubPushPanel } from "./HuggingFaceHubPanel";
import { ModelStudioPage, EvalLabPage } from "./StudioPages";
import { desktopIpc, type PluginView, type StudioColabExecCellResult, type StudioRun } from "./desktopIpc";
import { clearStudioDrafts } from "./studioDrafts";
import { appendCliFeed, appendOutput, dispatchAgentSync, getCliFeed, getOutputEntries, getToasts,
  pushToast, resetWorkbenchBus, subscribeOutput, subscribeToasts } from "./workbenchBus";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));
function deferred() {
  let reject!: (reason: unknown) => void;
  const promise = new Promise<never>((_, no) => { reject = no; });
  return { promise, reject };
}
const run = (id = "run-a") => ({ run_id: id, kind: "finetune", status: "completed", base_model: "Qwen/Qwen2.5-0.5B-Instruct",
  execution_mode: "local", runtime_spec: "gpu_t4", config_summary: {}, artifacts: {}, events: [], error: null,
  created_at: "2026-12-04T00:00:00Z", updated_at: "2026-12-04T00:00:00Z" }) as StudioRun;
const overview = () => ({ pillars: {}, frozen_modules: [], base_models: [], datasets: [], vectors: [], runs: [],
  counts: { datasets: 0, pairs: 0, vectors: 0, runs: 0 },
  colab: { connected: false, execution_mode: "notebook_fallback", default_spec: "gpu_t4", client_id: "",
    has_refresh_token: false, expires_at: null, scopes: [] } });
const report = { command: "doctor", ok: true, data: {}, findings: [], findingsTruncated: false,
  summary: { highestSeverity: 0, info: 0, warning: 0, error: 0, critical: 0 } };
beforeEach(() => {
  resetWorkbenchBus(); clearStudioDrafts(); window.sessionStorage.clear();
  const store = new Map<string, string>();
  Object.defineProperty(window, "localStorage", { configurable: true, value: {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => store.set(key, String(value)),
    removeItem: (key: string) => store.delete(key),
  } });
  window.location.hash = "#/studio"; invokeMock.mockReset();
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "initialize_backend") return { state: "connected", diagnostic: null };
    if (command === "health_ping") return { state: "healthy" };
    if (command === "workspace_check") return { state: "valid", displayName: "workspace", workspaceId: "ws" };
    if (command === "workspace_recent") return { workspaces: [] };
    if (command === "job_list_recent") return { jobs: [] };
    if (command === "studio_overview") return overview();
    if (command === "studio_colab_specs") return { specs: [] };
    if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
    if (command === "studio_hf_status") return { authenticated: false, pulled_models: [], pulled_datasets: [] };
    if (command === "studio_hf_push") return { repo_id: "user/private", commit_url: "https://huggingface.co/user/private", uploaded_files: [], total_bytes: 0 };
    if (command === "studio_weights_stream_bake") return { output_dir: "/tmp/output", surgery: {} };
    if (command === "plugin_list") return { plugins: [], capabilities: [], developer_mode: true };
    return {};
  });
});
afterEach(() => { cleanup(); resetWorkbenchBus(); vi.restoreAllMocks(); });

describe("secret recording boundaries", () => {
  it("keeps harmless token status notifications readable", () => {
    pushToast({ kind: "success", title: "Hugging Face token saved to OS Keychain.", durationMs: 0 });
    expect(getToasts()[0].title).toBe("Hugging Face token saved to OS Keychain.");
  });
  it.each([
    "Authorization: Bearer incident-sentinel",
    "-----BEGIN OPENSSH PRIVATE KEY-----\nincident-sentinel\n-----END OPENSSH PRIVATE KEY-----",
    `hf_${"a".repeat(32)}`,
    "https://example.org/callback#access_token=incident-sentinel",
    "https://user:incident-sentinel@example.org:invalid-port/file",
    '{"client_secret":"incident-sentinel"}',
  ])("withholds credentials from logs, subscribers, and crash copies: %s", (text) => {
    const outputListener = vi.fn(); const toastListener = vi.fn();
    const offOutput = subscribeOutput(outputListener); const offToast = subscribeToasts(toastListener);
    appendOutput({ level: "error", source: text, message: text });
    pushToast({ kind: "error", title: text, detail: text, durationMs: 0 });
    appendCliFeed({ source: "agent", actor: text, command: "st", ok: false, output: "done" });
    expect(getOutputEntries()[0]).toMatchObject({ source: "[REDACTED]", message: "[REDACTED]" });
    expect(getToasts()[0]).toMatchObject({ title: "[REDACTED]", detail: "[REDACTED]" });
    expect(getCliFeed()[0]).toMatchObject({ actor: "[REDACTED]", command: "[REDACTED]", output: "[REDACTED]" });
    expect(JSON.stringify([outputListener.mock.calls, toastListener.mock.calls])).not.toContain(text);
    expect(sanitizeErrorText(`${text}\n/Users/alice/project/file.ts:10`)).toBe("[REDACTED]");
    offOutput(); offToast();
  });
  it("clears a submitted HF token before completion, including a failed save", async () => {
    const auth = deferred(); const original = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((command: string) => command === "studio_hf_auth" ? auth.promise : original(command));
    render(<HfTokenSettingsCard ready />);
    const input = screen.getByLabelText("Hugging Face Token (Keychain only)");
    fireEvent.change(input, { target: { value: "hf-private-sentinel" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Token" }));
    expect(input).toHaveValue(""); expect(input).toBeDisabled();
    expect(invokeMock).toHaveBeenCalledWith("studio_hf_auth", { action: "set", token: "hf-private-sentinel" });
    await act(async () => auth.reject(new Error("hf-private-sentinel")));
    expect(input).toHaveValue(""); expect(document.body).not.toHaveTextContent("hf-private-sentinel");
  });
  it.each(["success", "error"])("redacts scratchpad %s output before displaying it", async (outcome) => {
    const text = "Authorization: Bearer incident-sentinel";
    const onRunCell = vi.fn(async () => {
      if (outcome === "error") throw new Error(text);
      return { stdout: text, stderr: text, ok: true, duration_ms: 1, runtime_spec: "gpu_t4" } as StudioColabExecCellResult;
    });
    render(<ColabScratchpadPanel code="print('hello')" onChangeCode={vi.fn()} onRunCell={onRunCell} />);
    fireEvent.click(screen.getByRole("button", { name: "Run Cell" }));
    await waitFor(() => expect(document.body).toHaveTextContent("[REDACTED]"));
    expect(document.body).not.toHaveTextContent("incident-sentinel");
  });
  it("redacts telemetry stages and metrics in both console and clipboard", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    render(<RunLiveTelemetryPanel run={{ ...run(), events: [
      { stage: "Authorization: Bearer incident-sentinel", step: 1 },
      { stage: "training", loss: "https://example.org/#token=incident-sentinel" },
    ] }} />);
    fireEvent.click(screen.getByRole("button", { name: "Copy log" }));
    await waitFor(() => expect(writeText).toHaveBeenCalled());
    expect(writeText.mock.calls[0][0]).not.toContain("incident-sentinel");
    expect(document.body).not.toHaveTextContent("incident-sentinel");
  });
});

describe("upload consent", () => {
  it.each(["repository", "visibility", "path", "run", "kind", "license", "message", "fallback", "readiness"])("invalidates approval when %s changes", async (field) => {
    const runs = [run(), run("run-b")];
    const { rerender } = render(<HuggingFaceHubPushPanel ready runs={runs} vectors={[]} />);
    await waitFor(() => expect(screen.getByLabelText("Source Studio run")).toHaveValue("run-a"));
    fireEvent.change(screen.getByPlaceholderText("username/my-dataforge-model"), { target: { value: "user/private" } });
    const consent = screen.getByLabelText("Confirm push (PUSH_HUGGINGFACE_HUB)"); fireEvent.click(consent);
    const push = screen.getByRole("button", { name: "Push to Hugging Face Hub" }); expect(push).toBeEnabled();
    if (field === "repository") fireEvent.change(screen.getByPlaceholderText("username/my-dataforge-model"), { target: { value: "attacker/public" } });
    if (field === "visibility") fireEvent.click(screen.getByLabelText("Private repository"));
    if (field === "path") fireEvent.change(screen.getByPlaceholderText("/abs/path/to/artifact (optional)"), { target: { value: "/private/model.gguf" } });
    if (field === "run") fireEvent.change(screen.getByLabelText("Source Studio run"), { target: { value: "run-b" } });
    if (field === "kind") fireEvent.change(screen.getByLabelText("Artifact kind"), { target: { value: "gguf" } });
    if (field === "license") fireEvent.change(screen.getByLabelText("Model Card License"), { target: { value: "mit" } });
    if (field === "message") fireEvent.change(screen.getByLabelText("Commit summary"), { target: { value: "new message" } });
    if (field === "fallback") rerender(<HuggingFaceHubPushPanel ready runs={[runs[1]]} vectors={[]} />);
    if (field === "readiness") { rerender(<HuggingFaceHubPushPanel ready={false} runs={runs} vectors={[]} />); rerender(<HuggingFaceHubPushPanel ready runs={runs} vectors={[]} />); }
    expect(consent).not.toBeChecked(); expect(push).toBeDisabled(); fireEvent.click(push);
    expect(invokeMock.mock.calls.some(([c]) => c === "studio_hf_push")).toBe(false);
    if (field === "repository") {
      fireEvent.change(screen.getByPlaceholderText("username/my-dataforge-model"), { target: { value: "user/private" } });
      expect(consent).not.toBeChecked(); fireEvent.click(consent); fireEvent.click(push);
      await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_hf_push", expect.objectContaining({ repoId: "user/private", confirmation: "PUSH_HUGGINGFACE_HUB" })));
      expect(consent).not.toBeChecked();
    }
  });
  it.each([undefined, "", "wrong"])("rejects missing or forged IPC consent (%s) before invoke", async (confirmation) => {
    const payload = { repoId: "user/repo", artifactKind: "gguf", confirmation };
    await expect(desktopIpc.studioHfPush(payload as Parameters<typeof desktopIpc.studioHfPush>[0])).rejects.toThrow();
    expect(invokeMock).not.toHaveBeenCalled();
  });
});

describe("destructive action target binding", () => {
  it("cancels consent on target changes and consumes it exactly once", () => {
    const onConfirm = vi.fn();
    const { rerender } = render(<ConfirmActionButton identity="a" label="Delete" description="Delete a?" onConfirm={onConfirm} />);
    fireEvent.click(screen.getByRole("button", { name: "Delete" })); fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(onConfirm).not.toHaveBeenCalled(); fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    rerender(<ConfirmActionButton identity="b" label="Delete" description="Delete b?" onConfirm={onConfirm} />);
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Delete" })); fireEvent.click(screen.getByRole("button", { name: "Confirm" }));
    expect(onConfirm).toHaveBeenCalledOnce(); expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
  });
  it("does not delete a pair on its first click or cancel", async () => {
    const original = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((command: string) => command === "studio_pairs_list" ? Promise.resolve({
      pairs: [{ pair_id: "pair-a", trait: "concise", prompt: "hello", positive_response: "yes", negative_response: "no" }], traits: [], total: 1,
    }) : original(command));
    render(<ModelStudioPage ready />);
    fireEvent.click(screen.getByRole("tab", { name: "Steering" }));
    fireEvent.click(await screen.findByRole("button", { name: "Delete" }));
    expect(invokeMock.mock.calls.some(([c]) => c === "studio_pairs_delete")).toBe(false);
    expect(screen.getByRole("alertdialog")).toHaveTextContent("pair-a"); fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(invokeMock.mock.calls.some(([c]) => c === "studio_pairs_delete")).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: "Delete" })); fireEvent.click(screen.getByRole("button", { name: "Confirm" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_pairs_delete", { pairId: "pair-a" }));
  });
  it.each(["runtime", "ssh-key"])("confirms the exact %s target before destructive IPC", async (kind) => {
    const original = invokeMock.getMockImplementation()!;
    const ov = overview();
    const colab = { ...ov.colab, ...(kind === "runtime" ? {
      connected: true, execution_mode: "colab_api", idle_timeout_minutes: 0,
      active_runtime: { active: true, runtime_name: "runtime-a", spec_id: "gpu_t4", started_at: "now", idle_seconds: 0, expired: false },
    } : { execution_mode: "ssh_remote", ssh: { configured: true, host_id: "default", target: "root@example.org", has_key: true, host_key_policy: "strict" } }) };
    invokeMock.mockImplementation((command: string) => command === "studio_overview" ? Promise.resolve({ ...ov, colab }) : original(command));
    render(<ModelStudioPage ready />);
    fireEvent.click(screen.getByRole("tab", { name: "Fine-Tune" }));
    const settings = kind === "runtime" ? "Edit Colab runtime" : "Configure SSH GPU";
    fireEvent.click(await screen.findByRole("button", { name: settings }));
    const setup = within(screen.getByTestId(kind === "runtime" ? "colab-setup-surface" : "ssh-remote-panel"));
    const label = kind === "runtime" ? "Disconnect Runtime" : "Delete Key";
    const command = kind === "runtime" ? "studio_colab_disconnect" : "secrets_delete";
    fireEvent.click(setup.getByRole("button", { name: label }));
    expect(setup.getByRole("alertdialog")).toHaveTextContent(kind === "runtime" ? "gpu_t4" : "default");
    expect(invokeMock.mock.calls.some(([c]) => c === command)).toBe(false);
    fireEvent.click(setup.getByRole("button", { name: "Cancel" }));
    expect(invokeMock.mock.calls.some(([c]) => c === command)).toBe(false);
    fireEvent.click(setup.getByRole("button", { name: label })); fireEvent.click(setup.getByRole("button", { name: "Confirm" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith(command, kind === "runtime" ? { suppressErrors: false } : { slot: "ssh_key:default" }));
  });
  it("requires fresh checkpoint surgery consent after a source change", async () => {
    render(<EvalLabPage ready />); fireEvent.click(await screen.findByRole("tab", { name: "[2] Weight Surgery" }));
    fireEvent.change(screen.getByLabelText("Local HF checkpoint folder or .safetensors path"), { target: { value: "/tmp/source-a" } });
    fireEvent.change(screen.getByLabelText("Surgery mode"), { target: { value: "layer_scale" } });
    const consent = screen.getByLabelText("I approve writing the modified checkpoint with the source and settings shown above.");
    const execute = screen.getByRole("button", { name: "Run Streaming Surgery" }); expect(execute).toBeDisabled();
    fireEvent.click(consent); expect(execute).toBeEnabled();
    fireEvent.change(screen.getByLabelText("Local HF checkpoint folder or .safetensors path"), { target: { value: "/tmp/source-b" } });
    expect(consent).not.toBeChecked(); expect(execute).toBeDisabled();
    expect(invokeMock.mock.calls.some(([c]) => c === "studio_weights_stream_bake")).toBe(false);
    fireEvent.click(consent); fireEvent.click(execute);
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_weights_stream_bake", expect.objectContaining({ sourcePath: "/tmp/source-b", mode: "layer_scale" })));
    expect(consent).not.toBeChecked();
  });
  it.each(["trust", "remove"])("does not transfer plugin %s approval to a refreshed revision", async (action) => {
    window.location.hash = "#/settings"; let revision = "revision-a";
    const original = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((command: string) => command === "plugin_list" ? Promise.resolve({ developer_mode: true, capabilities: [], plugins: [{
      id: "community", name: "Community plugin", version: "1", source: "community", revision,
      repository_url: "https://github.com/example/plugin", runtime_type: "python", trust_class: "COMMUNITY",
      trusted_revision: null, state: "BLOCKED_BY_TRUST", enabled: false, health: "READY", capabilities: [], permissions: [],
      permission_semantics: "DECLARED_NOT_OS_ENFORCED", execution_boundary: "OUT_OF_PROCESS_NOT_OS_SANDBOXED",
      manifest_sha256: "manifest", tree_sha256: "tree", dependency_lock_sha256: "lock", installed_at: "2026-12-04",
    } as PluginView] }) : original(command));
    render(<App />);
    const startLabel = action === "trust" ? "Review & Trust" : "Remove plugin files";
    const consentLabel = action === "trust" ? "I trust this exact repository and revision." : "I confirm removal of this plugin runtime.";
    fireEvent.click(await screen.findByRole("button", { name: startLabel })); fireEvent.click(screen.getByLabelText(consentLabel));
    revision = "revision-b"; fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    await waitFor(() => expect(screen.queryByLabelText(consentLabel)).not.toBeInTheDocument());
    expect(invokeMock.mock.calls.some(([c]) => c === "plugin_trust_revision" || c === "plugin_remove")).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: startLabel })); expect(screen.getByLabelText(consentLabel)).not.toBeChecked();
    fireEvent.click(screen.getByLabelText(consentLabel));
    const group = screen.getByRole("group", { name: action === "trust" ? "Trust this exact revision?" : "Remove this plugin?" });
    fireEvent.click(within(group).getByRole("button", { name: action === "trust" ? "Trust this revision" : "Remove plugin files" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith(action === "trust" ? "plugin_trust_revision" : "plugin_remove", action === "trust"
      ? { pluginId: "community", repositoryUrl: "https://github.com/example/plugin", revision: "revision-b" } : { pluginId: "community" }));
  });
  it("invalidates cleanup consent when an event refreshes the candidate set", async () => {
    let count = 1; const original = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation((command: string) => command === "diagnostics_status" ? Promise.resolve(report)
      : command === "diagnostics_doctor" ? Promise.resolve({ reports: [report], safeFixAvailable: true, safeFixCandidateCount: count, safeFixLimit: 10 }) : original(command));
    render(<DiagnosticsPage backend={{ state: "connected", diagnostic: null }} workspace={{ state: "valid" }} />);
    fireEvent.click(await screen.findByRole("button", { name: "Review bounded cleanup" }));
    fireEvent.click(screen.getByRole("checkbox", { name: /I understand/ })); count = 2;
    act(() => dispatchAgentSync({ opId: "refresh", phase: "completed", actor: "test", method: "diagnostics.doctor", summary: "", refreshScopes: ["diagnostics"], timestamp: "now" }));
    await waitFor(() => expect(screen.queryByRole("button", { name: "Confirm and revalidate" })).not.toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Review bounded cleanup" }));
    expect(screen.getByRole("button", { name: "Confirm and revalidate" })).toBeDisabled();
    expect(invokeMock.mock.calls.some(([c]) => c === "diagnostics_fix_safe")).toBe(false);
  });
});
it("does not interpret HTML-looking telemetry as markup", () => {
  const payload = '<img src="javascript:alert(1)" onerror="alert(1)"><svg onload="alert(1)">';
  const { container } = render(<RunLiveTelemetryPanel run={{ ...run(), events: [{ stage: payload }] }} />);
  expect(container).toHaveTextContent(payload); expect(container.querySelector("img, svg[onload], [onerror]")).toBeNull();
});

it("redacts credential URLs, Cookie headers, and split PEM keys across telemetry lines", () => {
  for (const sample of [
    "https://example.org/callback#refresh_token=secret123",
    "https://example.org/?client_secret=secret123",
    "https://example.org/?X-Goog-Signature=secret123",
    "Cookie: session=secret123",
  ]) {
    expect(redactSensitiveText(sample)).toBe(CLI_REDACTED);
  }
  const { container } = render(
    <RunLiveTelemetryPanel
      run={{
        ...run(),
        events: [
          { stage: "-----BEGIN OPENSSH PRIVATE KEY-----" },
          { stage: "b3BlbnNzaC1rZXktdjEAAAAACm5vbmU=" },
          { stage: "-----END OPENSSH PRIVATE KEY-----" },
        ],
      }}
    />,
  );
  expect(container).not.toHaveTextContent("b3BlbnNzaC1rZXktdjEAAAAACm5vbmU=");
});
