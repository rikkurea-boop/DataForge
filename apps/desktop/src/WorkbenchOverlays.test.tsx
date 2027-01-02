import * as ipc from "./desktopIpc";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BottomPanel, CommandPalette } from "./WorkbenchOverlays";
import type { CliCommandRunResult } from "./desktopIpc";
import { getCliFeed, resetWorkbenchBus } from "./workbenchBus";

const secret = "terminal-secret-sentinel";
const cases = [
  { name: "OAuth fragment", mode: "single", command: `src url-inspect 'https://example.org/callback#access_token=${secret}'` },
  { name: "private key block", mode: "single", command: String.raw`rpc plugin.invoke '{"text":"-----BEGIN OPENSSH PRIVATE KEY-----\n${secret}\n-----END OPENSSH PRIVATE KEY-----"}'` },
  { name: "unlabelled HF token", mode: "single", command: `rpc plugin.invoke '{"text":"hf_${"a".repeat(32)}"}'` },
  ...[
    `https://alice:${secret}@example.org/file`,
    `https://example.org/file?access_token=${secret}`,
    `https://example.org/file?token=${secret}`,
    `https://example.org/file?key=${secret}`,
    `https://example.org/file?sig=${secret}`,
    `https://example.org/file?X-Amz-Signature=${secret}`,
    `https://example.org/file?%61ccess_token=${secret}`,
    `https://example.org/file?X-Amz-Security-Token=${secret}`,
    `https://example.org:invalid-port/file?%61ccess_token=${secret}`,
    `https://alice:${secret}@example.org:invalid-port/file`,
  ].map((url) => ({ name: url, mode: "single" as const, command: `src url-inspect '${url}'` })),
  { name: "secret RPC", mode: "single", command: `rpc secrets.set '{"slot":"ssh_key:test","value":"${secret}"}'` },
  { name: "nested sensitive fields", mode: "single", command: `rpc plugin.invoke '{"payload":{"headers":{"Authorization":"Bearer ${secret}"}}}'` },
  { name: "malformed payload", mode: "single", command: `rpc studio.colab.configure '{"client_secret":"${secret}` },
  { name: "escaped shell JSON", mode: "single", command: `rpc studio.hf.auth "{\\"token\\":\\"${secret}\\"}"` },
  { name: "inline batch", mode: "single", command: `batch '[{"method":"secrets.set","payload":{"slot":"hf","value":"${secret}"}}]'` },
  { name: "JSON batch", mode: "batch", command: JSON.stringify([
    { method: "studio.overview", payload: {} },
    { method: "plugin.invoke", payload: { credentials: { access_token: secret } } },
  ]) },
  { name: "NDJSON batch", mode: "batch", command: `{"method":"studio.overview"}\n{"method":"secrets.set","payload":{"value":"${secret}"}}` },
  { name: "command batch", mode: "batch", command: `st\nrpc secrets.set '{"slot":"ssh_key:test","value":"${secret}"}'` },
] as const;

function result(command: string, mode: "single" | "batch", ok = true, output = "done"): CliCommandRunResult {
  return { command, mode, ok, output, method: mode === "batch" ? "live.batch" : "rpc", exitCode: ok ? 0 : 1, durationMs: 1, data: null };
}

describe("embedded terminal secret retention", () => {
  beforeEach(() => resetWorkbenchBus());
  afterEach(() => cleanup());

  for (const outcome of ["success", "failure", "exception"] as const) {
    it.each(cases)(`protects $name on ${outcome} without changing execution`, async ({ command, mode }) => {
      const runner = vi.fn(async (text: string, runMode: "single" | "batch") => {
        if (text === "st") return result(text, runMode);
        // Backends can echo credentials without a field name, even in an error.
        if (outcome === "exception") throw new Error(`Rejected ${secret}: ${text}`);
        return result(text, runMode, outcome === "success", `Echo: ${secret}\n${text}`);
      });
      render(<BottomPanel
        open activeTab="terminal" jobs={[]} workspaceReady
        onSelectTab={vi.fn()} onClose={vi.fn()} onResizeStart={vi.fn()}
        onResetHeight={vi.fn()} onAdjustHeight={vi.fn()}
        onNavigate={vi.fn()} onChangeJob={vi.fn()} onRunCliCommand={runner}
      />);

      const input = screen.getByRole("textbox", { name: "CLI Terminal" });
      fireEvent.change(input, { target: { value: "st" } });
      fireEvent.click(screen.getByRole("button", { name: "Run" }));
      await waitFor(() => expect(getCliFeed()).toHaveLength(1));

      if (mode === "batch") fireEvent.click(screen.getByRole("button", { name: "Batch" }));
      const editor = screen.getByRole("textbox", { name: mode === "batch" ? "Batch" : "CLI Terminal" });
      fireEvent.change(editor, { target: { value: command } });
      fireEvent.click(screen.getByRole("button", { name: "Run" }));
      await waitFor(() => expect(getCliFeed()).toHaveLength(2));

      expect(runner).toHaveBeenLastCalledWith(command, mode);
      expect(getCliFeed()[1]).toMatchObject({ command: "[REDACTED]", output: "[REDACTED]", ok: outcome === "success" });
      expect(JSON.stringify(getCliFeed())).not.toContain(secret);
      expect(screen.getByRole("log")).not.toHaveTextContent(secret);
      expect(editor).toHaveValue("");

      if (mode === "batch") fireEvent.click(screen.getByRole("button", { name: "Single" }));
      const recallInput = screen.getByRole("textbox", { name: "CLI Terminal" });
      fireEvent.keyDown(recallInput, { key: "ArrowUp" });
      expect(recallInput).toHaveValue("st");
      fireEvent.keyDown(recallInput, { key: "ArrowUp" });
      expect(recallInput).toHaveValue("st");
      fireEvent.keyDown(recallInput, { key: "ArrowDown" });
      expect(recallInput).toHaveValue("");
    });
  }
});


describe("Command Palette keyboard focus", () => {
  afterEach(cleanup);
  it("wraps Tab in both directions and restores the opener on close", async () => {
    const opener = document.createElement("button");
    document.body.append(opener);
    opener.focus();
    const commands = ["First", "Last"].map((label) => ({ id: label, label, group: "Test", run: vi.fn() }));
    const close = vi.fn();
    const { rerender } = render(<CommandPalette open onClose={close} commands={commands} />);
    const input = screen.getByRole("combobox");
    await waitFor(() => expect(input).toHaveFocus());
    fireEvent.keyDown(input, { key: "Tab", shiftKey: true });
    expect(screen.getByRole("option", { name: "Test Last" })).toHaveFocus();
    fireEvent.keyDown(document.activeElement!, { key: "Tab" });
    expect(input).toHaveFocus();
    fireEvent.keyDown(screen.getByRole("option", { name: "Test First" }), { key: "Escape" });
    expect(close).toHaveBeenCalledTimes(1);
    rerender(<CommandPalette open={false} onClose={close} commands={commands} />);
    expect(opener).toHaveFocus();
    opener.remove();
  });
});


const xterm = vi.hoisted(() => ({
  write: vi.fn(), clear: vi.fn(), dispose: vi.fn(), fit: vi.fn(),
  input: (_data: string) => {}, resize: (_size: {cols: number; rows: number}) => {},
}));
vi.mock("@xterm/xterm", () => ({
  Terminal: class {
    cols = 90;
    rows = 24;
    open() {}
    focus() {}
    loadAddon() {}
    write = xterm.write;
    clear = xterm.clear;
    dispose = xterm.dispose;
    onData(callback: typeof xterm.input) { xterm.input = callback; }
    onResize(callback: typeof xterm.resize) { xterm.resize = callback; }
  },
}));
vi.mock("@xterm/addon-webgl", () => ({
  WebglAddon: class { onContextLoss() {} dispose() {} },
}));
vi.mock("@xterm/addon-fit", () => ({ FitAddon: class { fit = xterm.fit; } }));

describe("Agent CLI drawer", () => {
  let output: (event: ipc.AgentPtyEvent) => void;
  let emit: (event: ipc.Paper2ExecAgentEvent) => void;
  const api = ipc.desktopIpc;
  beforeEach(() => {
    vi.stubGlobal("__TAURI_INTERNALS__", {});
    vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
    vi.spyOn(ipc, "subscribeAgentPtyEvents").mockImplementation(async handler => {
      output = handler;
      return vi.fn<() => void>();
    });
    vi.spyOn(api, "researchAgentModels").mockResolvedValue([{ id: "test-model", label: "Test" }]);
    vi.spyOn(api, "researchAgentPtyStart").mockResolvedValue(undefined);
    vi.spyOn(api, "researchAgentPtyWrite").mockResolvedValue(undefined);
    vi.spyOn(api, "researchAgentPtyResize").mockResolvedValue(undefined);
    vi.spyOn(api, "researchAgentPtyKill").mockResolvedValue(undefined);
    vi.spyOn(ipc, "subscribeResearchAgentEvents").mockImplementation(handler => {
      emit = handler;
      return vi.fn<() => void>();
    });
    vi.spyOn(api, "researchAgentEngines").mockResolvedValue({
      workspace_path: "/ws", cli_command: "dforge",
      engines: [
        { id: "codex", label: "Codex CLI", kind: "cli", available: false },
        { id: "claude", label: "Claude Code CLI", kind: "cli", available: true },
        { id: "gemini", label: "Gemini CLI", kind: "cli", available: true },
      ],
    });
    vi.spyOn(api, "localServeStatus").mockRejectedValue(new Error("offline"));
    vi.spyOn(api, "researchAgentRun").mockImplementation(async request => ({ run_id: request.run_id, started: true }));
  });
  afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

  function mount(projectId?: string) {
    render(<BottomPanel open activeTab="agent" jobs={[]} workspaceReady projectId={projectId}
      onSelectTab={vi.fn()} onClose={vi.fn()} onResizeStart={vi.fn()}
      onResetHeight={vi.fn()} onAdjustHeight={vi.fn()} onNavigate={vi.fn()} onChangeJob={vi.fn()} />);
  }

  async function openVoice() {
    let voice!: (event: ipc.AgentVoiceEvent) => void;
    vi.spyOn(ipc, "subscribeAgentVoiceEvents").mockImplementation(async handler => {
      voice = handler;
      return vi.fn<() => void>();
    });
    vi.spyOn(api, "researchAgentVoiceStart").mockResolvedValue(undefined);
    vi.spyOn(api, "researchAgentVoiceCancel").mockResolvedValue(undefined);
    vi.spyOn(api, "researchAgentVoiceStop").mockResolvedValue(undefined);
    mount();
    await waitFor(() => expect(screen.getByText("/model")).toBeEnabled());
    fireEvent.click(screen.getByText("Voice"));
    await waitFor(() => expect(api.researchAgentVoiceStart).toHaveBeenCalledWith("en-US"));
    return voice;
  }

  it("reviews partial and final dictation and sends the edit to the live PTY", async () => {
    const voice = await openVoice();
    const [[id]] = vi.mocked(api.researchAgentPtyStart).mock.calls;
    const draft = screen.getByLabelText("Edit transcript");
    act(() => voice({ kind: "partial", text: "show" }));
    expect(draft).toHaveValue("show");
    act(() => voice({ kind: "final", text: "show jobs" }));
    expect(draft).toHaveValue("show jobs");
    fireEvent.change(draft, { target: { value: "  show all jobs  " } });
    fireEvent.click(screen.getByText("Send"));
    await waitFor(() => expect(api.researchAgentPtyWrite).toHaveBeenCalledWith(id, "show all jobs\r"));
    expect(draft).not.toBeInTheDocument();
  });

  it("cancels dictation and ignores late results", async () => {
    const voice = await openVoice();
    fireEvent.click(screen.getByLabelText("Cancel dictation"));
    expect(api.researchAgentVoiceCancel).toHaveBeenCalledOnce();
    act(() => voice({ kind: "final", text: "late" }));
    expect(screen.queryByLabelText("Edit transcript")).toBeNull();
    expect(api.researchAgentPtyWrite).not.toHaveBeenCalled();
  });

  it("keeps the stopped transcript for Enter to send to Local AI", async () => {
    vi.mocked(api.localServeStatus).mockResolvedValue({
      loaded: true, snapshotId: "s", ownerEpoch: 7, model: "Tiny",
    } as ipc.LocalServeStatusSnapshot);
    const send = vi.spyOn(api, "localServeChatSend").mockImplementation(() => new Promise(() => {}));
    const voice = await openVoice();
    fireEvent.change(screen.getByRole("combobox", { name: "Engine" }), { target: { value: "local_ai" } });
    act(() => voice({ kind: "partial", text: "Hello" }));
    fireEvent.click(screen.getByText("Stop"));
    expect(api.researchAgentVoiceStop).toHaveBeenCalledOnce();
    fireEvent.keyDown(screen.getByDisplayValue("Hello"), { key: "Enter" });
    expect(send.mock.calls[0][0].prompt).toBe("Hello");
    expect(api.researchAgentPtyWrite).not.toHaveBeenCalled();
  });

  it("uses Web Speech when the platform rejects native dictation", async () => {
    const start = vi.fn();
    const abort = vi.fn();
    vi.stubGlobal("webkitSpeechRecognition", class {
      start = start;
      abort = abort;
    });
    vi.spyOn(ipc, "subscribeAgentVoiceEvents").mockResolvedValue(vi.fn<() => void>());
    vi.spyOn(api, "researchAgentVoiceStart").mockRejectedValue({ code: "voice_unsupported" });
    mount();
    fireEvent.click(screen.getByText("Voice"));
    await waitFor(() => expect(start).toHaveBeenCalledOnce());
    fireEvent.click(screen.getByLabelText("Cancel dictation"));
    expect(abort).toHaveBeenCalledOnce();
  });

  it("runs shell chips, clears the display and keeps the shell across mode switches", async () => {
    render(<BottomPanel open activeTab="terminal" jobs={[]} workspaceReady
      onSelectTab={vi.fn()} onClose={vi.fn()} onResizeStart={vi.fn()}
      onResetHeight={vi.fn()} onAdjustHeight={vi.fn()} onNavigate={vi.fn()} onChangeJob={vi.fn()} />);
    await waitFor(() => expect(screen.getByText("st")).toBeEnabled());
    const [[id, engine]] = vi.mocked(api.researchAgentPtyStart).mock.calls;
    expect(engine).toBe("shell");
    fireEvent.click(screen.getByText("ds ls"));
    await waitFor(() => expect(api.researchAgentPtyWrite).toHaveBeenCalledWith(id, "dforge ds ls\r"));
    xterm.clear.mockClear();
    fireEvent.click(screen.getByText("Clear"));
    expect(xterm.clear).toHaveBeenCalledOnce();
    fireEvent.click(screen.getByText("dforge UI"));
    expect(screen.getByRole("textbox", { name: "CLI Terminal" })).toBeVisible();
    fireEvent.click(screen.getByText("Terminal"));
    expect(api.researchAgentPtyKill).not.toHaveBeenCalled();
    expect(api.researchAgentPtyStart).toHaveBeenCalledTimes(1);
  });

  it("keeps the session across project changes and targets the new project", async () => {
    const panel = (projectId: string) => <BottomPanel open activeTab="agent" jobs={[]} workspaceReady projectId={projectId}
      onSelectTab={vi.fn()} onClose={vi.fn()} onResizeStart={vi.fn()}
      onResetHeight={vi.fn()} onAdjustHeight={vi.fn()} onNavigate={vi.fn()} onChangeJob={vi.fn()} />;
    const view = render(panel("first"));
    await waitFor(() => expect(screen.getByText("/model")).toBeEnabled());
    view.rerender(panel("second"));
    for (const label of ["/model", "Ctrl+C", "Analyze paper"]) fireEvent.click(screen.getByText(label));
    const [[id]] = vi.mocked(api.researchAgentPtyStart).mock.calls;
    await waitFor(() => expect(api.researchAgentPtyWrite).toHaveBeenCalledWith(id, expect.stringContaining("second")));
    expect(api.researchAgentPtyWrite).toHaveBeenCalledWith(id, "/model\r");
    expect(api.researchAgentPtyWrite).toHaveBeenCalledWith(id, "\x03");
    expect(api.researchAgentPtyKill).not.toHaveBeenCalled();
    expect(api.researchAgentPtyStart).toHaveBeenCalledTimes(1);
  });

  it("launches with the selected model, effort and mode", async () => {
    vi.mocked(api.researchAgentEngines).mockResolvedValue({
      workspace_path: "/ws", cli_command: "dforge",
      engines: [{ id: "agy", label: "Antigravity CLI", kind: "cli", available: true }],
    });
    mount();
    for (const [name, key, value] of [["Model", "model", "test-model"], ["Reasoning effort", "effort", "high"], ["Mode", "mode", "plan"]]) {
      fireEvent.change(await screen.findByRole("combobox", { name }), { target: { value } });
      await waitFor(() => expect(api.researchAgentPtyStart).toHaveBeenLastCalledWith(
        expect.any(String), "agy", 90, 24, null, expect.objectContaining({ [key]: value })));
    }
    expect(vi.mocked(api.researchAgentPtyStart).mock.calls.at(-1)?.[5]).toEqual({
      model: "test-model", effort: "high", mode: "plan",
    });
  });

  it("streams raw bytes, forwards input and resize, and replaces PTYs", async () => {
    mount("demo-proj");
    await waitFor(() => expect(api.researchAgentPtyStart).toHaveBeenCalledWith(
      expect.any(String), "claude", 90, 24, "demo-proj", undefined));
    const [[session_id]] = vi.mocked(api.researchAgentPtyStart).mock.calls;
    output({ session_id, kind: "data", data_b64: "4bs=" });
    output({ session_id, kind: "data", data_b64: "hw==" });
    await waitFor(() => expect(xterm.write).toHaveBeenLastCalledWith(new Uint8Array([225, 187, 135])));
    xterm.input("xin chào");
    xterm.resize({cols: 120, rows: 42});
    await waitFor(() => expect(api.researchAgentPtyResize).toHaveBeenCalledWith(session_id, 120, 42));
    await waitFor(() => expect(api.researchAgentPtyWrite).toHaveBeenCalledWith(session_id, "xin chào"));
    fireEvent.click(screen.getByText("Analyze paper"));
    await waitFor(() => expect(api.researchAgentPtyWrite).toHaveBeenCalledWith(session_id,
      expect.stringMatching(/^Analyze paper.*demo-proj.*\r$/)));
    fireEvent.change(screen.getByRole("combobox", { name: "Engine" }), { target: { value: "shell" } });
    expect(api.researchAgentPtyKill).toHaveBeenCalledWith(session_id);
    await waitFor(() => expect(api.researchAgentPtyStart).toHaveBeenLastCalledWith(
      expect.any(String), "shell", 90, 24, "demo-proj", undefined));
    fireEvent.click(screen.getByText("Restart"));
    await waitFor(() => expect(api.researchAgentPtyStart).toHaveBeenCalledTimes(3));
    cleanup();
    expect(api.researchAgentPtyKill).toHaveBeenCalledTimes(3);
  });

  it.each(["codex", "claude"])("installs and rediscovers %s", async id => {
    const label = id === "codex" ? "Codex CLI" : "Claude Code CLI";
    const vendor = id === "codex" ? "OpenAI" : "Anthropic";
    const catalog = (available: boolean): ipc.Paper2ExecAgentEnginesResponse => ({
      workspace_path: "/ws", cli_command: "dforge",
      engines: [
        { id, label, vendor, kind: "cli", available, install_hint: "npm install -g example" },
        { id: "gemini", label: "Gemini CLI", kind: "cli", available: true },
      ],
    });
    vi.mocked(api.researchAgentEngines).mockResolvedValueOnce(catalog(false)).mockResolvedValue(catalog(true));
    const install = vi.spyOn(api, "researchAgentInstall").mockImplementation(async run_id => ({ run_id, started: true }));
    mount();
    await screen.findByText(label + " (Not installed)");
    if (id === "codex") {
      fireEvent.click(screen.getByText("Install CLIs"));
      expect(screen.getByText("npm install -g example")).toBeVisible();
    } else {
      fireEvent.change(screen.getByRole("combobox", { name: "Engine" }), { target: { value: id } });
      expect(screen.queryByRole("textbox")).toBeNull();
    }
    fireEvent.click(screen.getByText("Install " + label));
    expect(install).toHaveBeenCalledWith(expect.any(String), id);
    const [[run_id]] = install.mock.calls;
    await act(async () => {
      emit({ run_id, kind: "log", phase: "install", text: "added package" });
    });
    expect(screen.getByText("[install] added package").closest("details")).toHaveAttribute("open");
    await act(async () => {
      emit({ run_id, kind: "done", ok: true });
    });
    expect(screen.getByRole("log")).toHaveTextContent("[install] added package");
    expect(await screen.findByRole("option", { name: label })).toBeVisible();
    expect(screen.getByRole("combobox", { name: "Engine" })).toHaveValue(id);
    await waitFor(() => expect(api.researchAgentPtyStart).toHaveBeenLastCalledWith(expect.any(String), id, 90, 24, null, undefined));
    expect(api.researchAgentEngines).toHaveBeenCalledTimes(2);
  });

  it("links to Antigravity when agy is absent", async () => {
    vi.mocked(api.researchAgentEngines).mockResolvedValue({
      workspace_path: "/ws", cli_command: "dforge",
      engines: [{ id: "agy", label: "Antigravity CLI", kind: "cli", available: false }],
    });
    const open_url = "https://antigravity.google/download";
    vi.spyOn(api, "researchAgentInstall").mockImplementation(async run_id =>
      ({ run_id, started: false, open_url, message: "Download the app" }));
    mount();
    fireEvent.click(await screen.findByText("Install CLIs"));
    fireEvent.click(await screen.findByText("Install Antigravity CLI"));
    expect(await screen.findByRole("link")).toHaveAttribute("href", open_url);
    expect(screen.getByRole("log")).toHaveTextContent("Download the app");
  });

  it("cancels Local AI using the owner and attempt of the running turn", async () => {
    vi.mocked(api.localServeStatus).mockResolvedValue({
      loaded: true, snapshotId: "s", ownerEpoch: 7, model: "Tiny",
    } as ipc.LocalServeStatusSnapshot);
    const send = vi.spyOn(api, "localServeChatSend").mockImplementation(() => new Promise(() => {}));
    const cancel = vi.spyOn(api, "localServeChatCancel").mockImplementation(() => new Promise(() => {}));
    mount();
    await screen.findByText("Local AI · Tiny");
    fireEvent.change(screen.getByRole("combobox", { name: "Engine" }), { target: { value: "local_ai" } });
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Hello" } });
    fireEvent.click(screen.getByText("Send"));
    fireEvent.click(screen.getByText("Stop generating"));
    expect(cancel).toHaveBeenCalledWith(7, send.mock.calls[0][0].attemptId);
    expect(api.researchAgentRun).not.toHaveBeenCalled();
  });

  it("falls back to Local AI and renders each delta once", async () => {
    vi.mocked(api.researchAgentEngines).mockRejectedValue(new Error("offline"));
    vi.mocked(api.localServeStatus).mockResolvedValue({
      loaded: true, snapshotId: "s", ownerEpoch: 3, model: "Tiny",
    } as ipc.LocalServeStatusSnapshot);
    vi.spyOn(api, "localServeChatSend").mockImplementation(async ({ attemptId: attempt }, stream) => {
      for (const receipt of [1, 1, 2]) stream({
        type: "snapshot", epoch: 3, attempt, bindingId: "b", turnId: "t", ui_state: "receiving",
        view: { kind: "delta", receipt, last_delta: receipt === 1 ? "Hi" : "!" },
      });
      return { ownerEpoch: 3, attempt, completed: true, cancelled: false };
    });
    mount();
    await screen.findByText("Local AI · Tiny");
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Hello" } });
    fireEvent.click(screen.getByText("Send"));
    expect(await screen.findByText("Hi!")).toBeVisible();
  });
});
