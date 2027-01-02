import { within, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { desktopIpc, type LocalModel } from "./desktopIpc";
import { LanguageProvider } from "./i18n";
import { LocalAiPage } from "./LocalAiPage";
import { HuggingFaceHubSearchPullPanel } from "./HuggingFaceHubPanel";

const invoke = vi.hoisted(() => vi.fn());
vi.mock("@tauri-apps/api/core", () => ({ invoke, Channel: class {} }));

const snapshotId = "a".repeat(64);
const model: LocalModel = {
  name: "tiny.gguf", path: "/models/tiny.gguf", size_bytes: 1024 ** 3, source: "external",
  quantization: "Q4_K_M", format: ".gguf", runnable_gguf: true, snapshot_id: snapshotId,
};
const loaded = { loaded: true, snapshotId, model: "df-" + "b".repeat(64), ownerEpoch: 7, contextTokens: 2048 };
let models: LocalModel[];
const click = (name: string) => fireEvent.click(screen.getByRole("button", { name }));

beforeEach(() => {
  // jsdom lacks the native modal methods.
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  HTMLDialogElement.prototype.close = function () { this.open = false; };
  models = [];
  invoke.mockReset().mockImplementation(async (command, args) => {
    switch (command) {
      case "list_local_models": return { models, truncated: false, registered_paths: models.length ? ["/models"] : [] };
      case "scan_external_models": return { models: [{ ...model, snapshot_id: "c".repeat(64) }], truncated: true };
      case "register_external_model_path": models = [model]; return { registered: true, path: args.path };
      case "unregister_external_model_path": models = []; return { registered: false, path: args.path };
      case "local_serve_status": return { loaded: false, runtimeAvailable: true };
      case "local_serve_load": return { ...loaded, snapshotId: args.snapshotId };
      case "local_serve_chat_send": {
        const ids = { epoch: 7, attempt: args.attemptId, bindingId: "c".repeat(32), turnId: "d".repeat(32) };
        const emit = args.onEvent.onmessage;
        emit({ ...ids, type: "bound", model: loaded.model });
        if (args.prompt === "hold") return { cancelled: true };
        ["delta", "stop", "end"].forEach((kind, i) => emit({ ...ids, type: "snapshot",
          view: { receipt: i + 1, kind, last_delta: "Hello" }, ui_state: i === 2 ? "wire_ended" : "receiving" }));
        emit({ ...ids, type: "owner", reason: "stop", workerDone: true, drained: true });
        return { completed: true };
      }
      case "local_serve_chat_cancel": return { ownerEpoch: 7, attempt: args.attemptId,
        cancelApplied: true, quiescent: true, readerRetired: true, drained: true };
      case "local_serve_http_stop": return { ownerEpoch: 7, listenerClosed: true, portReleased: true };
      case "local_serve_http_start": return { ownerEpoch: 7, listenerEpoch: 8, port: 49001, listening: true };
      case "local_serve_unload": return { ownerEpoch: 7, workerExited: true, portClosed: true, invalidated: true };
      case "model_store_get_config": return { source: "env", directory: "/env", configured_directory: null, default_directory: "/default" };
      case "model_store_set_dir": return { source: args.directory ? "config" : "default",
        directory: args.directory ?? "/default", configured_directory: args.directory, default_directory: "/default" };
      default: return { system_ram_gb: 8 };
    }
  });
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

const typeMessage = (value: string) => fireEvent.change(screen.getByLabelText("Message"), { target: { value } });
const chooseTiny = () => {
  click("Choose a model");
  fireEvent.click(screen.getByRole("button", { name: /tiny · Q4_K_M/ }));
};

it("blocks Send until a re-check finds llama-server", async () => {
  models = [model];
  const status = vi.spyOn(desktopIpc, "localServeStatus")
    .mockResolvedValueOnce({ loaded: false, runtimeAvailable: false } as Awaited<ReturnType<typeof desktopIpc.localServeStatus>>);
  render(<LocalAiPage />);
  expect(await screen.findByText("brew install llama.cpp")).toBeVisible();
  typeMessage("Hi");
  const send = screen.getByRole("button", { name: "Send" });
  expect(send).toBeDisabled();
  expect(send).toHaveAttribute("title", expect.stringContaining("llama-server"));
  fireEvent.click(send);
  expect(invoke).not.toHaveBeenCalledWith("local_serve_load", expect.anything());
  click("Re-check");
  await waitFor(() => expect(send).toBeEnabled());
  expect(status).toHaveBeenCalledTimes(2);
  click("Send");
  await screen.findByText("Hello");
  expect(invoke).toHaveBeenCalledWith("local_serve_load", { snapshotId });
});

it("anchors the composer after the log, auto-loads once, supports follow-ups, clear and stop", async () => {
  models = [model];
  render(<LocalAiPage />);
  await screen.findByText("tiny · Q4_K_M");
  const input = screen.getByPlaceholderText("Message the local model…");
  expect(screen.getByRole("log").nextElementSibling).toBe(input.closest(".ai-composer"));
  expect(screen.queryByRole("button", { name: "Local AI Settings" })).toBeVisible();
  expect(screen.queryByRole("button", { name: "Scan Local Models" })).toBeNull();
  typeMessage("One");
  fireEvent.keyDown(input, { key: "Enter", shiftKey: true });
  expect(invoke).not.toHaveBeenCalledWith("local_serve_load", expect.anything());
  fireEvent.keyDown(input, { key: "Enter" });
  await screen.findByText("Hello");
  expect(invoke).toHaveBeenCalledWith("local_serve_chat_send", expect.objectContaining({ ownerEpoch: 7, snapshotId, prompt: "One" }));
  typeMessage("Two");
  click("Send");
  await waitFor(() => expect(screen.getAllByText("Hello")).toHaveLength(2));
  expect(screen.getByText("One")).toBeVisible();
  expect(invoke.mock.calls.filter(([cmd]) => cmd === "local_serve_load")).toHaveLength(1);
  click("New chat");
  expect(screen.queryByText("Hello")).toBeNull();
  typeMessage("hold");
  click("Send");
  click("Stop generating");
  await screen.findByText("Cancelled");
  expect(invoke).toHaveBeenCalledWith("local_serve_chat_cancel", expect.objectContaining({ ownerEpoch: 7 }));
});

it("lists only runnable models and unloads before switching to another snapshot", async () => {
  const second = "f".repeat(64);
  models = [model, { ...model, name: "other-Q4_K_M.gguf", path: "/o", snapshot_id: second, source: "workspace" },
    { ...model, name: "ignored", runnable_gguf: false }];
  render(<LocalAiPage />);
  await screen.findByText("tiny · Q4_K_M");
  click("Choose a model");
  expect(screen.getByText("External")).toBeVisible();
  expect(screen.getByText("Workspace")).toBeVisible();
  expect(screen.queryByText(/ignored/)).toBeNull();
  expect(screen.getAllByText(/1.00 GiB.*fits in RAM/)).toHaveLength(2);
  fireEvent.click(screen.getByRole("button", { name: /tiny · Q4_K_M/ }));
  await screen.findByText("Ready");
  click("Choose a model");
  fireEvent.click(screen.getByRole("button", { name: /other · Q4_K_M/ }));
  await screen.findByText("Ready");
  expect(invoke.mock.calls.filter(([cmd]) => /local_serve_(un)?load/.test(cmd)).map(([cmd]) => cmd))
    .toEqual(["local_serve_load", "local_serve_unload", "local_serve_load"]);
  expect(invoke).toHaveBeenCalledWith("local_serve_load", { snapshotId: second });
  click("Choose a model");
  click("Unload model");
  await screen.findByText("Unloaded");
});

it("registers a scan result, then uses the verified owner in settings for HTTP and telemetry", async () => {
  const writeText = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("navigator", { clipboard: { writeText } });
  render(<LocalAiPage />);
  await screen.findByText("Unloaded");
  expect(screen.getByRole("button", { name: "Send" })).toHaveAttribute("title", "Choose a model");
  click("Choose a model");
  expect(screen.getByText(/No runnable GGUF/)).toBeVisible();
  expect(screen.getByText("Open model hub")).toBeVisible();
  click("Scan Local Models");
  await screen.findByText("Register");
  expect(invoke).toHaveBeenCalledWith("scan_external_models", {});
  click("Register");
  await screen.findByText("Unregister");
  expect(invoke).toHaveBeenCalledWith("register_external_model_path", { path: model.path });
  expect(invoke.mock.calls.filter(([cmd]) => cmd === "list_local_models")).toHaveLength(2);
  click("Close settings");
  chooseTiny();
  await screen.findByText("Ready");
  expect(screen.getByRole("button", { name: "Serve locally" })).toBeVisible();
  click("Local AI Settings");
  const settings = within(screen.getByRole("dialog", { name: "Local AI Settings" }));
  for (const name of ["Scan Local Models", "Add a model file or folder", "Open the model hub to download a GGUF file.", "Refresh local models"]) {
    expect(settings.getByRole("button", { name })).toBeVisible();
  }
  expect(settings.getByText("TTFT / Decode")).toBeVisible();
  await waitFor(() => expect(settings.getByText("Serve locally")).toBeEnabled());
  fireEvent.click(settings.getByText("Serve locally"));
  const base = "http://127.0.0.1:49001/v1";
  await screen.findByText(base);
  expect(invoke).toHaveBeenCalledWith("local_serve_http_start", { ownerEpoch: 7 });
  click("Copy endpoint");
  expect(writeText).toHaveBeenCalledWith(base);
  click("Copy curl");
  expect(writeText).toHaveBeenLastCalledWith(expect.stringContaining(base + "/chat/completions"));
  expect(writeText).toHaveBeenLastCalledWith(expect.stringContaining("DATAFORGE_LOCAL_API_KEY"));
  expect(screen.getByText("API active")).toBeInTheDocument();
  click("Unload model");
  await screen.findByText("Unloaded");
  expect(screen.queryByText(base)).toBeNull();
});

it("supports direct registration and browsing the Hub without automatic execution", async () => {
  const browse = vi.fn();
  render(<LocalAiPage onBrowse={browse} />);
  await screen.findByText("Unloaded");
  click("Manage models");
  click("Open the model hub to download a GGUF file.");
  expect(browse).toHaveBeenCalledOnce();
  click("Local AI Settings");
  click("Add a model file or folder");
  fireEvent.change(screen.getByLabelText("Folder or GGUF file path"), { target: { value: "/models" } });
  click("Register");
  await screen.findByText("Unregister");
  expect(invoke).toHaveBeenCalledWith("register_external_model_path", { path: "/models" });
  expect(invoke).not.toHaveBeenCalledWith("local_serve_load", expect.anything());
});

it("shows all sources in the Hub and unregisters the folder, not its child", async () => {
  models = [model, { ...model, source: "global", path: "/g", format: "adapter" },
    { ...model, source: "workspace", path: "/w", runnable_gguf: false }];
  render(<HuggingFaceHubSearchPullPanel ready={false} onSelectBaseModel={vi.fn()} />);
  fireEvent.click(screen.getByRole("tab", { name: /^Library/ }));
  await screen.findByText("External");
  expect(screen.getByText("Global")).toBeVisible();
  expect(screen.getByText("Workspace")).toBeVisible();
  expect(screen.getByText("Open in Local AI")).toHaveAttribute("href", "#/local-ai?snapshot=" + snapshotId);
  click("Unregister");
  expect(invoke).toHaveBeenCalledWith("unregister_external_model_path", { path: "/models" });
  await waitFor(() => expect(screen.queryByText("External")).toBeNull());
});

it("rejects a different loaded snapshot", async () => {
  models = [model];
  vi.spyOn(desktopIpc, "localServeLoad").mockResolvedValue({ ...loaded, snapshotId: "f".repeat(64) } as Awaited<ReturnType<typeof desktopIpc.localServeLoad>>);
  render(<LocalAiPage />);
  await screen.findByText("tiny · Q4_K_M");
  typeMessage("Private draft");
  click("Send");
  await screen.findByRole("alert");
  expect(screen.getByLabelText("Message")).toHaveValue("Private draft");
  expect(invoke).not.toHaveBeenCalledWith("local_serve_chat_send", expect.anything());
});

it("keeps the filename available and tracks draft and settled context beside the model", async () => {
  const name = "DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic.Q4_K_M.gguf";
  models = [{ ...model, name }];
  render(<LocalAiPage />);
  const selector = await screen.findByTitle(name);
  expect(selector).toHaveTextContent("DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic · Q4_K_M");
  expect(selector).not.toHaveTextContent(".gguf");
  const badge = screen.getByRole("button", { name: "Context window —" });
  expect(selector.nextElementSibling).toBe(badge);
  expect(badge.title).toContain("No active context limit yet.");
  fireEvent.click(selector);
  expect(screen.getByText(name)).toBeVisible();
  fireEvent.click(selector);
  typeMessage("One");
  click("Send");
  await screen.findByText("Hello");
  expect(badge.title).toContain("~2 / 2,048 tokens");
  typeMessage("Two");
  click("Send");
  await waitFor(() => expect(screen.getAllByText("Hello")).toHaveLength(2));
  typeMessage("x".repeat(4080));
  expect(badge).toHaveTextContent("50%");
  fireEvent.click(badge);
  expect(screen.getByText("~1,024 / 2,048 tokens")).toBeVisible();
  expect(screen.getByText("Remaining tokens: 1,024")).toBeVisible();
  expect(screen.getByText("Token counts are estimates.")).toBeVisible();
  typeMessage("x".repeat(6128));
  expect(badge).toHaveAttribute("data-tone", "warning");
  typeMessage("x".repeat(8192));
  expect(badge).toHaveAttribute("data-tone", "danger");
  expect(badge).toHaveTextContent("100%");
  expect(badge.title).toContain("~2,052 / 2,048 tokens");
});

it("starts and stops the selected model from chat without opening settings", async () => {
  models = [model];
  render(<LocalAiPage />);
  await screen.findByText("tiny · Q4_K_M");
  click("Chat here");
  expect(screen.getByLabelText("Message")).toHaveFocus();
  chooseTiny();
  await screen.findByText("Ready");
  await waitFor(() => expect(screen.getByRole("button", { name: "Serve locally" })).toBeEnabled());
  click("Serve locally");
  expect(await screen.findByText("tiny · Q4_K_M · 127.0.0.1:49001")).toBeVisible();
  expect(screen.getByText(/Leaving chat keeps/)).toBeVisible();
  expect(screen.queryByRole("dialog")).toBeNull();
  click("Chat here");
  expect(screen.getByLabelText("Message")).toHaveFocus();
  click("Stop serving");
  await waitFor(() => expect(screen.queryByText(/Leaving chat keeps/)).toBeNull());
  expect(invoke).toHaveBeenCalledWith("local_serve_http_stop", { ownerEpoch: 7, listenerEpoch: 8 });
  expect(screen.getByText("Ready")).toBeVisible();
});

it("shows Vietnamese controls and reattaches to a live port without restarting", async () => {
  models = [model];
  vi.stubGlobal("localStorage", { getItem: () => "vi", setItem: vi.fn() });
  vi.spyOn(desktopIpc, "localServeStatus").mockResolvedValue({
    ...loaded, httpServing: true, listenerEpoch: 8, httpPort: 49001, runtimeAvailable: true,
    residentBytes: null, pssBytes: null, rssBytes: null, vramBytes: null, activeProfiles: 0, chatActive: false,
  });
  render(<LanguageProvider><LocalAiPage /></LanguageProvider>);
  expect(await screen.findByText("tiny · Q4_K_M · 127.0.0.1:49001")).toBeVisible();
  click("Trò chuyện tại đây");
  expect(screen.getByRole("textbox")).toHaveFocus();
  click("Dừng phục vụ");
  expect(await screen.findByRole("button", { name: "Phục vụ API cục bộ" })).toBeEnabled();
  expect(invoke).not.toHaveBeenCalledWith("local_serve_http_start", expect.anything());
});
