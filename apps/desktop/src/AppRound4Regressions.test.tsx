import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { clearStudioDrafts } from "./studioDrafts";
import { resetWorkbenchBus } from "./workbenchBus";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));
function deferred<T = unknown>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((yes) => { resolve = yes; });
  return { promise, resolve };
}
const workspace = { state: "valid", displayName: "workspace", workspaceId: "same" };
const capabilities = [{ id: "asr", state: "RUNTIME_REQUIRED", formats: [], reason: "runtime_required" }];
const inspection = {
  status: "READY_TO_REVIEW", repository_url: "https://github.com/example/plugin", revision: "revision",
  manifest_sha256: "manifest", tree_sha256: "tree", existing_plugin: null,
  manifest: { plugin_id: "plugin", name: "Test plugin", version: "1", plugin_api: "v1", runtime_type: "python", permissions: [], dependencies: [] },
};

describe("App Round 4 regressions", () => {
  beforeEach(() => {
    resetWorkbenchBus(); clearStudioDrafts(); window.sessionStorage.clear();
    const storage = new Map<string, string>();
    Object.defineProperty(window, "localStorage", { configurable: true, value: {
      getItem: (key: string) => storage.get(key) ?? null,
      setItem: (key: string, value: string) => storage.set(key, String(value)),
      removeItem: (key: string) => storage.delete(key),
    } });
    window.localStorage.setItem("dataforge.desktop.uiMode", "pro");
    window.location.hash = "#/sources";
    invokeMock.mockReset();
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend") return { state: "connected", diagnostic: null };
      if (command === "health_ping") return { state: "healthy" };
      if (command === "workspace_check" || command === "workspace_select") return workspace;
      if (command === "workspace_recent") return { workspaces: [{ id: "same", displayName: "workspace", active: true }] };
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "dataset_list") return { datasets: [] };
      if (command === "review_list") return { items: [] };
      if (command === "source_select_file") return { displayName: "keep.txt", suffix: ".txt", sizeBytes: 10 };
      if (command === "profile_list_for_suffix" || command === "profile_list") return { profiles: [{ id: "text", available: true }] };
      if (command === "plugin_list") return { plugins: [], developer_mode: false, capabilities };
      if (command === "plugin_repository_inspect") return inspection;
      if (command === "plugin_capability_install" || command === "plugin_repository_install") return { install_id: "install", state: "PREPARING" };
      return {};
    });
  });
  afterEach(() => { cleanup(); vi.restoreAllMocks(); });

  it.each(["cancelled", "same workspace"])("keeps selected file and session while workspace picker is open and %s", async (outcome) => {
    const picker = deferred();
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string) => command === "workspace_select" ? picker.promise : fallback(command));
    render(<App />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Switch workspace" })).toHaveTextContent("workspace"));
    const sourcePicker = screen.getByTestId("import-open-dropzone");
    const workspacePicker = screen.getByTestId("workspace-folder-btn");
    fireEvent.click(sourcePicker);
    await waitFor(() => expect(sourcePicker).toHaveTextContent("keep.txt"));
    fireEvent.click(workspacePicker);
    fireEvent.click(screen.getByRole("menuitem", { name: /Open another folder/ }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("workspace_select", undefined));
    expect(screen.getByTestId("import-open-dropzone")).toHaveTextContent("keep.txt");
    await act(async () => picker.resolve(outcome === "cancelled" ? { state: "not_selected" } : workspace));
    expect(screen.getByTestId("import-open-dropzone")).toHaveTextContent("keep.txt");
    expect(screen.getByRole("button", { name: "Switch workspace" })).toHaveTextContent("workspace");
  });

  it("serializes health and job polls and schedules the next delay only after completion", async () => {
    window.location.hash = "#/home";
    const health = deferred(); const jobs = deferred();
    let slow = false;
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string) => {
      if (slow && command === "health_ping") return health.promise;
      if (slow && command === "job_list_recent") return jobs.promise;
      return fallback(command);
    });
    const scheduled = new Map<number, () => void>();
    const original = window.setTimeout.bind(window);
    vi.spyOn(window, "setTimeout").mockImplementation((handler, delay, ...args) => {
      if ((delay === 2500 || delay === 5000) && typeof handler === "function") {
        scheduled.set(delay, handler as () => void);
        return delay;
      }
      return original(handler, delay, ...args);
    });
    const view = render(<App />);
    await screen.findByRole("heading", { name: "Recent jobs" });
    await waitFor(() => expect(scheduled.size).toBe(2));
    const initialHealth = invokeMock.mock.calls.filter(([c]) => c === "health_ping").length;
    const initialJobs = invokeMock.mock.calls.filter(([c]) => c === "job_list_recent").length;
    slow = true;
    const nextHealth = scheduled.get(5000)!; const nextJobs = scheduled.get(2500)!;
    scheduled.clear();
    act(() => { nextHealth(); nextJobs(); });
    await act(async () => {});
    expect(scheduled.size).toBe(0);
    expect(invokeMock.mock.calls.filter(([c]) => c === "health_ping")).toHaveLength(initialHealth + 1);
    expect(invokeMock.mock.calls.filter(([c]) => c === "job_list_recent")).toHaveLength(initialJobs + 1);
    await act(async () => { health.resolve({}); jobs.resolve({ jobs: [] }); });
    expect(scheduled.size).toBe(2);
    view.unmount();
  });

  it.each(["asr", "repository"])("tracks %s installation across Settings unmount and completion", async (kind) => {
    window.location.hash = "#/settings";
    const status = deferred(); let done = false;
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "plugin_install_status") return done ? { install_id: "install", state: "READY", capability: kind === "asr" ? "asr" : null } : status.promise;
      return fallback(command);
    });
    render(<App />);
    await waitFor(() => expect(screen.getByTestId("workspace-folder-btn")).toHaveTextContent("workspace"));
    fireEvent.click(await screen.findByRole("tab", { name: /Plugin &/ }));
    await screen.findByRole("heading", { name: "Plugins & Capabilities" });
    if (kind === "asr") {
      fireEvent.click(await screen.findByRole("button", { name: "Install Speech Recognition" }));
      fireEvent.click(screen.getByLabelText("I approve downloading the specified package versions and compatible dependencies locally."));
      fireEvent.click(screen.getByRole("button", { name: "Install selected runtime" }));
    } else {
      fireEvent.change(screen.getByLabelText("HTTPS repository address"), { target: { value: inspection.repository_url } });
      fireEvent.click(screen.getByRole("button", { name: "Inspect repository" }));
      fireEvent.click(await screen.findByLabelText("I reviewed this exact revision and its declared permissions."));
      fireEvent.click(screen.getByRole("button", { name: "Install pinned revision" }));
    }
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("plugin_install_status", { installId: "install" }));
    const navigation = screen.getByRole("navigation", { name: "Main navigation" });
    fireEvent.click(within(navigation).getByRole("link", { name: "Data" }));
    await screen.findByRole("heading", { name: "Data", level: 1 });
    await screen.findByTestId("import-jobs-progress");
    done = true;
    await act(async () => status.resolve({ install_id: "install", state: "INSTALLING" }));
    await waitFor(() => expect(invokeMock.mock.calls.filter(([c]) => c === "plugin_install_status")).toHaveLength(2));
    fireEvent.click(screen.getByRole("button", { name: "Settings" }));
    await waitFor(() => expect(screen.getByTestId("workspace-folder-btn")).toHaveTextContent("workspace"));
    fireEvent.click(await screen.findByRole("tab", { name: /Plugin &/ }));
    await screen.findByText(kind === "asr" ? /runtime is installed in its isolated environment/ : /Unverified code remains blocked/);
    expect(document.querySelector(".plugin-install-progress")).toBeNull();
  });

  it("closes Developer Mode confirmation only after activation succeeds", async () => {
    window.location.hash = "#/settings";
    const activation = deferred(); let enabled = false;
    const fallback = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "plugin_developer_mode_set") { await activation.promise; enabled = true; return {}; }
      if (command === "plugin_list") return { plugins: [], developer_mode: enabled, capabilities };
      return fallback(command);
    });
    render(<App />);
    await waitFor(() => expect(screen.getByTestId("workspace-folder-btn")).toHaveTextContent("workspace"));
    fireEvent.click(await screen.findByRole("tab", { name: /Plugin &/ }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Turn on Developer Mode" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Turn on Developer Mode" }));
    fireEvent.click(screen.getByLabelText("I understand the access and trust risks."));
    fireEvent.click(screen.getByRole("button", { name: "Enable Developer Mode" }));
    expect(screen.getByText("Before enabling Developer Mode")).toBeInTheDocument();
    await act(async () => activation.resolve({}));
    await screen.findByRole("button", { name: "Turn off Developer Mode" });
    expect(screen.queryByText("Before enabling Developer Mode")).not.toBeInTheDocument();
  });
});
