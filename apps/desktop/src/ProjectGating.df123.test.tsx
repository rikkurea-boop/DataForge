import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import type { ProjectLibraryItem, WorkspaceResult } from "./desktopIpc";

const invokeMock = vi.fn();
const eventHandlers = new Map<string, (event: { payload: unknown }) => void>();

vi.mock("@tauri-apps/api/core", () => ({
  invoke: (command: string, args?: unknown) => invokeMock(command, args),
}));
vi.mock("@tauri-apps/api/event", () => ({
  listen: vi.fn(async (eventName: string, handler: (event: { payload: unknown }) => void) => {
    eventHandlers.set(eventName, handler);
    return () => {
      eventHandlers.delete(eventName);
    };
  }),
}));

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

const PROJ_A: WorkspaceResult = {
  state: "valid",
  workspaceId: "ws-alpha",
  projectId: "proj-alpha-11111111",
  displayName: "Project Alpha",
};
const PROJ_B: WorkspaceResult = {
  state: "valid",
  workspaceId: "ws-beta",
  projectId: "proj-beta-22222222",
  displayName: "Project Beta",
};

const LIBRARY_ITEMS: ProjectLibraryItem[] = [
  { id: "ws-alpha", projectId: "proj-alpha-11111111", displayName: "Project Alpha", active: true, lastOpenedAt: "2026-12-28T10:00:00Z", status: "ready" },
  { id: "ws-beta", projectId: "proj-beta-22222222", displayName: "Project Beta", active: false, lastOpenedAt: "2026-12-28T11:00:00Z", status: "ready" },
];

describe("DF-123 Project gating & A->B->A isolation", () => {
  beforeEach(() => {
    invokeMock.mockReset();
    eventHandlers.clear();
    Object.defineProperty(window, "__TAURI_INTERNALS__", { configurable: true, value: {} });
    const storage = new Map<string, string>();
    Object.defineProperty(window, "localStorage", {
      configurable: true,
      value: {
        getItem: (k: string) => storage.get(k) ?? null,
        setItem: (k: string, v: string) => storage.set(k, String(v)),
        removeItem: (k: string) => storage.delete(k),
        clear: () => storage.clear(),
      },
    });
    window.localStorage.setItem("dataforge.desktop.uiMode", "pro");
    window.location.hash = "#/";
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
  });

  it("gates Data/Studio/Eval/Research/Impact back to project selection while keeping Settings & Diagnostics open", async () => {
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === "backend_initialize") return { state: "connected", diagnostic: null };
      if (cmd === "health_ping") return { state: "healthy", dataforgeVersion: "2.0.0" };
      if (cmd === "workspace_check") return { state: "not_selected" };
      if (cmd === "workspace_recent") return { workspaces: [] };
      if (cmd === "project_library_list") return { projects: [], indexDegraded: false };
      if (cmd === "plugin_list") return { plugins: [], developerMode: false, capabilities: [] };
      return {};
    });

    render(<App />);
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Ready"));

    // Settings and Diagnostics must remain completely accessible without a project.
    fireEvent.click(screen.getByRole("button", { name: "Settings" }));
    await waitFor(() => expect(window.location.hash).toBe("#/settings"));
    expect(screen.queryByTestId("project-gate-banner")).not.toBeInTheDocument();

    fireEvent.click(await screen.findByRole("tab", { name: /Kiểm tra môi trường/ }));
    expect(screen.getByRole("tab", { name: /Kiểm tra môi trường/ })).toHaveAttribute("aria-selected", "true");

    expect(screen.queryByTestId("project-gate-banner")).not.toBeInTheDocument();

    // Data route shows explicit gate banner and redirects to project selection.
    fireEvent.click(screen.getByRole("link", { name: "Data" }));
    const gate = await screen.findByTestId("project-gate-banner");
    expect(gate).toBeVisible();
    fireEvent.click(screen.getByTestId("project-gate-select-btn"));
    await waitFor(() => expect(window.location.hash).toBe("#/home"));

    // Drag-drop with no project selected must NOT invoke any drop/import IPC and routes back to home.
    fireEvent.click(screen.getByRole("link", { name: "Data" }));
    await waitFor(() => expect(window.location.hash).toBe("#/data"));
    await waitFor(() => expect(eventHandlers.has("dataforge:file-dropped")).toBe(true));
    await act(async () => {
      eventHandlers.get("dataforge:file-dropped")?.({
        payload: { kind: "pairs", displayName: "leak.jsonl" },
      });
    });
    expect(invokeMock).not.toHaveBeenCalledWith("source_accept_dropped", expect.anything());
    expect(invokeMock).not.toHaveBeenCalledWith("studio_import_dropped_pairs", expect.anything());
    expect(invokeMock).not.toHaveBeenCalledWith("studio_accept_dropped_weights", expect.anything());
    await waitFor(() => expect(window.location.hash).toBe("#/home"));
  });

  it("shows active project display identity (without filesystem paths) during import/run/export", async () => {
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === "backend_initialize") return { state: "connected", diagnostic: null };
      if (cmd === "health_ping") return { state: "healthy", dataforgeVersion: "2.0.0" };
      if (cmd === "workspace_check") return PROJ_A;
      if (cmd === "workspace_recent") return { workspaces: [LIBRARY_ITEMS[0]] };
      if (cmd === "project_library_list") return { projects: LIBRARY_ITEMS, indexDegraded: false };
      if (cmd === "job_list_recent") return { jobs: [] };
      return {};
    });

    render(<App />);
    fireEvent.click(screen.getByRole("link", { name: "Data" }));
    const banner = screen.getByTestId("workspace-folder-btn");
    await waitFor(() => expect(banner).toHaveTextContent("Project Alpha"));
    expect(banner.textContent).not.toContain(PROJ_A.projectId);

    expect(banner.textContent).not.toContain("/Users/");
    expect(banner.textContent).not.toContain("C:\\");
  });

  it("enforces mandatory A -> B -> A isolation for late success, late error, and concurrent requests", async () => {
    let currentWs: WorkspaceResult = PROJ_A;
    const importADeferred = deferred<unknown>();
    const dropErrorADeferred = deferred<unknown>();
    const jobsBDeferred = deferred<{ jobs: Array<Record<string, unknown>> }>();
    const jobsA2Deferred = deferred<{ jobs: Array<Record<string, unknown>> }>();
    let jobsCallCount = 0;

    invokeMock.mockImplementation(async (cmd: string, args?: { id?: string }) => {
      if (cmd === "backend_initialize") return { state: "connected", diagnostic: null };
      if (cmd === "health_ping") return { state: "healthy", dataforgeVersion: "2.0.0" };
      if (cmd === "workspace_check") return currentWs;
      if (cmd === "workspace_recent") {
        return {
          workspaces: LIBRARY_ITEMS.map((item) => ({ ...item, active: item.id === currentWs.workspaceId })),
        };
      }
      if (cmd === "project_library_list") {
        return {
          projects: LIBRARY_ITEMS.map((item) => ({ ...item, active: item.id === currentWs.workspaceId })),
          indexDegraded: false,
        };
      }
      if (cmd === "studio_import_pairs_file") return importADeferred.promise;
      if (cmd === "studio_import_dropped_pairs") return dropErrorADeferred.promise;
      if (cmd === "workspace_select_recent") {
        currentWs = args?.id === "ws-beta" ? PROJ_B : PROJ_A;
        return currentWs;
      }
      if (cmd === "job_list_recent") {
        jobsCallCount += 1;
        if (currentWs.workspaceId === "ws-beta") return jobsBDeferred.promise;
        if (jobsCallCount >= 3) return jobsA2Deferred.promise;
        return { jobs: [] };
      }
      if (cmd === "dataset_list") return { datasets: [] };
      if (cmd === "review_list") return { items: [] };
      return {};
    });

    render(<App />);
    fireEvent.click(screen.getByRole("link", { name: "Data" }));
    const bannerA = screen.getByTestId("workspace-folder-btn");
    await waitFor(() => expect(bannerA).toHaveTextContent("Project Alpha"));
    await waitFor(() => expect(eventHandlers.has("dataforge:file-dropped")).toBe(true));

    // 1. Start two concurrent requests scoped to Project A (import + drop, both stay in flight).
    fireEvent.click(screen.getByTestId("sft-quick-dropzone"));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_import_pairs_file", undefined));
    await act(async () => {
      eventHandlers.get("dataforge:file-dropped")?.({
        payload: { kind: "pairs", displayName: "alpha-drop.jsonl" },
      });
    });
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_import_dropped_pairs", undefined));

    // 2. Switch active project A -> B while A's requests are STILL in flight!
    // Must NOT be blocked by A's busy state.
    const switcher = screen.getByRole("button", { name: /Switch workspace/i });
    fireEvent.click(switcher);
    const menuItemB = await screen.findByRole("menuitem", { name: /Project Beta/ });
    fireEvent.click(menuItemB);

    await waitFor(() => {
      expect(screen.getByTestId("workspace-folder-btn")).toHaveTextContent("Project Beta");
    });

    // Resolve B's jobs list concurrently with A's late responses.
    await act(async () => {
      jobsBDeferred.resolve({
        jobs: [
          {
            jobId: "job-beta-1",
            state: "SUCCEEDED",
            profile: "text",
            expectedTaskCount: 1,
            counts: { SUCCEEDED: 1 },
            updatedAt: "2026-12-28T11:05:00Z",
          },
        ],
      });
    });

    // 3. Resolve A's late success AND late error after switching to B!
    await act(async () => {
      importADeferred.resolve({
        accepted_count: 42,
        display_name: "ALPHA_SECRET_PAIRS.jsonl",
        source_format: "jsonl",
        manifest_artifact_id: "manifest-alpha-only",
      });
      dropErrorADeferred.reject({
        code: "DF618",
        severity: "ERROR",
        summary: "ALPHA_LATE_FAILURE",
      });
    });

    // Project B MUST NOT leak A's imported pairs or A's error!
    expect(screen.getByTestId("workspace-folder-btn")).toHaveTextContent("Project Beta");
    expect(screen.queryByText(/ALPHA_SECRET_PAIRS/)).not.toBeInTheDocument();
    expect(screen.queryByText(/ALPHA_LATE_FAILURE/)).not.toBeInTheDocument();
    expect(document.querySelector(".action-error")).not.toBeInTheDocument();
    expect(screen.queryByText(/DF618/)).not.toBeInTheDocument();

    // 4. Switch back B -> A. A remains intact and B's jobs do NOT leak into A.
    fireEvent.click(screen.getByRole("button", { name: /Switch workspace/i }));
    const menuItemA = await screen.findByRole("menuitem", { name: /Project Alpha/ });
    fireEvent.click(menuItemA);

    await waitFor(() => {
      expect(screen.getByTestId("workspace-folder-btn")).toHaveTextContent("Project Alpha");
    });
    await act(async () => {
      jobsA2Deferred.resolve({ jobs: [] });
    });
    expect(screen.queryByText(/ALPHA_SECRET_PAIRS/)).not.toBeInTheDocument();
    expect(screen.queryByText("job-beta-1")).not.toBeInTheDocument();
  });

  it("DF-199 opens the workspace from the sidebar and opens the new project form", async () => {
    let current = PROJ_A;
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === "backend_initialize") return { state: "connected", diagnostic: null };
      if (cmd === "health_ping") return { state: "healthy", dataforgeVersion: "2.0.0" };
      if (cmd === "workspace_check") return current;
      if (cmd === "project_library_list") return {
        projects: LIBRARY_ITEMS.map(item => ({ ...item, active: item.id === current.workspaceId })),
      };
      if (cmd === "project_library_open") return current = PROJ_B;
      if (cmd === "job_list_recent") return { jobs: [] };
      if (cmd === "dataset_list") return { datasets: [] };
      if (cmd === "review_list") return { items: [] };
      return {};
    });
    render(<App />);
    const beta = await screen.findByText("Project Beta", { selector: ".df3-project-item span" }).then(label => label.closest("button")!);
    fireEvent.click(beta);
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("project_library_open", { id: "ws-beta" }));
    await waitFor(() => expect(beta).toHaveAttribute("aria-current", "true"));
    fireEvent.click(screen.getByRole("button", { name: "New project" }));
    expect(await screen.findByTestId("project-create-form")).toBeVisible();
  });
});
