import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import type { ProjectLibraryItem } from "./desktopIpc";
import { LanguageProvider, languageKey } from "./i18n";
import { ProjectLibraryPanel, normalizeProjectSearchText } from "./shell/ProjectLibraryPanel";

const invokeMock = vi.fn();
vi.mock("@tauri-apps/api/core", () => ({
  invoke: (command: string, args?: unknown) => invokeMock(command, args),
}));
vi.mock("@tauri-apps/api/event", () => ({
  listen: vi.fn(async () => () => {}),
}));

function makeEightPlusProjects(): ProjectLibraryItem[] {
  return [
    { id: "ws-9", projectId: "proj-000009", displayName: "Tóm tắt báo cáo", active: false, lastOpenedAt: "2026-12-28T10:00:00Z", status: "ready" },
    { id: "ws-8", projectId: "proj-000008", displayName: "Dịch truyện", active: false, lastOpenedAt: "2026-12-27T10:00:00Z", status: "ready", disambiguator: "id-000008" },
    { id: "ws-7", projectId: "proj-000007", displayName: "Dịch truyện", active: false, lastOpenedAt: "2026-12-26T10:00:00Z", status: "ready", disambiguator: "id-000007" },
    { id: "ws-6", projectId: "proj-000006", displayName: "Hỏi đáp nội bộ", active: false, lastOpenedAt: "2026-12-25T10:00:00Z", status: "needs_reconnect" },
    { id: "ws-5", projectId: "proj-000005", displayName: "Phân loại email", active: false, lastOpenedAt: "2026-12-24T10:00:00Z", status: "ready" },
    { id: "ws-4", projectId: "proj-000004", displayName: "Kiểm thử giọng nói", active: false, lastOpenedAt: "2026-12-23T10:00:00Z", status: "ready" },
    { id: "ws-3", projectId: "proj-000003", displayName: "Đánh giá code", active: false, lastOpenedAt: "2026-12-22T10:00:00Z", status: "ready" },
    { id: "ws-2", projectId: "proj-000002", displayName: "Trích xuất hóa đơn", active: false, lastOpenedAt: "2026-12-21T10:00:00Z", status: "ready" },
    { id: "ws-1", projectId: "proj-000001", displayName: "Dịch giao diện EN–VI", active: false, lastOpenedAt: "2026-12-01T10:00:00Z", status: "ready" },
  ];
}

describe("DF-122 ProjectLibraryPanel", () => {
  beforeEach(() => {
    invokeMock.mockReset();
    const storage = new Map<string, string>();
    Object.defineProperty(window, "localStorage", {
      configurable: true,
      value: {
        getItem: (key: string) => storage.get(key) ?? null,
        setItem: (key: string, value: string) => storage.set(key, String(value)),
        removeItem: (key: string) => storage.delete(key),
        clear: () => storage.clear(),
      },
    });
    window.localStorage.setItem("dataforge.desktop.uiMode", "pro");
    window.location.hash = "#/";
  });
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("renders >= 8 projects, supports Vietnamese diacritic search, and disambiguates duplicate names without paths", () => {
    const projects = makeEightPlusProjects();
    expect(normalizeProjectSearchText("Dịch giao diện EN–VI")).toBe("dich giao dien en–vi");
    expect(normalizeProjectSearchText("Đọc sách")).toBe("doc sach");

    const onOpenProject = vi.fn();
    render(
      <LanguageProvider>
        <ProjectLibraryPanel
          projects={projects}
          busy={false}
          backendReady
          onCreateProject={vi.fn()}
          onOpenExisting={vi.fn()}
          onOpenProject={onOpenProject}
          onReconnectProject={vi.fn()}
          onRenameProject={vi.fn()}
          onRemoveProject={vi.fn()}
        />
      </LanguageProvider>,
    );

    const list = screen.getByTestId("project-library-list");
    expect(within(list).getAllByTestId("project-library-item")).toHaveLength(9);
    expect(screen.getByTestId("project-library-count")).toHaveTextContent("9 projects");

    // Recent shortcut shows at most 6 ready projects while full list shows all 9.
    const shortcutButtons = within(screen.getByTestId("project-recent-shortcuts")).getAllByRole("button");
    expect(shortcutButtons).toHaveLength(6);

    // Duplicate names show distinct privacy-safe disambiguator tags (never filesystem paths).
    const tags = screen.getAllByTestId("project-disambiguator").map((el) => el.textContent);
    expect(tags).toEqual(["id-000008", "id-000007"]);
    expect(list.textContent).not.toContain("/Users/");
    expect(list.textContent).not.toContain("/Volumes/");

    // Search without diacritics finds project #1 ("Dịch giao diện EN–VI").
    const search = screen.getByTestId("project-library-search");
    fireEvent.change(search, { target: { value: "giao dien" } });
    const filtered = within(list).getAllByTestId("project-library-item");
    expect(filtered).toHaveLength(1);
    expect(filtered[0]).toHaveTextContent("Dịch giao diện EN–VI");

    // Pressing Enter in search opens the first matching ready project.
    fireEvent.keyDown(search, { key: "Enter" });
    expect(onOpenProject).toHaveBeenCalledWith("ws-1");

    // Escape clears search and restores full list.
    fireEvent.keyDown(search, { key: "Escape" });
    expect(within(list).getAllByTestId("project-library-item")).toHaveLength(9);
  });

  it("supports keyboard navigation, detached reconnect, rename, remove, and quick create validation", () => {
    const projects = makeEightPlusProjects();
    const onCreateProject = vi.fn();
    const onOpenProject = vi.fn();
    const onReconnectProject = vi.fn();
    const onRenameProject = vi.fn();
    const onRemoveProject = vi.fn();

    render(
      <LanguageProvider>
        <ProjectLibraryPanel
          projects={projects}
          suggestedLocationLabel="DataForgeProjects"
          busy={false}
          backendReady
          onCreateProject={onCreateProject}
          onOpenExisting={vi.fn()}
          onOpenProject={onOpenProject}
          onReconnectProject={onReconnectProject}
          onRenameProject={onRenameProject}
          onRemoveProject={onRemoveProject}
        />
      </LanguageProvider>,
    );

    // Quick create requires only name + folder location (no model/GPU/account/domain inputs).
    fireEvent.click(screen.getByTestId("project-create-btn"));
    const nameInput = screen.getByTestId("project-create-name-input");
    fireEvent.change(nameInput, { target: { value: "bad/path" } });
    fireEvent.click(screen.getByTestId("project-create-submit-btn"));
    expect(screen.getByRole("alert")).toHaveTextContent("valid project name");
    expect(onCreateProject).not.toHaveBeenCalled();

    fireEvent.change(nameInput, { target: { value: "Dịch phụ đề anime" } });
    fireEvent.click(screen.getByTestId("project-create-submit-btn"));
    expect(onCreateProject).toHaveBeenCalledWith("Dịch phụ đề anime", true);

    // Arrow key navigation & Enter on detached project triggers reconnect.
    const rows = screen.getAllByTestId("project-library-item");
    rows[0].focus();
    fireEvent.keyDown(rows[0], { key: "ArrowDown" });
    expect(document.activeElement).toBe(rows[1]);
    fireEvent.keyDown(rows[1], { key: "ArrowUp" });
    expect(document.activeElement).toBe(rows[0]);
    fireEvent.keyDown(rows[0], { key: "Enter" });
    expect(onOpenProject).toHaveBeenCalledWith("ws-9");

    const detachedRow = rows.find((el) => el.getAttribute("data-project-id") === "ws-6")!;
    expect(within(detachedRow).getByTestId("project-status-badge")).toHaveTextContent("Needs reconnect");
    detachedRow.focus();
    fireEvent.keyDown(detachedRow, { key: "Enter" });
    expect(onReconnectProject).toHaveBeenCalledWith("ws-6");

    // Inline rename works cleanly.
    fireEvent.click(within(detachedRow).getByTestId("project-rename-btn"));
    const renameInput = within(detachedRow).getByTestId("project-rename-input");
    fireEvent.change(renameInput, { target: { value: "Tên dự án mới" } });
    fireEvent.click(within(detachedRow).getByTestId("project-rename-save-btn"));
    expect(onRenameProject).toHaveBeenCalledWith("ws-6", "Tên dự án mới");

    // Remove from library invokes handler without deleting disk files.
    fireEvent.click(within(detachedRow).getByTestId("project-remove-btn"));
    expect(onRemoveProject).toHaveBeenCalledWith("ws-6");
  });

  it("renders Vietnamese labels and manual open fallback when index is degraded", () => {
    window.localStorage.setItem(languageKey, "vi");
    const onOpenExisting = vi.fn();

    render(
      <LanguageProvider>
        <ProjectLibraryPanel
          projects={makeEightPlusProjects().slice(0, 4)}
          indexDegraded
          busy={false}
          backendReady
          onCreateProject={vi.fn()}
          onOpenExisting={onOpenExisting}
          onOpenProject={vi.fn()}
          onReconnectProject={vi.fn()}
          onRenameProject={vi.fn()}
          onRemoveProject={vi.fn()}
        />
      </LanguageProvider>,
    );

    expect(screen.getByText("Thư viện dự án")).toBeInTheDocument();
    expect(screen.getByTestId("project-create-btn")).toHaveTextContent("Tạo dự án");
    expect(screen.getByTestId("project-open-existing-btn")).toHaveTextContent("Mở dự án có sẵn");
    expect(screen.getByText("Cần kết nối lại")).toBeInTheDocument();
    expect(screen.getByText("Kết nối lại thư mục")).toBeInTheDocument();
    expect(screen.getAllByText("Xóa khỏi thư viện")).toHaveLength(4);

    const alert = screen.getByTestId("project-index-degraded-alert");
    fireEvent.click(within(alert).getByTestId("project-manual-open-btn"));
    expect(onOpenExisting).toHaveBeenCalledTimes(1);
  });

  it("routes returning users straight to project library and opens empty project on the import step", async () => {
    let activeProjectId: string | null = null;
    invokeMock.mockImplementation(async (command: string, args?: Record<string, unknown>) => {
      if (command === "initialize_backend" || command === "backend_status") {
        return { state: "connected", diagnostic: null };
      }
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") {
        return activeProjectId
          ? { state: "valid", displayName: "Dịch giao diện EN–VI" }
          : { state: "not_selected" };
      }
      if (command === "workspace_recent") return { workspaces: [] };
      if (command === "project_library_list") {
        return {
          projects: makeEightPlusProjects().map((p) => ({
            ...p,
            active: p.id === activeProjectId,
          })),
          indexDegraded: false,
          suggestedLocationLabel: "DataForgeProjects",
        };
      }
      if (command === "project_library_open") {
        activeProjectId = String(args?.id ?? "");
        return { state: "valid", displayName: "Dịch giao diện EN–VI" };
      }
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "dataset_list") return { datasets: [], nextCursor: "", end: true, limit: 20 };
      if (command === "review_list") return { items: [], nextCursor: "", end: true, limit: 20 };
      if (command === "profile_list") return { profiles: [{ id: "text", available: true, reason: null }] };
      return undefined;
    });

    render(<App />);
    const library = await screen.findByTestId("project-library");
    expect(within(library).getAllByTestId("project-library-item")).toHaveLength(9);

    fireEvent.change(screen.getByTestId("project-library-search"), { target: { value: "giao dien" } });
    fireEvent.click(within(library).getByTestId("project-open-btn"));

    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("project_library_open", { id: "ws-1" }));
    await waitFor(() => expect(window.location.hash).toBe("#/data?tab=import"));
  });
});
