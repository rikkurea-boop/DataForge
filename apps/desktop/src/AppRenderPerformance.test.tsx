import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import App from "./App";
import { resetWorkbenchBus } from "./workbenchBus";

const { invokeMock, renderPage } = vi.hoisted(() => ({ invokeMock: vi.fn(), renderPage: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));
vi.mock("./DatasetReviewPages", async () => {
  const { useI18n } = await import("./i18n");
  function Page({ ready }: { ready: boolean }) {
    const { t } = useI18n();
    renderPage(ready);
    return <p data-testid="page">{t("nav.datasets")}</p>;
  }
  return { DatasetsPage: Page, ReviewPage: Page, HomeDataSummary: Page };
});
vi.mock("./D5Pages", async () => {
  const { useI18n } = await import("./i18n");
  function Page({ ready }: { ready: boolean }) {
    const { t } = useI18n();
    renderPage(ready);
    return <p data-testid="page">{t("nav.datasets")}</p>;
  }
  return { SearchPage: Page, ExportPage: Page, DiagnosticsPage: () => null };
});

beforeEach(() => {
  resetWorkbenchBus(); renderPage.mockClear();
  const storage = new Map<string, string>();
  Object.defineProperty(window, "localStorage", { configurable: true, value: {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, value),
    removeItem: (key: string) => storage.delete(key),
  } });
  window.localStorage.setItem("dataforge.desktop.uiMode", "pro");
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "initialize_backend") return { state: "connected", diagnostic: null };
    if (command === "workspace_check") return { state: "valid", workspaceId: "ws", displayName: "workspace" };
    if (command === "workspace_recent") return { workspaces: [] };
    if (command === "job_list_recent") return { jobs: [] };
    return {};
  });
});
afterEach(() => { cleanup(); resetWorkbenchBus(); });

it.each(["datasets", "review", "search", "export", "home"])(
  "isolates %s from shell state changes while keeping language updates live", async (route) => {
    window.location.hash = `#/${route}`;
    render(<App />);
    await screen.findByTestId("page");
    await waitFor(() => expect(renderPage).toHaveBeenLastCalledWith(true));
    renderPage.mockClear();
    fireEvent.click(screen.getByRole("button", { name: "Toggle sidebar" }));
    expect(renderPage).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Switch language" }));
    expect(screen.getByTestId("page")).toHaveTextContent("Bộ dữ liệu");
    expect(renderPage).toHaveBeenCalled();
  },
);
