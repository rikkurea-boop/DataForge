import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import type { ProjectLibraryItem, WorkspaceResult } from "./desktopIpc";

const invokeMock = vi.fn();

vi.mock("@tauri-apps/api/core", () => ({
  invoke: (command: string, args?: unknown) => invokeMock(command, args),
}));
vi.mock("@tauri-apps/api/event", () => ({
  listen: vi.fn(async () => () => undefined),
}));

const VALID_WS: WorkspaceResult = {
  state: "valid",
  workspaceId: "ws-simple-1",
  projectId: "proj-simple-11111111",
  displayName: "Simple Demo Project",
};

const LIBRARY_ITEMS: ProjectLibraryItem[] = [
  {
    id: "ws-simple-1",
    projectId: "proj-simple-11111111",
    displayName: "Simple Demo Project",
    active: true,
    lastOpenedAt: "2026-12-29T04:00:00Z",
    status: "ready",
  },
];

function createStorageMock() {
  const store = new Map<string, string>();
  return {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => store.set(key, String(value)),
    removeItem: (key: string) => store.delete(key),
    clear: () => store.clear(),
    key: (index: number) => [...store.keys()][index] ?? null,
    get length() {
      return store.size;
    },
  };
}

describe("Dual-Mode UI (Simple Mode default <-> Pro Mode) & All-in-One AutoForge", () => {
  beforeEach(() => {
    invokeMock.mockReset();
    Object.defineProperty(window, "__TAURI_INTERNALS__", { configurable: true, value: {} });
    Object.defineProperty(window, "localStorage", { configurable: true, value: createStorageMock() });
    window.location.hash = "#/home";
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
  });

  function installHandlers(opts: { colabClientId?: string; localServeLoaded?: boolean } = {}) {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "backend_initialize") return { state: "connected", diagnostic: null };
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "2.0.0" };
      if (command === "workspace_check") return VALID_WS;
      if (command === "workspace_recent") return { workspaces: [{ id: "ws-simple-1", displayName: "Simple Demo Project", active: true }] };
      if (command === "project_library_list") return { projects: LIBRARY_ITEMS, indexDegraded: false };
      if (command === "project_library_open") return VALID_WS;
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "plugin_list") return { plugins: [], developerMode: false, capabilities: [] };
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["Qwen/Qwen2.5-3B-Instruct"],
          colab: {
            connected: false,
            execution_mode: "local",
            default_spec: "gpu_t4",
            client_id: opts.colabClientId ?? "",
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
          },
          datasets: [{ manifestArtifactId: "ds-1", displayName: "Demo SFT", counts: { accepted: 12 } }],
          counts: { datasets: 1, pairs: 0, vectors: 0, runs: 0 },
          vectors: [],
          runs: [],
        };
      }
      if (command === "studio_colab_specs") return { specs: [], source: "cached_catalog" };
      if (command === "studio_pairs_list") return { pairs: [] };
      if (command === "studio_local_probe") {
        return {
          os: "Darwin",
          apple_silicon: true,
          accelerator: "mps",
          system_ram_gb: 16,
          cuda_vram_gb: 0,
          cuda_free_vram_gb: 0,
          disk_free_gb: 120,
          finetune_ready: false,
          mlx_ready: false,
          steering_ready: true,
          streaming_surgery_ready: true,
          tier_recommendations: [],
        };
      }
      if (command === "local_serve_status") {
        return {
          runtimeAvailable: true,
          loaded: Boolean(opts.localServeLoaded),
          ownerEpoch: 1,
          listenerEpoch: null,
          snapshotId: null,
          model: opts.localServeLoaded ? "plamo3-2b-v4" : null,
          contextTokens: 2048,
          residentBytes: null,
          pssBytes: null,
          rssBytes: null,
          vramBytes: null,
          httpServing: false,
          httpPort: null,
          activeProfiles: 0,
          chatActive: false,
        };
      }
      if (command === "local_serve_unload") {
        return { ownerEpoch: 1, ticket: 1, workerExited: true, portClosed: true, invalidated: true };
      }
      if (command === "studio_colab_login") {
        return { connected: false, client_id: opts.colabClientId ?? "" };
      }
      if (command === "studio_colab_configure") return {};
      if (command === "shutdown_backend") return undefined;
      return {};
    });
  }

  it("opens in Simple Mode by default, shows only Project Library on Home, and jumps straight to AutoForge on project open", async () => {
    installHandlers();
    render(<App />);

    const simpleBtn = await screen.findByTestId("ui-mode-simple");
    expect(simpleBtn).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("ui-mode-pro")).toHaveAttribute("aria-pressed", "false");
    expect(document.querySelector(".statusbar [data-testid='ui-mode-toggle']")).not.toBeNull();
    expect(document.querySelector(".topbar-right [data-testid='ui-mode-toggle']")).toBeNull();

    // Sidebar exposes 6 Simple Mode links and hides Pro-only Data Hub, Eval Lab, and Forge Impact
    const nav = screen.getByRole("navigation", { name: "Main navigation" });
    const navLinks = within(nav).getAllByRole("link");
    expect(navLinks).toHaveLength(6);
    expect(navLinks.map((a) => a.getAttribute("href"))).toEqual([
      "#/home",
      "#/studio",
      "#/research",
      "#/local-ai",
      "#/diagnostics",
      "#/settings",
    ]);
    expect(within(nav).queryByRole("link", { name: /Data/i })).not.toBeInTheDocument();
    expect(within(nav).queryByRole("link", { name: /Eval/i })).not.toBeInTheDocument();
    expect(within(nav).queryByRole("link", { name: /Impact/i })).not.toBeInTheDocument();

    // Home displays ONLY Project Library (no KPI grid or "Choose where to begin")
    expect(await screen.findByTestId("simple-home")).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Choose where to begin" })).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Workspace metrics")).not.toBeInTheDocument();

    // Opening a project routes directly to AutoForge (#/studio)
    const openBtn = await screen.findByRole("button", { name: /^(Open|Continue)$/ });
    fireEvent.click(openBtn);
    await waitFor(() => expect(window.location.hash).toBe("#/studio"));
    expect(await screen.findByTestId("simple-autoforge-page")).toBeInTheDocument();
    expect(screen.getByTestId("autoforge-stage-panel-dataset_audit")).toBeInTheDocument();
  });

  it("runs hardware probe + GPU status check on Stage 2 click, releases GPU, and launches 1-click Colab web without Client ID", async () => {
    installHandlers({ localServeLoaded: true, colabClientId: "" });
    const openSpy = vi.spyOn(window, "open").mockImplementation(() => null);
    window.location.hash = "#/studio";

    render(<App />);
    await screen.findByTestId("simple-autoforge-page");

    // Click merged Stage 2 (Hardware & GPU Release)
    fireEvent.click(screen.getByTestId("autoforge-stage-hardware_preflight"));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_local_probe", expect.anything()));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("local_serve_status", undefined));

    // Shows loaded Local AI GPU status and Release GPU button works
    await waitFor(() => expect(screen.getByTestId("autoforge-gpu-bar")).toHaveTextContent("plamo3-2b-v4"));
    fireEvent.click(screen.getByTestId("autoforge-release-gpu-btn"));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("local_serve_unload", undefined));

    // Switch to GPU Cloud -> Google Colab (no Client ID saved -> 1-click opens colab.research.google.com)
    fireEvent.click(screen.getByRole("tab", { name: /Cloud/i }));
    fireEvent.click(await screen.findByTestId("cloud-provider-colab"));
    const oneClickBtn = await screen.findByTestId("autoforge-colab-oneclick-btn");
    fireEvent.click(oneClickBtn);
    expect(openSpy).toHaveBeenCalledWith("https://colab.research.google.com/", "_blank", "noopener,noreferrer");
  });

  it("calls studio_colab_login directly when Google Colab is clicked with a saved OAuth Client ID", async () => {
    installHandlers({ colabClientId: "12345-test.apps.googleusercontent.com" });
    window.location.hash = "#/studio";

    render(<App />);
    await screen.findByTestId("simple-autoforge-page");

    fireEvent.click(screen.getByTestId("autoforge-stage-hardware_preflight"));
    fireEvent.click(await screen.findByRole("tab", { name: /Cloud/i }));
    fireEvent.click(await screen.findByTestId("cloud-provider-colab"));

    await waitFor(() =>
      expect(invokeMock).toHaveBeenCalledWith("studio_colab_login", {
        clientId: "12345-test.apps.googleusercontent.com",
        pickClientFile: false,
      }),
    );
  });

  it("switches to full 9-link Pro Mode and persists uiMode to localStorage", async () => {
    installHandlers();
    render(<App />);

    await screen.findByTestId("simple-home");
    fireEvent.click(screen.getByTestId("ui-mode-pro"));

    await waitFor(() => expect(window.localStorage.getItem("dataforge.desktop.uiMode")).toBe("pro"));
    const nav = screen.getByRole("navigation", { name: "Main navigation" });
    expect(within(nav).getAllByRole("link")).toHaveLength(9);
    expect(screen.getByRole("region", { name: "Choose where to begin" })).toBeInTheDocument();
  });

  it("allows navigating directly to Paper2Exec, Local AI, Setup, and Settings in Simple Mode", async () => {
    installHandlers();
    window.location.hash = "#/research";
    render(<App />);

    expect(await screen.findByRole("heading", { level: 1, name: /Paper2Exec/i })).toBeInTheDocument();
    const nav = screen.getByRole("navigation", { name: "Main navigation" });

    fireEvent.click(within(nav).getByRole("link", { name: /Local AI/i }));
    await waitFor(() => expect(window.location.hash).toBe("#/local-ai"));

    fireEvent.click(within(nav).getByRole("link", { name: /Setup/i }));
    await waitFor(() => expect(window.location.hash).toBe("#/diagnostics"));

    fireEvent.click(within(nav).getByRole("link", { name: /Settings/i }));
    await waitFor(() => expect(window.location.hash).toBe("#/settings"));
  });

  it("redirects Pro-only routes to AutoForge on Pro -> Simple while preserving shared routes", async () => {
    installHandlers();
    window.localStorage.setItem("dataforge.desktop.uiMode", "pro");
    window.location.hash = "#/data";
    render(<App />);

    await screen.findByTestId("ui-mode-simple");
    fireEvent.click(screen.getByTestId("ui-mode-simple"));

    await waitFor(() => expect(window.location.hash).toBe("#/studio"));
    expect(await screen.findByTestId("simple-autoforge-page")).toBeInTheDocument();

    // Switch back to Pro, open Paper2Exec (shared route), switch to Simple -> preserved
    fireEvent.click(screen.getByTestId("ui-mode-pro"));
    await waitFor(() => expect(screen.getByTestId("ui-mode-pro")).toHaveAttribute("aria-pressed", "true"));
    const nav = screen.getByRole("navigation", { name: "Main navigation" });
    fireEvent.click(within(nav).getByRole("link", { name: /Paper2Exec/i }));
    await waitFor(() => expect(window.location.hash).toBe("#/research"));

    fireEvent.click(screen.getByTestId("ui-mode-simple"));
    await waitFor(() => expect(screen.getByTestId("ui-mode-simple")).toHaveAttribute("aria-pressed", "true"));
    expect(window.location.hash).toBe("#/research");
  });
});
