import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BackendStatus, JobDetail, PluginView } from "./desktopIpc";
import App, { openTabsKey, routes, sidebarCollapsedKey, themeKey } from "./App";
import { ErrorBoundary } from "./ErrorBoundary";
import { languageKey } from "./i18n";
import { appendOutput, dispatchAgentSync, pushToast, resetWorkbenchBus } from "./workbenchBus";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

const connected: BackendStatus = { state: "connected", diagnostic: null };
const validWorkspace = { state: "valid", displayName: "df-work" } as const;
const capabilityStatuses = (documentsReady = false) => [
  { id: "documents", state: documentsReady ? "READY" : "NOT_INSTALLED", formats: [".pdf", ".docx", ".pptx"], ocrEnabled: false, reason: documentsReady ? null : "runtime_required", fingerprint: null },
  { id: "media", state: "READY", formats: [".wav", ".mp4"], ocrEnabled: false, reason: null, fingerprint: "ffmpeg-runtime:sha256:test" },
  { id: "asr", state: "MODEL_REQUIRED", formats: [], ocrEnabled: false, reason: "model_required", fingerprint: null },
  { id: "text", state: "READY", formats: [".txt", ".md"], ocrEnabled: false, reason: null, fingerprint: null },
  { id: "subtitle", state: "READY", formats: [".srt"], ocrEnabled: false, reason: null, fingerprint: null },
];

function job(state = "RUNNING", canCancel = true): JobDetail {
  return {
    jobId: "m8-job:sha256:abc123",
    state,
    stateVersion: 2,
    expectedTaskCount: 1,
    expectedTaskSetHash: "sha256:task-set",
    retryPolicyId: "m8-default-v1",
    counts: { PENDING: 0, RUNNING: 1, SUCCEEDED: 0, RETRYABLE: 0, FAILED: 0, CANCELLED: 0 },
    metrics: { task_retryable: 0 },
    tasksTruncated: false,
    tasks: [{
      taskId: "task-1", taskKind: "SOURCE_PROFILE", state: "RUNNING", stateVersion: 2,
      attemptCount: 1, attemptOutcomes: { RUNNING: 1 }, runId: "run-1", diagnosticCode: null,
    }],
    createdAt: "2026-10-05T09:00:00Z",
    updatedAt: "2026-10-05T09:01:00Z",
    canCancel,
    canResume: false,
    canRetry: false,
  };
}

describe("DataForge desktop D3 product journey", () => {
  beforeEach(() => {
    resetWorkbenchBus();
    invokeMock.mockReset();
    invokeMock.mockImplementation(async (command: string, payload?: { url?: string }) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return { state: "not_selected" };
      if (command === "workspace_select") return validWorkspace;
      if (command === "workspace_init") return { ...validWorkspace, created: true };
      if (command === "source_select_file") return { displayName: "lesson.txt", suffix: ".txt", sizeBytes: 18 };
      if (command === "profile_list") return { profiles: [{ id: "text", available: true, reason: null }] };
      if (command === "profile_list_for_suffix") return { profiles: [{ id: "text", available: true, reason: null }] };
      if (command === "plugin_list") return { plugins: [], developer_mode: false, capabilities: capabilityStatuses() };
      if (command === "source_url_inspect") return {
        canonicalUrl: payload?.url ?? "https://example.org/lesson.txt", finalUrl: payload?.url ?? "https://example.org/lesson.txt",
        urlClass: "DIRECT_FILE", pluginId: "dataforge-plugin-direct-url", pluginVersion: "1.0.0",
        permissions: ["network", "plugin_storage"], logicalSuffix: ".txt", contentType: "text/plain", contentLength: 18,
      };
      if (command === "source_url_ingest") return {
        sourceAssetId: "source:url-asset", materializationId: "url-materialization",
        artifactId: "url-artifact", contentHash: "sha256:url-content", logicalSuffix: ".txt", reused: false,
      };
      if (command === "source_ingest_file") return {
        sourceAssetId: "source:sha256:asset", materializationId: "materialization-1",
        artifactId: "artifact-1", contentHash: "sha256:content", logicalSuffix: ".txt", reused: false,
      };
      if (command === "job_submit") return { jobId: "m8-job:sha256:abc123", reused: false, state: "QUEUED", expectedTaskCount: 1 };
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "shutdown_backend") return undefined;
      throw new Error("unexpected fixed desktop command");
    });
    const store = new Map<string, string>();
    Object.defineProperty(window, "localStorage", {
      configurable: true,
      value: {
        getItem: (key: string) => store.get(key) ?? null,
        setItem: (key: string, value: string) => store.set(key, String(value)),
        removeItem: (key: string) => store.delete(key),
        clear: () => store.clear(),
        key: (index: number) => [...store.keys()][index] ?? null,
        get length() { return store.size; },
      },
    });
    window.location.hash = "#/home";
  });

  afterEach(() => {
    cleanup();
    document.documentElement.removeAttribute("data-theme");
  });

  it("keeps all routes reachable and starts first-run onboarding without hiding live service state", async () => {
    render(<App />);
    const navigation = screen.getByRole("navigation", { name: "Main navigation" });
    for (const route of routes) expect(within(navigation).getByRole("link", { name: route.label })).toHaveAttribute("href", `#/${route.id}`);
    expect(navigation.querySelectorAll("a")).toHaveLength(11);
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Local engine"));
    expect(document.querySelector(".statusbar-workspace")).toHaveTextContent("No folder");
    expect(screen.getByRole("heading", { name: "Welcome to DataForge" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Get started" })).toBeEnabled();
    expect(screen.getByText(/optional document and media tools/i)).toBeInTheDocument();
    expect(screen.queryByText(/M8|SQLite|ArtifactStore|DF\d{3}/)).not.toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Recent work" })).not.toBeInTheDocument();
  });

  it("shows the backend version, clears it on disconnect and updates it on reconnect", async () => {
    const fallback = invokeMock.getMockImplementation()!;
    let version = " 0.7.0 ";
    invokeMock.mockImplementation(async (command: string) => {
      if (command !== "health_ping") return fallback(command);
      if (!version) throw new Error("backend went offline");
      return { state: "healthy", dataforgeVersion: version };
    });
    window.location.hash = "#/sources";
    vi.useFakeTimers();
    try {
      await act(async () => { render(<App />); });
      const versionLabel = document.querySelector(".statusbar-version");
      expect(versionLabel).toHaveTextContent(/^DataForge 0\.7\.0$/);

      version = "";
      await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
      expect(versionLabel).toHaveTextContent(/^DataForge$/);

      version = "0.7.1";
      await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
      expect(versionLabel).toHaveTextContent(/^DataForge 0\.7\.1$/);
    } finally {
      cleanup();
      vi.useRealTimers();
    }
  });

  it("uses explicit workspace initialization instead of creating it on selection", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return { state: "not_selected" };
      if (command === "workspace_select") return { state: "missing", displayName: "new-work" };
      if (command === "workspace_init") return { ...validWorkspace, created: true };
      if (command === "job_list_recent") return { jobs: [] };
      return undefined;
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Get started" }));
    fireEvent.click(await screen.findByRole("button", { name: "Choose a folder for a new workspace" }));
    expect(await screen.findByRole("button", { name: "Create workspace in this folder" })).toBeInTheDocument();
    expect(invokeMock).not.toHaveBeenCalledWith("workspace_init", undefined);
    fireEvent.click(screen.getByRole("button", { name: "Create workspace in this folder" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("workspace_init", undefined));
  });

  it("opens existing workspaces separately and focuses onboarding steps for keyboard users", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Get started" }));
    const title = await screen.findByRole("heading", { name: "Choose a workspace", level: 1 });
    await waitFor(() => expect(document.activeElement).toBe(title));
    fireEvent.click(screen.getByRole("button", { name: "Open existing workspace" }));
    expect(await screen.findByRole("heading", { name: "System check", level: 1 })).toBeInTheDocument();
    expect(screen.getByText("Local service connected")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("link", { name: "View system status" }));
    expect(await screen.findByRole("heading", { name: "Diagnostics", level: 1 })).toBeInTheDocument();
  });

  it("selects one local file, shows the available profile, and submits through the existing backend", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Get started" }));
    fireEvent.click(await screen.findByRole("button", { name: "Open existing workspace" }));
    await waitFor(() => expect(document.querySelector(".statusbar-workspace")).toHaveTextContent("df-work"));
    fireEvent.click(await screen.findByRole("button", { name: "Open DataForge" }));
    fireEvent.click(screen.getByRole("link", { name: "Import" }));
    fireEvent.click(await screen.findByRole("button", { name: "Choose file" }));
    expect(await screen.findByText(/lesson\.txt/)).toBeInTheDocument();
    expect(await screen.findByRole("radio", { name: /Text and Markdown/ })).toBeChecked();
    expect(screen.queryByText(/\/Users\//)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Import data and start" }));
    await screen.findByRole("heading", { name: "Jobs", level: 1 });
    expect(await screen.findByText("Source ready")).toBeInTheDocument();
    expect(screen.getByText("source:sha256:asset").closest("details")).not.toHaveAttribute("open");
    expect(invokeMock).toHaveBeenCalledWith("source_ingest_file", undefined);
    expect(invokeMock).toHaveBeenCalledWith("job_submit", {
      materializationId: "materialization-1", profile: "text",
    });
  });

  it("only analyzes a URL after an explicit click and requires re-analysis after URL edits", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Get started" }));
    fireEvent.click(await screen.findByRole("button", { name: "Open existing workspace" }));
    await waitFor(() => expect(document.querySelector(".statusbar-workspace")).toHaveTextContent("df-work"));
    fireEvent.click(await screen.findByRole("button", { name: "Open DataForge" }));
    fireEvent.click(screen.getByRole("link", { name: "Import" }));

    const urlInput = await screen.findByRole("textbox", { name: "Public web address" });
    fireEvent.change(urlInput, { target: { value: "https://example.org/lesson.txt" } });
    expect(invokeMock).not.toHaveBeenCalledWith("source_url_inspect", expect.anything());

    fireEvent.click(screen.getByRole("button", { name: "Analyze URL" }));
    expect(await screen.findByText("Selected plugin: dataforge-plugin-direct-url · version 1.0.0")).toBeInTheDocument();
    expect(screen.getByText("Requested permissions: network, plugin_storage")).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /Text and Markdown/ })).toBeChecked();

    fireEvent.change(urlInput, { target: { value: "https://example.org/other.txt" } });
    expect(screen.queryByText(/Selected plugin:/)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Import this address and start" })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Analyze URL" }));
    await screen.findByText("Supported direct text file found");
    fireEvent.click(screen.getByRole("button", { name: "Import this address and start" }));
    await screen.findByRole("heading", { name: "Jobs", level: 1 });
    expect(invokeMock).toHaveBeenCalledWith("source_url_ingest", { url: "https://example.org/other.txt" });
    expect(invokeMock).toHaveBeenCalledWith("job_submit", {
      materializationId: "url-materialization", profile: "text",
    });
  });

  it("keeps reusable local ingestion separate from URLs and resets it for a new file selection", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Get started" }));
    fireEvent.click(await screen.findByRole("button", { name: "Open existing workspace" }));
    await waitFor(() => expect(document.querySelector(".statusbar-workspace")).toHaveTextContent("df-work"));
    fireEvent.click(await screen.findByRole("button", { name: "Open DataForge" }));
    fireEvent.click(screen.getByRole("link", { name: "Import" }));
    fireEvent.click(await screen.findByRole("button", { name: "Choose file" }));
    await screen.findByText(/lesson\.txt/);
    const importFile = async () => {
      fireEvent.click(screen.getByRole("button", { name: "Import data and start" }));
      await screen.findByRole("heading", { name: "Jobs", level: 1 });
      fireEvent.click(screen.getByRole("link", { name: "Import" }));
      await screen.findByRole("button", { name: "Import data and start" });
    };
    const input = screen.getByRole("textbox", { name: "Public web address" });
    fireEvent.change(input, { target: { value: "https://example.org/lesson.txt" } });
    fireEvent.click(screen.getByRole("button", { name: "Analyze URL" }));
    await screen.findByText("Supported direct text file found");
    fireEvent.click(screen.getByRole("button", { name: "Import this address and start" }));
    await screen.findByRole("heading", { name: "Jobs", level: 1 });
    fireEvent.click(screen.getByRole("link", { name: "Import" }));
    await screen.findByRole("button", { name: "Import data and start" });
    await importFile();
    await importFile();
    expect(invokeMock.mock.calls.filter(([command]) => command === "source_ingest_file")).toHaveLength(1);
    expect(invokeMock.mock.calls.filter(([command]) => command === "job_submit").map(([, payload]) => payload.materializationId))
      .toEqual(["url-materialization", "materialization-1", "materialization-1"]);
    // A freshly selected object represents a new host selection, even with identical display metadata.
    fireEvent.click(screen.getByRole("button", { name: "Choose file" }));
    await waitFor(() => expect(screen.queryByText("Source prepared")).not.toBeInTheDocument());
    await importFile();
    expect(invokeMock.mock.calls.filter(([command]) => command === "source_ingest_file")).toHaveLength(2);
  });

  it("shows understandable job states and keeps internal identifiers behind technical details", async () => {
    let currentJob = job();
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "job_list_recent") return { jobs: [currentJob] };
      if (command === "job_cancel") {
        currentJob = job("CANCELLING", false);
        return currentJob;
      }
      return undefined;
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("link", { name: "Jobs" }));
    await screen.findByRole("heading", { name: "Jobs", level: 1 });
    expect(screen.getByText("Running")).toBeInTheDocument();
    expect(screen.getByText("m8-job:sha256:abc123").closest("details")).not.toHaveAttribute("open");
    for (const state of screen.getAllByText("RUNNING")) expect(state.closest("details")).not.toHaveAttribute("open");
    expect(screen.getByRole("button", { name: "Cancel" })).toBeEnabled();
    expect(screen.queryByText(/\d+%/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(await screen.findByText("Stopping")).toBeInTheDocument();
    for (const state of screen.getAllByText("CANCELLING")) expect(state.closest("details")).not.toHaveAttribute("open");
    expect(screen.queryByRole("button", { name: "Cancel" })).not.toBeInTheDocument();
  });

  it("renders the canonical COMPLETE job state as Completed", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "job_list_recent") return { jobs: [job("COMPLETE", false)] };
      return undefined;
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("link", { name: "Jobs" }));
    expect(await screen.findByText("Completed")).toBeInTheDocument();
    expect(screen.queryByText("Status unavailable")).not.toBeInTheDocument();
    expect(screen.getByText("COMPLETE").closest("details")).not.toHaveAttribute("open");
  });

  it("shows capability status from the shared registry and gates runtime installation on consent", async () => {
    let documentsReady = false;
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "plugin_list") return { plugins: [], developer_mode: false, capabilities: capabilityStatuses(documentsReady) };
      if (command === "plugin_capability_install") { documentsReady = true; return { install_id: "987e6543-e21b-45d3-a456-426614174000", state: "PREPARING", capability: "documents" }; }
      if (command === "plugin_install_status") return { install_id: "987e6543-e21b-45d3-a456-426614174000", state: "READY", plugin: null, error_code: null, capability: "documents" };
      return undefined;
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("link", { name: "Settings" }));
    expect(await screen.findByRole("heading", { name: "Plugins & Capabilities" })).toBeInTheDocument();
    expect(screen.getByText("Not installed")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Install Document Support" }));
    expect(screen.getByText(/OCR remains off/i)).toBeInTheDocument();
    expect(screen.getByText(/Docling 2\.129\.0/i)).toBeInTheDocument();
    expect(screen.getByText(/per-user isolated environment/i)).toBeInTheDocument();
    expect(screen.getByText(/No app restart is required/i)).toBeInTheDocument();
    expect(screen.getByText(/no exact size is estimated before download/i)).toBeInTheDocument();
    expect(invokeMock).not.toHaveBeenCalledWith("plugin_capability_install", expect.anything());
    fireEvent.click(screen.getByLabelText("I approve downloading the specified package versions and compatible dependencies locally."));
    fireEvent.click(screen.getByRole("button", { name: "Install selected runtime" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("plugin_capability_install", { capability: "documents", networkConsent: true }));
    expect(await screen.findByText("Ready")).toBeInTheDocument();
    expect(await screen.findByText(/runtime is installed in its isolated environment/i)).toBeInTheDocument();
  });

  it("keeps the safe install summary and shows bounded troubleshooting details separately", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "plugin_list") return { plugins: [], developer_mode: false, capabilities: capabilityStatuses(false) };
      if (command === "plugin_capability_install") return { install_id: "987e6543-e21b-45d3-a456-426614174000", state: "PREPARING", capability: "documents" };
      if (command === "plugin_install_status") return {
        install_id: "987e6543-e21b-45d3-a456-426614174000",
        state: "FAILED",
        plugin: null,
        error_code: "DF910",
        capability: "documents",
        technical_detail: "stage=DOWNLOADING; operation=download; exit_code=23\nstderr: package-stderr-sentinel\nAuthorization: <redacted>\ntoken=<redacted>",
      };
      return undefined;
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("link", { name: "Settings" }));
    fireEvent.click(await screen.findByRole("button", { name: "Install Document Support" }));
    fireEvent.click(screen.getByLabelText("I approve downloading the specified package versions and compatible dependencies locally."));
    fireEvent.click(screen.getByRole("button", { name: "Install selected runtime" }));

    expect(await screen.findByText("Plugin installation failed. Diagnostic code: DF910.")).toBeInTheDocument();
    const summary = await screen.findByText("Technical details for troubleshooting");
    const details = summary.closest("details");
    expect(details).not.toHaveAttribute("open");
    expect(details).toHaveTextContent("stage=DOWNLOADING; operation=download; exit_code=23");
    expect(details).toHaveTextContent("package-stderr-sentinel");
    expect(details).not.toHaveTextContent("credential-sentinel-should-not-escape");
    fireEvent.click(summary);
    expect(details).toHaveAttribute("open");
    expect(screen.getByText(/package-stderr-sentinel/)).toBeVisible();
  });

  it("shows exact community provenance, re-enable action, and pinned dependencies before install", async () => {
    const revision = "a".repeat(40);
    const plugin = {
      id: "community-example",
      name: "Community example",
      version: "1.2.0",
      source: "community",
      revision,
      repository_url: "https://example.org/community-example.git",
      runtime_type: "python",
      trust_class: "COMMUNITY",
      trusted_revision: revision,
      state: "DISABLED",
      enabled: false,
      health: "READY",
      capabilities: ["transform"],
      permissions: ["plugin_storage"],
      permission_semantics: "DECLARED_NOT_OS_ENFORCED",
      execution_boundary: "OUT_OF_PROCESS_NOT_OS_SANDBOXED",
      manifest_sha256: "b".repeat(64),
      tree_sha256: "c".repeat(64),
      dependency_lock_sha256: "d".repeat(64),
      installed_at: "2026-10-09T00:00:00Z",
    };
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "plugin_list") return { plugins: [plugin], developer_mode: true, capabilities: capabilityStatuses() };
      if (command === "plugin_repository_inspect") return {
        status: "READY_TO_REVIEW",
        repository_url: "https://example.org/new-plugin.git",
        revision,
        manifest: {
          plugin_id: "new-plugin", name: "New plugin", version: "1.0.0", plugin_api: 1,
          description: "Fixture", author: "DataForge", license: "MIT", entrypoint: "plugin:handle",
          capabilities: ["transform"], permissions: ["plugin_storage"], platforms: ["macos-arm64"],
          dataforge_compatibility: ">=0.1.0,<0.2.0", source: "community", revision: "release-1",
          dependencies: ["example-lib==2.4.1"], runtime_type: "python",
        },
        manifest_sha256: "b".repeat(64), tree_sha256: "c".repeat(64),
        permission_diff: { added: ["plugin_storage"], removed: [] }, existing_plugin: false,
      };
      return undefined;
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("link", { name: "Settings" }));

    expect(await screen.findByText("Source: community · https://example.org/community-example.git")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Enable" })).toBeInTheDocument();
    expect(screen.getByText("Community status does not mean security audited.")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("HTTPS repository address"), { target: { value: "https://example.org/new-plugin.git" } });
    fireEvent.click(screen.getByRole("button", { name: "Inspect repository" }));
    expect(await screen.findByText("Pinned dependencies: example-lib==2.4.1")).toBeInTheDocument();
    expect(within(screen.getByLabelText("Repository review summary")).getByText("Declared permissions: plugin_storage")).toBeInTheDocument();
    expect(within(screen.getByLabelText("Repository review summary")).getByText(/uses the network/i)).toBeInTheDocument();
    expect(within(screen.getByLabelText("Repository review summary")).getByText(/no exact total is estimated/i)).toBeInTheDocument();
    expect(within(screen.getByLabelText("Repository review summary")).getByText(/No app restart is required/i)).toBeInTheDocument();
  });

  it("runs the exact trusted E4 fixture only after an explicit click through Tauri IPC", async () => {
    const revision = "26034880e4d2359e0c2406ef40754f4ca28e82c4";
    let trustedRevision: string | null = null;
    const plugin: PluginView = {
      id: "dataforge-e4-fixture",
      name: "DataForge E4 Fixture",
      version: "1.0.0",
      source: "community",
      revision,
      repository_url: "https://github.com/rikkurea-boop/dataforge-plugin-fixture-e4",
      runtime_type: "python",
      trust_class: "COMMUNITY",
      trusted_revision: trustedRevision,
      state: "BLOCKED_BY_TRUST",
      enabled: false,
      health: "READY",
      capabilities: ["transform"],
      permissions: [],
      permission_semantics: "DECLARED_NOT_OS_ENFORCED",
      execution_boundary: "OUT_OF_PROCESS_NOT_OS_SANDBOXED",
      manifest_sha256: "b".repeat(64),
      tree_sha256: "c".repeat(64),
      dependency_lock_sha256: "d".repeat(64),
      installed_at: "2026-10-10T00:00:00Z",
    };
    invokeMock.mockImplementation(async (command: string, payload?: { enabled?: boolean }) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "plugin_list") return { plugins: [plugin], developer_mode: true, capabilities: capabilityStatuses() };
      if (command === "plugin_set_enabled") {
        plugin.enabled = payload?.enabled === true;
        plugin.state = plugin.enabled ? "READY" : "DISABLED";
        return { plugin };
      }
      if (command === "plugin_invoke") {
        if (!plugin.enabled) throw { code: "DF903" };
        return { text: "HELLO!" };
      }
      throw new Error(`unexpected fixed desktop command: ${command}`);
    });

    render(<App />);
    fireEvent.click(await screen.findByRole("link", { name: "Settings" }));
    expect(await screen.findByRole("heading", { name: "Settings" })).toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: "Plugins & Capabilities" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Run E4 fixture check" })).not.toBeInTheDocument();
    expect(invokeMock).not.toHaveBeenCalledWith("plugin_invoke", expect.anything());

    trustedRevision = revision;
    plugin.trusted_revision = trustedRevision;
    plugin.state = "READY";
    plugin.enabled = true;
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    const runFixture = await screen.findByRole("button", { name: "Run E4 fixture check" });
    expect(invokeMock).not.toHaveBeenCalledWith("plugin_invoke", expect.anything());

    fireEvent.click(runFixture);

    expect(await screen.findByText('E4 acceptance result: {"text":"HELLO!"}')).toBeInTheDocument();
    expect(invokeMock).toHaveBeenCalledWith("plugin_invoke", {
      pluginId: "dataforge-e4-fixture",
      payload: { text: "hello" },
    });

    fireEvent.click(screen.getByRole("button", { name: "Disable" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("plugin_set_enabled", {
      pluginId: "dataforge-e4-fixture",
      enabled: false,
    }));
    fireEvent.click(screen.getByRole("button", { name: "Run E4 fixture check" }));
    expect(await screen.findByText("DataForge could not complete this local operation. (DF903)")).toBeInTheDocument();
  });

  it("keeps retry/resume actions absent unless canonical read model permits them", async () => {
    const retryable = { ...job("RUNNING", false), canResume: true, canRetry: true };
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "job_list_recent") return { jobs: [retryable] };
      return undefined;
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("link", { name: "Jobs" }));
    expect(await screen.findByRole("button", { name: "Resume" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Retry" })).toBeEnabled();
  });

  it("changes route accessibly and keeps UI-only preferences local", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("link", { name: "Datasets" }));
    const datasetsHeading = await screen.findByRole("heading", { name: "Datasets", level: 1 });
    await waitFor(() => expect(document.activeElement).toBe(datasetsHeading));
    expect(window.location.hash).toBe("#/datasets");
    expect(await screen.findByText("Open a valid workspace so DataForge can read saved manifests.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("link", { name: "Settings" }));
    expect(await screen.findByRole("article", { name: "Appearance" })).toBeInTheDocument();
    expect(screen.getByRole("article", { name: "Application language" })).toBeInTheDocument();
    fireEvent.click(await screen.findByRole("button", { name: /Dark/ }));
    expect(window.localStorage.getItem(themeKey)).toBe("dark");
  });

  it("renders Overview body copy from the selected English or Vietnamese catalog", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "job_list_recent") return { jobs: [] };
      return undefined;
    });

    render(<App />);
    expect(await screen.findByRole("heading", { name: "A calmer place to prepare data.", level: 1 })).toBeInTheDocument();
    expect(await screen.findByText("Workspace ready: df-work")).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("Local engine");
    expect(screen.queryByRole("region", { name: "DataForge status" })).not.toBeInTheDocument();
    expect(screen.getByText("PROCESSING ACTIVITY")).toBeInTheDocument();

    cleanup();
    window.localStorage.setItem(languageKey, "vi");
    window.location.hash = "#/home";
    render(<App />);
    expect(await screen.findByRole("heading", { name: "Nơi gọn gàng để chuẩn bị dữ liệu.", level: 1 })).toBeInTheDocument();
    expect(await screen.findByText("Không gian đã sẵn sàng: df-work")).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("Động cơ cục bộ");
    expect(screen.getByText("HOẠT ĐỘNG XỬ LÝ")).toBeInTheDocument();
    expect(screen.queryByText("Workspace ready: df-work")).not.toBeInTheDocument();
  });

  it("updates Overview language immediately and restores it after app remount", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "job_list_recent") return { jobs: [] };
      return undefined;
    });

    render(<App />);
    expect(await screen.findByRole("heading", { name: "A calmer place to prepare data.", level: 1 })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("link", { name: "Settings" }));
    const languageGroup = await screen.findByRole("group", { name: "Application language" });
    fireEvent.click(within(languageGroup).getByRole("button", { name: /Tiếng Việt/ }));
    await waitFor(() => expect(document.documentElement.lang).toBe("vi"));
    expect(screen.getByRole("group", { name: "Ngôn ngữ ứng dụng" })).toBeInTheDocument();
    fireEvent.click(within(screen.getByRole("navigation", { name: "Điều hướng chính" })).getByRole("link", { name: "Tổng quan" }));
    expect(await screen.findByRole("heading", { name: "Nơi gọn gàng để chuẩn bị dữ liệu.", level: 1 })).toBeInTheDocument();
    expect(screen.queryByText("Workspace ready: df-work")).not.toBeInTheDocument();

    cleanup();
    window.location.hash = "#/home";
    render(<App />);
    expect(await screen.findByRole("heading", { name: "Nơi gọn gàng để chuẩn bị dữ liệu.", level: 1 })).toBeInTheDocument();
    expect(await screen.findByText("Không gian đã sẵn sàng: df-work")).toBeInTheDocument();
    expect(screen.queryByText("Workspace ready: df-work")).not.toBeInTheDocument();
  });

  it("keeps page guides available in both languages and restores the saved language", async () => {
    render(<App />);
    const runGuideMatrix = async (language: "en" | "vi") => {
      const navigationName = language === "en" ? "Main navigation" : "Điều hướng chính";
      const guideButtonName = language === "en" ? "Open page guide" : "Mở hướng dẫn cho trang này";
      const closeButtonName = language === "en" ? "Close guide" : "Đóng hướng dẫn";
      const sectionNames = language === "en"
        ? ["What this page is for", "Before you start", "How to use it", "What to expect", "If something is missing or fails", "What to do next"]
        : ["Trang này dùng để làm gì", "Trước khi bắt đầu", "Cách sử dụng", "Kết quả bạn sẽ thấy", "Nếu thiếu dữ liệu hoặc có lỗi", "Bước tiếp theo"];
      for (const route of routes) {
        const navigation = screen.getByRole("navigation", { name: navigationName });
        const link = navigation.querySelector<HTMLAnchorElement>(`a[href="#/${route.id}"]`);
        expect(link).not.toBeNull();
        fireEvent.click(link!);
        await waitFor(() => expect(link).toHaveAttribute("aria-current", "page"));
        const trigger = await screen.findByRole("button", { name: guideButtonName });
        trigger.focus();
        fireEvent.click(trigger);
        const dialog = await screen.findByRole("dialog");
        for (const name of sectionNames) expect(within(dialog).getByRole("heading", { name, level: 3 })).toBeInTheDocument();
        expect(within(dialog).getAllByRole("listitem").length).toBeGreaterThan(1);
        if (route.id === "home") {
          expect(within(dialog).getByText(language === "en" ? "Import a local file that you want to prepare." : "Nhập tệp trên máy mà bạn muốn chuẩn bị.")).toBeInTheDocument();
        }
        const close = within(dialog).getByRole("button", { name: closeButtonName });
        await waitFor(() => expect(document.activeElement).toBe(close));
        fireEvent.keyDown(document, { key: "Tab" });
        expect(document.activeElement).toBe(close);
        fireEvent.keyDown(document, { key: "Escape" });
        await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
        await waitFor(() => expect(document.activeElement).toBe(trigger));
        expect(window.location.hash).toBe(`#/${route.id}`);
      }
    };

    await runGuideMatrix("en");
    fireEvent.click(screen.getByRole("link", { name: "Settings" }));
    const languageGroup = await screen.findByRole("group", { name: "Application language" });
    expect(within(languageGroup).getByRole("button", { name: /English/ })).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(within(languageGroup).getByRole("button", { name: /Tiếng Việt/ }));
    await waitFor(() => expect(document.documentElement.lang).toBe("vi"));
    expect(window.localStorage.getItem(languageKey)).toBe("vi");
    await runGuideMatrix("vi");

    cleanup();
    render(<App />);
    expect(await screen.findByRole("navigation", { name: "Điều hướng chính" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("link", { name: "Cài đặt" }));
    const restoredLanguageGroup = await screen.findByRole("group", { name: "Ngôn ngữ ứng dụng" });
    expect(within(restoredLanguageGroup).getByRole("button", { name: /Tiếng Việt/ })).toHaveAttribute("aria-pressed", "true");
  }, 15_000);

  it("shows a safe backend diagnostic without exposing its raw fields", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend") return Promise.reject({ code: "DF621", path: "/private/workspace" });
      if (command === "health_ping") return Promise.reject({ code: "DF620" });
      return { state: "not_selected" };
    });
    render(<App />);
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Needs attention"));
    expect(screen.queryByText("DESKTOP_SIDECAR_START_FAILED")).not.toBeInTheDocument();
    expect(screen.queryByText("/private/workspace")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("link", { name: "Diagnostics" }));
    const technicalCode = await screen.findByText("DESKTOP_SIDECAR_START_FAILED");
    expect(technicalCode.closest("details")).not.toHaveAttribute("open");
  });

  it("shows safe plugin runtime phase and bounded capability failure in Diagnostics", async () => {
    const safeDetail = "capability=documents; stage=VERIFYING; operation=read_installed_package_inventory; diagnostic=DF910; cleanup=complete\nverification_category=installed_package_inventory; metadata_operation=read_metadata; distribution=docling-2.129.0; validation_failure=metadata_file_too_large; limit_bytes=65536; error_type=PermissionError; error_text=Permission denied; Authorization: <redacted>";
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "diagnostics_status") return {
        schemaVersion: "dataforge.diagnostics.v1", command: "status", ok: true,
        summary: {}, data: {}, findings: [], findingsTruncated: false,
      };
      if (command === "diagnostics_doctor") return {
        reports: [], capabilities: capabilityStatuses(), safeFixCandidateCount: 0,
        safeFixAvailable: false, safeFixLimit: 10,
      };
      if (command === "plugin_list") return {
        plugins: [], developer_mode: false, capabilities: capabilityStatuses(),
        recent_capability_failure: {
          capability: "documents", error_code: "DF910", technical_detail: safeDetail,
        },
        recent_plugin_failure: {
          plugin_id: "fixture-e4", diagnostic_code: "DF910", phase: "RESPONSE_WAIT",
        },
      };
      return undefined;
    });

    render(<App />);
    fireEvent.click(await screen.findByRole("link", { name: "Diagnostics" }));
    expect(await screen.findByText("Most recent optional-tool installation failure")).toBeInTheDocument();
    expect(screen.getByText("Most recent plugin runtime failure")).toBeInTheDocument();
    expect(screen.getByText("DF910")).toBeInTheDocument();
    expect(screen.getByText("Most recent plugin runtime failure").closest("section")).toHaveTextContent("RESPONSE_WAIT");
    expect(screen.getByText(/Plugin installation failed\. Diagnostic code: DF910\./)).toBeInTheDocument();
    const panel = screen.getByText("Most recent optional-tool installation failure").closest("section");
    const detailsSummary = within(panel!).getByText("Technical details");
    const details = detailsSummary.closest("details");
    expect(details).not.toHaveAttribute("open");
    fireEvent.click(detailsSummary);
    expect(screen.getByText(/verification_category=installed_package_inventory/)).toBeVisible();
    expect(screen.getByText(/validation_failure=metadata_file_too_large/)).toBeVisible();
    expect(screen.getByText(/error_text=Permission denied/)).toBeVisible();
    expect(details).not.toHaveTextContent("credential-sentinel-should-not-escape");
    expect(details).not.toHaveTextContent("fake-diagnostic-secret");
  });

  it("shows distinct ASR install failure phases in technical details", async () => {
    const failures = [
      {
        detail: "capability=asr; stage=INSTALLING; operation=install; diagnostic=DF910; cleanup=complete\nfailure_category=subprocess; exit_code=23",
        marker: "failure_category=subprocess",
      },
      {
        detail: "capability=asr; stage=INSTALLING; operation=install; diagnostic=DF910; cleanup=complete\nverification_category=pip_check; exit_code=1",
        marker: "verification_category=pip_check",
      },
      {
        detail: "capability=asr; stage=INSTALLING; operation=install; diagnostic=DF910; cleanup=complete\nverification_category=import; module=faster_whisper; error_type=ModuleNotFoundError",
        marker: "verification_category=import",
      },
    ];

    for (const failure of failures) {
      invokeMock.mockImplementation(async (command: string) => {
        if (command === "initialize_backend" || command === "backend_status") return connected;
        if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
        if (command === "workspace_check") return validWorkspace;
        if (command === "job_list_recent") return { jobs: [] };
        if (command === "diagnostics_status") return {
          schemaVersion: "dataforge.diagnostics.v1", command: "status", ok: true,
          summary: {}, data: {}, findings: [], findingsTruncated: false,
        };
        if (command === "diagnostics_doctor") return {
          reports: [], capabilities: capabilityStatuses(), safeFixCandidateCount: 0,
          safeFixAvailable: false, safeFixLimit: 10,
        };
        if (command === "plugin_list") return {
          plugins: [], developer_mode: false, capabilities: capabilityStatuses(),
          recent_capability_failure: {
            capability: "asr", error_code: "DF910", technical_detail: failure.detail,
          },
        };
        return undefined;
      });

      const { unmount } = render(<App />);
      fireEvent.click(await screen.findByRole("link", { name: "Diagnostics" }));
      const section = await screen.findByText("Most recent optional-tool installation failure");
      const summary = within(section.closest("section")!).getByText("Technical details");
      fireEvent.click(summary);
      expect(await screen.findByText(new RegExp(failure.marker))).toBeVisible();
      unmount();
    }
  });

  it("browses a deeply verified dataset using bounded backend pages", async () => {
    const manifest = {
      manifestArtifactId: "manifest-1", manifestContentHash: "sha256:manifest", datasetId: "dataset-1",
      manifestSchema: "dataforge.dataset-manifest.json", publishedAt: "2026-10-05T00:00:00Z",
      verificationState: "VALID", diagnosticCode: null, counts: { accepted: 1 },
      splitCounts: { train: 1, validation: 0, test: 0 }, profileId: "source_only", qualityCeiling: "SILVER",
      policies: {}, split: {}, provenance: [], exports: { train: { artifactId: "export-1", contentHash: "sha256:export", recordCount: 1 } },
    };
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "dataset_list") return { datasets: [manifest], nextCursor: "", end: true, limit: 20 };
      if (command === "dataset_get") return manifest;
      if (command === "dataset_page") return {
        datasetId: "dataset-1", split: "train", totalCount: 1, startOrdinal: 0,
        rows: [{ recordId: "training-1", inputPreview: "hello", outputPreview: null, sourceRecordId: "record-1", sourceGroupId: "group-1", sourcePairEvidenceId: null, qaStatus: "ACCEPT" }],
        previousCursor: "", nextCursor: "", end: true, limit: 50,
      };
      return undefined;
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("link", { name: "Datasets" }));
    const datasetChoice = await screen.findByRole("button", { name: /Dataset Verified 1 accepted records/ });
    expect(screen.queryByText("dataset-1")).not.toBeInTheDocument();
    fireEvent.click(datasetChoice);
    expect(await screen.findByText("hello")).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Train records" })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "Source text" })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "Output" })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "Quality status" })).toBeInTheDocument();
    expect(screen.getByText("VERIFIED DATASET · SILVER")).toBeInTheDocument();
    expect(screen.getByText("dataset-1").closest("details")).not.toHaveAttribute("open");
    expect(screen.getByText("dataforge.dataset-manifest.json").closest("details")).not.toHaveAttribute("open");
    expect(invokeMock).toHaveBeenCalledWith("dataset_page", {
      manifestArtifactId: "manifest-1", split: "train", cursor: "", limit: "50",
    });
  });

  it("requires explicit review confirmation and reloads canonical state", async () => {
    let currentVersion = 1;
    const openDetail = {
      reviewId: "review-1", candidateId: "candidate-1", qaResultId: "qa-1", qaStatus: "SUSPICIOUS", state: "OPEN", version: 1,
      updatedAt: "2026-10-05T00:00:00Z", mode: "source_only", sourcePreview: "input preview", outputPreview: null,
      sourceRecordId: "source-1", sourceGroupId: "group-1", findings: [],
      candidate: { mode: "source_only", inputPreview: "input preview", editableInput: "input full", editAvailable: true, targetPreview: null, targetIsNull: true, lineage: {} },
      qa: { status: "SUSPICIOUS", qaResultId: "qa-1", policyId: "policy-1", findings: [] }, decision: null, replacement: null,
      events: [], provenance: { candidateArtifactId: "candidate-artifact" },
    };
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "review_list") return { items: currentVersion === 1 ? [{ ...openDetail }] : [], nextCursor: "", end: true, limit: 20 };
      if (command === "review_get") return currentVersion === 1 ? openDetail : { ...openDetail, state: "DECIDED", version: 2, decision: { action: "ACCEPT", decisionId: "decision-1", actorRef: null, acceptedAt: "2026-10-05T00:01:00Z" } };
      if (command === "review_accept") { currentVersion = 2; return { ...openDetail, state: "DECIDED", version: 2, decision: { action: "ACCEPT", decisionId: "decision-1", actorRef: null, acceptedAt: "2026-10-05T00:01:00Z" } }; }
      return undefined;
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("link", { name: "Review" }));
    fireEvent.click(await screen.findByRole("button", { name: /Needs a closer look/ }));
    const accept = await screen.findByRole("button", { name: "Accept" });
    fireEvent.click(accept);
    expect(screen.getByRole("group", { name: "Accept this review item?" })).toBeInTheDocument();
    expect(screen.getByText("This records your decision; it does not remove the source data.")).toBeInTheDocument();
    fireEvent.keyDown(document, { key: "Escape" });
    await waitFor(() => expect(document.activeElement).toBe(accept));
    fireEvent.click(accept);
    fireEvent.click(screen.getByRole("button", { name: "Confirm" }));
    expect(await screen.findByText(/Decision recorded: Accepted/)).toBeInTheDocument();
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("heading", { name: "Review item" })));
    expect(invokeMock).toHaveBeenCalledWith("review_accept", { reviewId: "review-1", expectedVersion: "1" });
  });

  it("refreshes canonical review detail after a stale-version conflict", async () => {
    let decided = false;
    const summary = {
      reviewId: "review-stale", candidateId: "candidate-stale", qaResultId: "qa-stale", qaStatus: "SUSPICIOUS", state: "OPEN", version: 1,
      updatedAt: "2026-10-05T00:00:00Z", mode: "source_only", sourcePreview: "input", outputPreview: null,
      sourceRecordId: "source-stale", sourceGroupId: "group-stale", findings: [],
    };
    const detail = {
      ...summary,
      candidate: { mode: "source_only", inputPreview: "input", editableInput: "input", editAvailable: true, targetPreview: null, targetIsNull: true, lineage: {} },
      qa: { status: "SUSPICIOUS", qaResultId: "qa-stale", policyId: "policy-1", findings: [] },
      decision: null, replacement: null, events: [], provenance: { candidateArtifactId: "candidate-artifact" },
    };
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "dataset_list") return { datasets: [], nextCursor: "", end: true, limit: 5 };
      if (command === "review_list") return { items: decided ? [] : [summary], nextCursor: "", end: true, limit: 20 };
      if (command === "review_get") return decided
        ? { ...detail, state: "DECIDED", version: 2, decision: { action: "ACCEPT", decisionId: "decision-stale", actorRef: null, acceptedAt: "2026-10-05T00:01:00Z" } }
        : detail;
      if (command === "review_accept") { decided = true; throw { code: "DF436" }; }
      return undefined;
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("link", { name: "Review" }));
    fireEvent.click(await screen.findByRole("button", { name: /Needs a closer look/ }));
    fireEvent.click(await screen.findByRole("button", { name: "Accept" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm" }));

    expect(await screen.findByText(/This review item changed elsewhere/)).toBeInTheDocument();
    expect(screen.getByText(/Decision recorded: Accepted/)).toBeInTheDocument();
    expect(screen.getByText("Review version").closest("details")).not.toHaveAttribute("open");
    expect(screen.queryByRole("button", { name: "Accept" })).not.toBeInTheDocument();
  });

  it("confirms reject and edit forms, then displays only backend re-QA", async () => {
    let rejected = false;
    let edited = false;
    const rejectSummary = {
      reviewId: "review-reject", candidateId: "candidate-reject", qaResultId: "qa-reject", qaStatus: "REJECT", state: "OPEN", version: 1,
      updatedAt: "2026-10-05T00:00:00Z", mode: "source_only", sourcePreview: "bad source", outputPreview: null,
      sourceRecordId: "source-reject", sourceGroupId: "group-reject", findings: [],
    };
    const editSummary = { ...rejectSummary, reviewId: "review-edit", candidateId: "candidate-edit", qaResultId: "qa-edit", qaStatus: "SUSPICIOUS", sourcePreview: "repair me" };
    const detailFor = (summary: typeof rejectSummary) => ({
      ...summary,
      candidate: { mode: "source_only", inputPreview: summary.sourcePreview, editableInput: summary.sourcePreview, editAvailable: true, targetPreview: null, targetIsNull: true, lineage: {} },
      qa: { status: summary.qaStatus, qaResultId: summary.qaResultId, policyId: "policy-1", findings: [] },
      decision: null, replacement: null, events: [], provenance: { candidateArtifactId: "candidate-artifact" },
    });
    invokeMock.mockImplementation(async (command: string, payload?: { reviewId?: string }) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "dataset_list") return { datasets: [], nextCursor: "", end: true, limit: 5 };
      if (command === "review_list") return {
        items: edited || rejected ? (edited ? [] : [editSummary]) : [rejectSummary, editSummary],
        nextCursor: "", end: true, limit: 20,
      };
      if (command === "review_get") return detailFor(payload?.reviewId === "review-edit" ? editSummary : rejectSummary);
      if (command === "review_reject") {
        rejected = true;
        return { ...detailFor(rejectSummary), state: "DECIDED", version: 2, decision: { action: "REJECT", decisionId: "decision-reject", actorRef: null, acceptedAt: "2026-10-05T00:01:00Z" } };
      }
      if (command === "review_edit") {
        edited = true;
        return {
          ...detailFor(editSummary), state: "DECIDED", version: 4,
          decision: { action: "EDIT", decisionId: "decision-edit", actorRef: null, acceptedAt: "2026-10-05T00:02:00Z" },
          replacement: { candidateId: "replacement-1", inputPreview: "repaired", targetPreview: null, artifactId: "replacement-artifact", artifactHash: "sha256:replacement", reqa: { status: "SUSPICIOUS", qaResultId: "reqa-1", policyId: "policy-1", findings: [] }, acceptedArtifactId: null, acceptedArtifactHash: null },
          replacementJobId: null,
        };
      }
      return undefined;
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("link", { name: "Review" }));
    fireEvent.click(await screen.findByRole("button", { name: /Did not pass checks · Source only/ }));
    fireEvent.click(await screen.findByRole("button", { name: "Reject" }));
    expect(screen.getByLabelText("Reason code")).toHaveValue("NOT_USABLE");
    fireEvent.click(screen.getByRole("button", { name: "Confirm" }));
    expect(await screen.findByText(/Decision recorded: Rejected/)).toBeInTheDocument();

    fireEvent.click(await screen.findByRole("button", { name: /Needs a closer look · Source only/ }));
    fireEvent.click(await screen.findByRole("button", { name: "Edit and run quality checks" }));
    expect(screen.getByLabelText(/Edited source text/)).toHaveValue("repair me");
    expect(screen.getByText("This item has no expected output.")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/Edited source text/), { target: { value: "repaired" } });
    fireEvent.click(screen.getByRole("button", { name: "Confirm" }));
    expect(await screen.findByText("Quality check: Needs a closer look")).toBeInTheDocument();
    expect(invokeMock).toHaveBeenCalledWith("review_reject", { reviewId: "review-reject", expectedVersion: "1", reasonCode: "NOT_USABLE" });
    expect(invokeMock).toHaveBeenCalledWith("review_edit", { reviewId: "review-edit", expectedVersion: "1", input: "repaired" });
  });

  it("starts with only Overview open and dynamically adds, switches, and closes tabs", async () => {
    render(<App />);
    const tablist = await screen.findByRole("tablist", { name: "Open tabs" });
    expect(within(tablist).getByRole("tab", { name: "Overview" })).toBeInTheDocument();
    for (const label of ["Import", "Datasets", "Model Studio", "Eval Lab", "Settings"]) {
      expect(within(tablist).queryByRole("tab", { name: label })).not.toBeInTheDocument();
    }

    const nav = within(screen.getByRole("navigation", { name: "Main navigation" }));
    fireEvent.click(nav.getByRole("link", { name: "Model Studio" }));
    await waitFor(() => expect(window.location.hash).toBe("#/studio"));
    expect(await within(tablist).findByRole("tab", { name: "Model Studio" })).toHaveAttribute("aria-selected", "true");

    fireEvent.click(nav.getByRole("link", { name: "Settings" }));
    const settingsTab = await within(tablist).findByRole("tab", { name: "Settings" });
    expect(settingsTab).toHaveAttribute("aria-selected", "true");

    fireEvent.click(within(tablist).getByRole("button", { name: "Close Settings tab" }));
    expect(within(tablist).queryByRole("tab", { name: "Settings" })).not.toBeInTheDocument();
    expect(within(tablist).getByRole("tab", { name: "Model Studio" })).toHaveAttribute("aria-selected", "true");
  });

  it("persists openTabs and sidebarCollapsed across remounts", async () => {
    window.localStorage.setItem(openTabsKey, JSON.stringify(["home", "datasets", "studio"]));
    window.localStorage.setItem(sidebarCollapsedKey, "true");

    const { container } = render(<App />);
    const tablist = await screen.findByRole("tablist", { name: "Open tabs" });
    expect(within(tablist).getByRole("tab", { name: "Overview" })).toBeInTheDocument();
    expect(within(tablist).getByRole("tab", { name: "Datasets" })).toBeInTheDocument();
    expect(within(tablist).queryByRole("tab", { name: "Import" })).not.toBeInTheDocument();
    expect(container.querySelector(".desktop-shell")).toHaveClass("sidebar-collapsed");

    fireEvent.click(screen.getByRole("button", { name: "Toggle sidebar" }));
    await waitFor(() => expect(window.localStorage.getItem(sidebarCollapsedKey)).toBe("false"));
  });

  it("opens the recent workspaces menu from the status bar and switches workspace", async () => {
    let currentWs = "alpha-ws";
    invokeMock.mockImplementation(async (command: string, payload?: { id?: string }) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return { state: "valid", displayName: currentWs };
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "workspace_recent") {
        return {
          workspaces: [
            { id: "ws-alpha", displayName: "alpha-ws", active: currentWs === "alpha-ws" },
            { id: "ws-beta", displayName: "beta-ws", active: currentWs === "beta-ws" },
          ],
        };
      }
      if (command === "workspace_select_recent") {
        currentWs = payload?.id === "ws-beta" ? "beta-ws" : "alpha-ws";
        return { state: "valid", displayName: currentWs };
      }
      if (command === "shutdown_backend") return undefined;
      return undefined;
    });

    render(<App />);
    const trigger = await screen.findByRole("button", { name: "Switch workspace" });
    await waitFor(() => expect(trigger).toHaveAttribute("aria-haspopup", "menu"));
    fireEvent.click(trigger);

    const menu = await screen.findByRole("menu", { name: "Recent workspaces" });
    fireEvent.click(within(menu).getByRole("menuitem", { name: /beta-ws/ }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("workspace_select_recent", { id: "ws-beta" }));
    await waitFor(() => expect(trigger).toHaveTextContent("beta-ws"));
  });

  it("removes redundant chrome, supports sidebar resize, bottom panel, command palette, and toasts", async () => {
    const { container } = render(<App />);
    await screen.findByRole("button", { name: "Command Palette" });

    expect(container.querySelector(".connection-card")).toBeNull();
    expect(container.querySelector(".sidebar-footer")).toBeNull();
    expect(container.querySelector(".page-footer")).toBeNull();
    expect(container.querySelector(".local-badge")).toBeNull();
    expect(container.querySelector(".topbar-workspace-pill")).toBeNull();

    const sash = screen.getByRole("separator", { name: "Resize navigation sidebar" });
    fireEvent.keyDown(sash, { key: "ArrowRight" });
    await waitFor(() => expect(window.localStorage.getItem("dataforge.desktop.sidebarWidth")).toBe("228"));
    fireEvent.doubleClick(sash);
    await waitFor(() => expect(window.localStorage.getItem("dataforge.desktop.sidebarWidth")).toBe("216"));

    appendOutput({ level: "info", source: "probe", message: "Apple M3 Max ready" });
    fireEvent.keyDown(window, { key: "j", ctrlKey: true });
    expect(await screen.findByText("Apple M3 Max ready")).toBeInTheDocument();
    await waitFor(() => expect(window.localStorage.getItem("dataforge.desktop.panelOpen")).toBe("true"));

    fireEvent.click(screen.getByRole("tab", { name: /^QA/ }));
    expect(await screen.findByText(/Open a valid workspace/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Close panel" }));
    expect(screen.queryByText("Apple M3 Max ready")).not.toBeInTheDocument();

    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    const paletteInput = await screen.findByRole("combobox", { name: "Command Palette" });
    fireEvent.change(paletteInput, { target: { value: "Diagnostics" } });
    fireEvent.keyDown(paletteInput, { key: "Enter" });
    expect(await screen.findByRole("heading", { name: "Diagnostics", level: 1 })).toBeInTheDocument();

    pushToast({ kind: "success", title: "Ready for export", detail: "1 item processed" });
    expect(await screen.findByText("Ready for export")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Dismiss notification" }));
    expect(screen.queryByText("Ready for export")).not.toBeInTheDocument();

    fireEvent.click(within(screen.getByRole("navigation", { name: "Main navigation" })).getByRole("link", { name: "Import" }));
    expect(await screen.findByRole("heading", { name: "Import", level: 1 })).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "1", ctrlKey: true });
    await waitFor(() => expect(window.location.hash).toBe("#/home"));
    expect(within(screen.getByRole("tablist", { name: "Open tabs" })).getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");
    fireEvent.keyDown(window, { key: "2", ctrlKey: true });
    expect(await screen.findByRole("heading", { name: "Diagnostics", level: 1 })).toBeInTheDocument();

    window.location.hash = "#/datasets";
    const chooseWsBtn = await screen.findByRole("button", { name: "Choose Workspace" });
    fireEvent.click(chooseWsBtn);
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("workspace_select", undefined));
  });

  it("supports ReviewPage keyboard triage (j/a) and emits saved toast", async () => {
    let acceptedId: string | null = null;
    const makeDetail = (reviewId: string, preview: string, state = "OPEN") => ({
      reviewId,
      candidateId: `candidate-${reviewId}`,
      qaResultId: `qa-${reviewId}`,
      qaStatus: "SUSPICIOUS",
      state,
      version: state === "DECIDED" ? 2 : 1,
      updatedAt: "2026-10-05T00:00:00Z",
      mode: "source_only",
      sourcePreview: preview,
      outputPreview: null,
      sourceRecordId: `source-${reviewId}`,
      sourceGroupId: "group-1",
      findings: [],
      candidate: {
        mode: "source_only",
        inputPreview: preview,
        editableInput: `${preview} full`,
        editAvailable: true,
        targetPreview: null,
        targetIsNull: true,
        lineage: {},
      },
      qa: { status: "SUSPICIOUS", qaResultId: `qa-${reviewId}`, policyId: "policy-1", findings: [] },
      decision: state === "DECIDED" ? { action: "ACCEPT", decisionId: "decision-2", actorRef: null, acceptedAt: "2026-10-05T00:01:00Z" } : null,
      replacement: null,
      events: [],
      provenance: { candidateArtifactId: `artifact-${reviewId}` },
    });
    const details: Record<string, ReturnType<typeof makeDetail>> = {
      "review-1": makeDetail("review-1", "input preview 1"),
      "review-2": makeDetail("review-2", "input preview 2"),
    };
    invokeMock.mockImplementation(async (command: string, payload?: unknown) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "workspace_recent") return { workspaces: [], activeId: null };
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "review_list") {
        const items = Object.values(details).filter((item) => item.reviewId !== acceptedId);
        return { items, nextCursor: "", end: true, limit: 20 };
      }
      if (command === "review_get") {
        const id = (payload as { reviewId?: string } | undefined)?.reviewId ?? "review-1";
        return acceptedId === id ? makeDetail(id, details[id].sourcePreview, "DECIDED") : details[id];
      }
      if (command === "review_accept") {
        const id = (payload as { reviewId?: string } | undefined)?.reviewId ?? "review-2";
        acceptedId = id;
        return makeDetail(id, details[id].sourcePreview, "DECIDED");
      }
      return undefined;
    });

    window.location.hash = "#/review";
    render(<App />);
    await screen.findByText("input preview 1", { selector: "pre" });
    const firstItemBtn = (await screen.findAllByRole("button", { name: /input preview 1/ }))[0];
    firstItemBtn.focus();
    fireEvent.click(firstItemBtn);

    fireEvent.keyDown(firstItemBtn, { key: "j" });
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("review_get", { reviewId: "review-2" }));
    await screen.findByText("input preview 2", { selector: "pre" });

    fireEvent.keyDown(firstItemBtn, { key: "a" });
    expect(screen.getByRole("group", { name: "Accept this review item?" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Confirm" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("review_accept", { reviewId: "review-2", expectedVersion: "1" }));
    expect(await screen.findByText("Review decision saved")).toBeInTheDocument();
  });

  it("supports middle-click tab closing and subtle Settings update flow", async () => {
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return { state: "not_selected" };
      if (command === "workspace_recent") return { workspaces: [], activeId: null };
      if (command === "app_update_check") {
        return {
          currentVersion: "0.1.0",
          latestVersion: "0.2.0",
          updateAvailable: true,
          releaseUrl: "https://github.com/rikkurea-boop/DataForge/releases/tag/v0.2.0",
          assetName: "DataForge_0.2.0_aarch64.dmg",
          publishedAt: "2026-12-01T10:00:00Z",
          canInstallInApp: true,
        };
      }
      if (command === "app_update_install") {
        return {
          status: "installed",
          version: "0.2.0",
          assetName: "DataForge_0.2.0_aarch64.dmg",
          relaunchRequired: true,
        };
      }
      if (command === "app_relaunch") return undefined;
      return undefined;
    });

    window.location.hash = "#/settings";
    render(<App />);
    fireEvent.click(within(screen.getByRole("navigation", { name: "Main navigation" })).getByRole("link", { name: "Import" }));
    const importTabTrigger = await screen.findByRole("tab", { name: "Import" });
    const importTabWrapper = importTabTrigger.closest(".editor-tab") as HTMLElement;
    fireEvent.mouseDown(importTabWrapper, { button: 1 });
    fireEvent(importTabWrapper, new MouseEvent("auxclick", { bubbles: true, cancelable: true, button: 1 }));
    await waitFor(() => expect(screen.queryByRole("tab", { name: "Import" })).not.toBeInTheDocument());
    fireEvent.click(await screen.findByRole("tab", { name: "Settings" }));

    const checkBtn = await screen.findByRole("button", { name: "Check for updates" });
    fireEvent.click(checkBtn);
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("app_update_check", undefined));
    const installBtn = await screen.findByRole("button", { name: "Update v0.2.0" });
    fireEvent.click(installBtn);
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("app_update_install", undefined));
    const restartBtn = await screen.findByRole("button", { name: "Restart" });
    fireEvent.click(restartBtn);
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("app_relaunch", undefined));
  });

  it("keeps Step 1-4 icons and badges visible when sidebar is collapsed, supports Split View, Output filter, and QA deep-link", async () => {
    window.localStorage.setItem(sidebarCollapsedKey, "true");
    invokeMock.mockImplementation(async (command: string, payload?: { reviewId?: string }) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") {
        return { state: "valid", path: "/tmp/ws", displayName: "ws", version: "1", diagnostic: null };
      }
      if (command === "workspace_recent") return { workspaces: [], activeId: null };
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "dataset_list") return { datasets: [], nextCursor: "", end: true, limit: 20 };
      if (command === "studio_overview") {
        return { pillars: {}, frozen_modules: [], base_models: [], colab: { connected: false, execution_mode: "notebook_fallback", default_spec: "gpu_t4", client_id: "", has_refresh_token: false, expires_at: null, scopes: [] }, datasets: [], counts: { datasets: 0, pairs: 0, vectors: 0, runs: 0 }, vectors: [], runs: [] };
      }
      if (command === "studio_colab_specs") return { specs: [], source: "cached_catalog" };
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      if (command === "studio_runs_list") return { runs: [] };
      if (command === "review_list") {
        return {
          items: [
            { reviewId: "rev-1", qaStatus: "LOW_CONFIDENCE", mode: "source_only", sourcePreview: "First item", version: 1, state: "OPEN", updatedAt: "2026-12-01T10:00:00Z" },
            { reviewId: "rev-2", qaStatus: "LOW_CONFIDENCE", mode: "source_only", sourcePreview: "Second item", version: 1, state: "OPEN", updatedAt: "2026-12-01T10:05:00Z" },
          ],
          nextCursor: "",
          end: true,
        };
      }
      if (command === "review_get") {
        const rid = payload?.reviewId ?? "rev-1";
        return {
          reviewId: rid,
          state: "OPEN",
          version: 1,
          decision: null,
          qa: { status: "LOW_CONFIDENCE", findings: [] },
          candidate: { inputPreview: `Input for ${rid}`, editableInput: `Text for ${rid}`, targetIsNull: false, editAvailable: true },
          provenance: { candidateArtifactId: `cand-${rid}` },
          events: [],
          replacement: null,
        };
      }
      return {};
    });

    window.location.hash = "#/datasets";
    const { container } = render(<App />);

    // 1. Collapsed sidebar shows icon + step pills (1..4) and tooltips
    const studioNav = await screen.findByRole("link", { name: /Model Studio/ });
    expect(studioNav).toHaveAttribute("data-tooltip", "Step 3 · Model Studio");
    expect(studioNav.querySelector(".nav-step-pill")?.textContent).toBe("3");
    expect(studioNav.querySelector("svg")).not.toBeNull();
    expect(studioNav.querySelector(".nav-link-label")).toHaveTextContent("Model Studio");
    expect(container.querySelectorAll(".sidebar.collapsed .nav-step-pill").length).toBe(4);

    // 2. Toggle Split View opens secondary pane and close removes it
    fireEvent.click(screen.getByRole("button", { name: "Toggle Split View" }));
    expect(await screen.findByTestId("split-secondary-pane")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Close Split View" }));
    expect(screen.queryByTestId("split-secondary-pane")).not.toBeInTheDocument();

    // 3. Bottom Panel Output filter by channel
    appendOutput({ level: "info", source: "probe", message: "Probe ok" });
    appendOutput({ level: "success", source: "studio", message: "Studio ready log" });
    fireEvent.keyDown(window, { key: "j", ctrlKey: true });
    expect(await screen.findByText("Probe ok")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("All channels"), { target: { value: "studio" } });
    expect(screen.queryByText("Probe ok")).not.toBeInTheDocument();
    expect(screen.getByText("Studio ready log")).toBeInTheDocument();

    // 4. QA tab row deep-links straight to #/review?item=rev-2
    fireEvent.click(screen.getByRole("tab", { name: /QA/ }));
    await screen.findByText("Second item");
    const openBtns = screen.getAllByRole("button", { name: "Open Review queue" });
    fireEvent.click(openBtns[1]);
    await waitFor(() => expect(window.location.hash).toBe("#/review?item=rev-2"));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("review_get", { reviewId: "rev-2" }));
  });

  it("synchronizes CLI agent events in real time (auto-follow, live refresh, GPU off, and Settings CLI install)", async () => {
    let gpuConfiguredOff = false;
    invokeMock.mockImplementation(async (command: string, payload?: { reviewId?: string; executionMode?: string }) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return validWorkspace;
      if (command === "workspace_recent") return { workspaces: [] };
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "dataset_list") return { datasets: [], nextCursor: "", end: true, limit: 20 };
      if (command === "review_list") {
        return {
          items: [
            { reviewId: "rev-1", qaStatus: "LOW_CONFIDENCE", mode: "source_only", sourcePreview: "First item", version: 1, state: "OPEN", updatedAt: "2026-12-01T10:00:00Z" },
            { reviewId: "rev-2", qaStatus: "LOW_CONFIDENCE", mode: "source_only", sourcePreview: "Second item", version: 1, state: "OPEN", updatedAt: "2026-12-01T10:05:00Z" },
          ],
          nextCursor: "",
          end: true,
        };
      }
      if (command === "review_get") {
        const rid = payload?.reviewId ?? "rev-1";
        return {
          reviewId: rid,
          state: "OPEN",
          version: 1,
          decision: null,
          qa: { status: "LOW_CONFIDENCE", findings: [] },
          candidate: { inputPreview: `Input for ${rid}`, editableInput: `Text for ${rid}`, targetIsNull: false, editAvailable: true },
          provenance: { candidateArtifactId: `cand-${rid}` },
          events: [],
          replacement: null,
        };
      }
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: [],
          colab: {
            connected: false,
            execution_mode: "notebook_fallback",
            default_spec: "gpu_t4",
            client_id: "",
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
          },
          datasets: [],
          counts: { datasets: 0, pairs: 0, vectors: 0, runs: 0 },
          vectors: [],
          runs: [],
        };
      }
      if (command === "studio_colab_specs") return { specs: [], source: "cached_catalog" };
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      if (command === "studio_runs_list") return { runs: [] };
      if (command === "studio_colab_configure") {
        if (payload?.executionMode === "notebook_fallback") gpuConfiguredOff = true;
        return { connected: false, execution_mode: payload?.executionMode ?? "notebook_fallback", default_spec: "gpu_t4" };
      }
      if (command === "plugin_list") return { plugins: [], developer_mode: false, capabilities: capabilityStatuses() };
      if (command === "cli_install_link") {
        return {
          installDir: "~/.local/bin",
          targetExecutable: "/Applications/DataForge.app/Contents/MacOS/dataforge-desktop",
          dataforgeInstalled: true,
          dforgeInstalled: true,
          inPath: true,
          conflict: null,
        };
      }
      return {};
    });

    window.location.hash = "#/home";
    render(<App />);
    await screen.findByRole("heading", { name: "A calmer place to prepare data.", level: 1 });

    // 1. Agent accepts a review item via CLI -> App auto-navigates to #/review?item=rev-2 and selects rev-2
    dispatchAgentSync({
      opId: "op-1",
      phase: "completed",
      actor: "codex-agent",
      method: "review.accept",
      summary: "review.accept · rev-2",
      targetRoute: "review",
      targetQuery: "item=rev-2",
      refreshScopes: ["review"],
      timestamp: "15:00:00Z",
    });

    await waitFor(() => expect(window.location.hash).toBe("#/review?item=rev-2"));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("review_get", { reviewId: "rev-2" }));
    expect(screen.getByRole("button", { name: "Follow ON" })).toBeInTheDocument();

    // 2. Toggle Follow OFF suppresses forced route jump on background RPC, while still logging to Output
    fireEvent.click(screen.getByRole("button", { name: "Follow ON" }));
    expect(screen.getByRole("button", { name: "Follow OFF" })).toBeInTheDocument();

    dispatchAgentSync({
      opId: "op-2",
      phase: "completed",
      actor: "codex-agent",
      method: "dataset.list",
      summary: "dataset.list",
      targetRoute: "datasets",
      refreshScopes: ["datasets"],
      timestamp: "15:00:01Z",
    });
    expect(window.location.hash).toBe("#/review?item=rev-2");

    // 3. Re-enable Auto-Follow via live.ui.follow & toggle GPU off via live.ui.gpu -> switches to Studio and hides GPU chart
    dispatchAgentSync({
      opId: "op-3",
      phase: "ui",
      actor: "codex-agent",
      method: "live.ui.follow",
      summary: "Auto-Follow ON",
      targetQuery: "on",
      timestamp: "15:00:02Z",
    });
    dispatchAgentSync({
      opId: "op-4",
      phase: "ui",
      actor: "codex-agent",
      method: "live.ui.gpu",
      summary: "GPU off",
      targetRoute: "studio",
      refreshScopes: ["studio"],
      gpuAction: { power: "off" },
      timestamp: "15:00:03Z",
    });
    await waitFor(() => expect(window.location.hash).toBe("#/studio"));
    expect(await screen.findByText("GPU is OFF")).toBeInTheDocument();
    await waitFor(() => expect(gpuConfiguredOff).toBe(true));

    // 4. Settings CLI & Agent Live Sync panel installs CLI symlinks cleanly
    fireEvent.click(screen.getByRole("link", { name: "Settings" }));
    expect(await screen.findByRole("heading", { name: "CLI & Agent Live Sync" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Install dataforge & dforge CLI" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("cli_install_link", {}));
    expect(await screen.findByText(/Refresh dataforge & dforge CLI/i)).toBeInTheDocument();
  });

  it("shows WorkspaceRecoveryCard for invalid remembered workspace with one-click recent switch and forget", async () => {
    let wsState: "invalid" | "not_selected" | "valid" = "invalid";
    let wsName: string | undefined = "broken-stage";
    invokeMock.mockImplementation(async (command: string, args?: Record<string, unknown>) => {
      if (command === "initialize_backend" || command === "backend_status") return connected;
      if (command === "health_ping") return { state: "healthy", dataforgeVersion: "0.1.0" };
      if (command === "workspace_check") return { state: wsState, displayName: wsName };
      if (command === "workspace_recent") {
        return {
          workspaces: wsState === "valid"
            ? [{ id: "ws-good", displayName: "real-work", active: true }]
            : [{ id: "ws-good", displayName: "real-work", active: false }],
        };
      }
      if (command === "workspace_clear") {
        wsState = "not_selected";
        wsName = undefined;
        return { state: "not_selected" };
      }
      if (command === "workspace_select_recent") {
        expect(args).toEqual({ id: "ws-good" });
        wsState = "valid";
        wsName = "real-work";
        return { state: "valid", displayName: "real-work" };
      }
      if (command === "job_list_recent") return { jobs: [] };
      return undefined;
    });

    const firstRender = render(<App />);
    const card = await screen.findByTestId("workspace-recovery-card");
    expect(card).toHaveTextContent("Remembered workspace needs attention");
    expect(card).toHaveTextContent("broken-stage");
    expect(screen.queryByText(/M8|SQLite|ArtifactStore|DF\d{3}/)).not.toBeInTheDocument();
    expect(document.querySelector(".statusbar-workspace")).toHaveTextContent("broken-stage · !");

    // Clicking Forget calls workspace_clear and clears remembered broken folder
    fireEvent.click(within(card).getByRole("button", { name: "Forget this folder" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("workspace_clear", undefined));
    await waitFor(() => expect(document.querySelector(".statusbar-workspace")).toHaveTextContent("No folder"));
    firstRender.unmount();

    // Reset back to invalid and verify one-click recent switch restores valid workspace
    wsState = "invalid";
    wsName = "broken-stage";
    render(<App />);
    const secondCard = await screen.findByTestId("workspace-recovery-card");
    fireEvent.click(within(secondCard).getByRole("button", { name: "real-work" }));
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("workspace_select_recent", { id: "ws-good" }));
    await waitFor(() => expect(document.querySelector(".statusbar-workspace")).toHaveTextContent("real-work"));
    expect(screen.queryByTestId("workspace-recovery-card")).not.toBeInTheDocument();
  });

  it("isolates render crashes inside ErrorBoundary, redacts user paths, and recovers on reload or resetKey change", () => {
    let shouldThrow = true;
    function Bomb() {
      if (shouldThrow) {
        throw new Error("boom at /Users/alice/secret/file.ts");
      }
      return <div>Recovered view content</div>;
    }

    const consoleSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      const { rerender } = render(
        <div>
          <aside>Sidebar still intact</aside>
          <ErrorBoundary
            scope="pane"
            resetKey="route-a"
            title="View crashed"
            body="Data safe"
            reloadLabel="Reload view"
            copyLabel="Copy error details"
            copiedLabel="Copied"
            detailsLabel="Technical details"
          >
            <Bomb />
          </ErrorBoundary>
        </div>,
      );

      expect(screen.getByText("Sidebar still intact")).toBeInTheDocument();
      const fallback = screen.getByTestId("error-boundary-pane");
      expect(fallback).toHaveTextContent("View crashed");
      expect(fallback.textContent).not.toContain("/Users/alice");
      expect(fallback).toHaveTextContent("/<local>/secret/file.ts");

      // Reload button remounts child cleanly once error clears
      shouldThrow = false;
      fireEvent.click(screen.getByRole("button", { name: "Reload view" }));
      expect(screen.getByText("Recovered view content")).toBeInTheDocument();

      // Re-trigger crash and verify resetKey change automatically clears error boundary
      shouldThrow = true;
      rerender(
        <div>
          <aside>Sidebar still intact</aside>
          <ErrorBoundary
            scope="pane"
            resetKey="route-b"
            title="View crashed"
            body="Data safe"
            reloadLabel="Reload view"
            copyLabel="Copy error details"
            copiedLabel="Copied"
            detailsLabel="Technical details"
          >
            <Bomb />
          </ErrorBoundary>
        </div>,
      );
      expect(screen.getByTestId("error-boundary-pane")).toBeInTheDocument();

      shouldThrow = false;
      rerender(
        <div>
          <aside>Sidebar still intact</aside>
          <ErrorBoundary
            scope="pane"
            resetKey="route-c"
            title="View crashed"
            body="Data safe"
            reloadLabel="Reload view"
            copyLabel="Copy error details"
            copiedLabel="Copied"
            detailsLabel="Technical details"
          >
            <Bomb />
          </ErrorBoundary>
        </div>,
      );
      expect(screen.getByText("Recovered view content")).toBeInTheDocument();
    } finally {
      consoleSpy.mockRestore();
    }
  });

  it("opens VS Code bottom CLI Terminal tab via Cmd/Ctrl+`, executes commands, and streams external Agent sync events", async () => {
    invokeMock.mockImplementation(async (command: string, payload?: Record<string, unknown>) => {
      if (command === "initialize_backend") return { state: "connected", diagnostic: null };
      if (command === "workspace_check") return { state: "valid", workspace: "/tmp/df-cli-term" };
      if (command === "workspace_recent") return { recentWorkspaces: [] };
      if (command === "job_list_recent") return { jobs: [] };
      if (command === "dataset_list") return { datasets: [], nextCursor: "", end: true, limit: 20 };
      if (command === "review_list") return { items: [], nextCursor: "", end: true };
      if (command === "live_ipc_status") {
        return {
          active: true,
          protocol: "dataforge.live.v1",
          host: "127.0.0.1",
          port: 49999,
          autoFollow: true,
          activeRoute: "home",
          splitRoute: null,
          recentCount: 0,
        };
      }
      if (command === "cli_install_status") {
        return {
          installDir: "~/.local/bin",
          targetExecutable: "/Applications/DataForge.app/Contents/MacOS/dataforge-desktop",
          dataforgeInstalled: true,
          dforgeInstalled: true,
          inPath: true,
          conflict: null,
        };
      }
      if (command === "cli_run_command") {
        return {
          ok: true,
          command: String(payload?.command ?? ""),
          exitCode: 0,
          mode: String(payload?.mode ?? "single"),
          method: "live.status",
          durationMs: 4,
          output: '{"activeRoute":"studio"}',
          data: { activeRoute: "studio" },
        };
      }
      if (command === "studio_overview") {
        return {
          pillars: {},
          frozen_modules: [],
          base_models: ["unsloth/Qwen2.5-3B-Instruct-bnb-4bit"],
          colab: {
            client_id: "",
            default_spec: "gpu_t4",
            execution_mode: "notebook_fallback",
            byo_account_only: true,
            keep_alive: false,
            connected: false,
            has_refresh_token: false,
            expires_at: null,
            scopes: [],
            oauth_ready: false,
            specs_count: 2,
          },
          datasets: [],
          counts: { datasets: 0, pairs: 0, vectors: 0, runs: 0 },
          vectors: [],
          runs: [],
        };
      }
      if (command === "studio_colab_specs") return { specs: [], source: "cached_catalog" };
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      if (command === "plugin_list") return { plugins: [], developer_mode: false, capabilities: capabilityStatuses() };
      return {};
    });

    window.location.hash = "#/home";
    render(<App />);
    await screen.findByRole("heading", { name: "A calmer place to prepare data.", level: 1 });

    // Open CLI Terminal via Cmd/Ctrl + `
    fireEvent.keyDown(window, { key: "`", code: "Backquote", ctrlKey: true });
    const termTab = await screen.findByRole("tab", { name: /CLI Terminal/i });
    expect(termTab).toHaveAttribute("aria-selected", "true");

    // Submit a single CLI command
    const input = screen.getByLabelText("CLI Terminal", { selector: "input" });
    fireEvent.change(input, { target: { value: "st" } });
    fireEvent.keyDown(input, { key: "Enter" });

    await waitFor(() =>
      expect(invokeMock).toHaveBeenCalledWith("cli_run_command", {
        command: "st",
        mode: "single",
        follow: true,
      }),
    );
    expect(await screen.findByText('{"activeRoute":"studio"}')).toBeInTheDocument();

    // External agent sync completed event also streams into the CLI Terminal feed
    dispatchAgentSync({
      opId: "op-ext-1",
      phase: "completed",
      actor: "fairy-cli",
      method: "studio.colab.exec_cell",
      summary: "Executed scratchpad cell",
      targetRoute: "studio",
      durationMs: 18,
      timestamp: "16:00:00Z",
    });

    const logRegion = screen.getByRole("log", { name: "CLI Terminal" });
    await waitFor(() => expect(logRegion).toHaveTextContent("fairy-cli"));
    expect(logRegion).toHaveTextContent("studio.colab.exec_cell");
  });
});
