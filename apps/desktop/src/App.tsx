import { Suspense, lazy, memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { MouseEvent as ReactMouseEvent, ReactNode } from "react";
import {
  DesktopIpcError,
  desktopIpc,
  type AppUpdateInfo,
  type BackendStatus,
  type CliInstallStatus,
  type DroppedFileEventPayload,
  type DroppedWeightsResult,
  type JobDetail,
  type LiveIpcStatus,
  type PluginInspection,
  type PluginManagerResult,
  type PluginView,
  type ProfileCapability,
  type RecentWorkspaceItem,
  type SelectedFile,
  type SourceIngestResult,
  type StudioSftImportResult,
  type UrlInspection,
  type WorkspaceResult,
} from "./desktopIpc";
import { AppErrorBoundary, PaneErrorBoundary } from "./ErrorBoundary";
import { ContextHelpDialog, type HelpRoute } from "./ContextHelp";
import { redactSensitiveText } from "./cliRedaction";

const DatasetsPage = lazy(() => import("./DatasetReviewPages").then((m) => ({ default: memo(m.DatasetsPage) })));
const ReviewPage = lazy(() => import("./DatasetReviewPages").then((m) => ({ default: memo(m.ReviewPage) })));
const HomeDataSummary = lazy(() => import("./DatasetReviewPages").then((m) => ({ default: memo(m.HomeDataSummary) })));
const SearchPage = lazy(() => import("./D5Pages").then((m) => ({ default: memo(m.SearchPage) })));
const ExportPage = lazy(() => import("./D5Pages").then((m) => ({ default: memo(m.ExportPage) })));
const DiagnosticsPage = lazy(() => import("./D5Pages").then((m) => ({ default: m.DiagnosticsPage })));
const ModelStudioPage = lazy(() => import("./studio/ModelStudioRoute"));
const EvalLabPage = lazy(() => import("./studio/EvalLabPage").then((m) => ({ default: m.EvalLabPage })));
import {
  BottomPanel,
  CommandPalette,
  ToastViewport,
  type BottomPanelTab,
  type CommandPaletteItem,
} from "./WorkbenchOverlays";
import {
  appendCliFeed,
  appendOutput,
  notifyAgentPageSubscribers,
  pushToast,
  subscribeAgentCommands,
  subscribeWorkspacePick,
  type AgentSyncEvent,
} from "./workbenchBus";
import { LanguageProvider, useI18n } from "./i18n";
import type { TranslationKey } from "./i18n";

type Theme = "system" | "light" | "dark";
type OnboardingStep = "welcome" | "workspace" | "readiness" | null;
type RouteId =
  | "home"
  | "sources"
  | "jobs"
  | "datasets"
  | "review"
  | "search"
  | "export"
  | "studio"
  | "eval"
  | "diagnostics"
  | "settings";

type StepGroup = "start" | "step1" | "step2" | "step3" | "system";

type Route = {
  id: RouteId;
  label: string;
  stepGroup: StepGroup;
  stepNumber?: "1" | "2" | "3" | "4";
  secondary?: boolean;
  icon: string;
};

const routes: Route[] = [
  {
    id: "home",
    label: "Overview",
    stepGroup: "start",
    icon: "home",
  },
  {
    id: "sources",
    label: "Import",
    stepGroup: "step1",
    stepNumber: "1",
    icon: "source",
  },
  {
    id: "jobs",
    label: "Jobs",
    stepGroup: "step1",
    secondary: true,
    icon: "jobs",
  },
  {
    id: "datasets",
    label: "Datasets",
    stepGroup: "step2",
    stepNumber: "2",
    icon: "datasets",
  },
  {
    id: "review",
    label: "Review",
    stepGroup: "step2",
    secondary: true,
    icon: "review",
  },
  {
    id: "search",
    label: "Search",
    stepGroup: "step2",
    secondary: true,
    icon: "search",
  },
  {
    id: "export",
    label: "Export",
    stepGroup: "step2",
    secondary: true,
    icon: "export",
  },
  {
    id: "studio",
    label: "Model Studio",
    stepGroup: "step3",
    stepNumber: "3",
    icon: "spark",
  },
  {
    id: "eval",
    label: "Eval Lab",
    stepGroup: "step3",
    stepNumber: "4",
    icon: "diagnostics",
  },
  {
    id: "diagnostics",
    label: "Diagnostics",
    stepGroup: "system",
    icon: "diagnostics",
  },
  {
    id: "settings",
    label: "Settings",
    stepGroup: "system",
    icon: "settings",
  },
];

const stepGroupHeadings: Record<StepGroup, TranslationKey> = {
  start: "nav.stepStart",
  step1: "nav.step1",
  step2: "nav.step2",
  step3: "nav.step3",
  system: "nav.system",
};

const DEFAULT_OPEN_TABS: RouteId[] = ["home"];

const themeKey = "dataforge.desktop.theme";
const openTabsKey = "dataforge.desktop.openTabs";
const sidebarCollapsedKey = "dataforge.desktop.sidebarCollapsed";
const sidebarWidthKey = "dataforge.desktop.sidebarWidth";
const panelOpenKey = "dataforge.desktop.panelOpen";
const panelTabKey = "dataforge.desktop.panelTab";
const panelHeightKey = "dataforge.desktop.panelHeight";

const DEFAULT_SIDEBAR_WIDTH = 216;
const MIN_SIDEBAR_WIDTH = 176;
const MAX_SIDEBAR_WIDTH = 360;
const DEFAULT_PANEL_HEIGHT = 220;
const MIN_PANEL_HEIGHT = 140;
const MAX_PANEL_HEIGHT = 420;

function clampNumber(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

const routeKeys: Record<RouteId, { label: TranslationKey; description: TranslationKey; emptyTitle: TranslationKey; emptyBody: TranslationKey }> = {
  home: { label: "nav.overview", description: "route.overview.description", emptyTitle: "empty.overview.title", emptyBody: "empty.overview.body" },
  sources: { label: "nav.import", description: "route.import.description", emptyTitle: "empty.import.title", emptyBody: "empty.import.body" },
  jobs: { label: "nav.jobs", description: "route.jobs.description", emptyTitle: "empty.jobs.title", emptyBody: "empty.jobs.body" },
  datasets: { label: "nav.datasets", description: "route.datasets.description", emptyTitle: "empty.datasets.title", emptyBody: "empty.datasets.body" },
  review: { label: "nav.review", description: "route.review.description", emptyTitle: "empty.review.title", emptyBody: "empty.review.body" },
  search: { label: "nav.search", description: "route.search.description", emptyTitle: "empty.search.title", emptyBody: "empty.search.body" },
  export: { label: "nav.export", description: "route.export.description", emptyTitle: "empty.export.title", emptyBody: "empty.export.body" },
  studio: { label: "nav.studio", description: "route.studio.description", emptyTitle: "empty.studio.title", emptyBody: "empty.studio.body" },
  eval: { label: "nav.eval", description: "route.eval.description", emptyTitle: "empty.eval.title", emptyBody: "empty.eval.body" },
  diagnostics: { label: "nav.diagnostics", description: "route.diagnostics.description", emptyTitle: "empty.diagnostics.title", emptyBody: "empty.diagnostics.body" },
  settings: { label: "nav.settings", description: "route.settings.description", emptyTitle: "empty.settings.title", emptyBody: "empty.settings.body" },
};

function readTheme(): Theme {
  try {
    const saved = window.localStorage.getItem(themeKey);
    if (saved === "light" || saved === "dark" || saved === "system") return saved;
  } catch {
    // The shell remains usable if local preference storage is unavailable.
  }
  return "system";
}

function readOpenTabs(initialRoute: RouteId): RouteId[] {
  const validIds = new Set<RouteId>(routes.map((item) => item.id));
  try {
    const raw = window.localStorage.getItem(openTabsKey);
    if (raw) {
      const parsed: unknown = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        const filtered = [...new Set(parsed)].filter(
          (item): item is RouteId => typeof item === "string" && validIds.has(item as RouteId),
        );
        if (filtered.length > 0) {
          return filtered.includes(initialRoute) ? filtered : [...filtered, initialRoute];
        }
      }
    }
  } catch {
    // Ignore storage read errors and fall back to default tabs.
  }
  return DEFAULT_OPEN_TABS.includes(initialRoute)
    ? [...DEFAULT_OPEN_TABS]
    : [...DEFAULT_OPEN_TABS, initialRoute];
}

function readSidebarCollapsed(): boolean {
  try {
    return window.localStorage.getItem(sidebarCollapsedKey) === "true";
  } catch {
    return false;
  }
}

function readSidebarWidth(): number {
  try {
    const raw = Number(window.localStorage.getItem(sidebarWidthKey));
    if (Number.isFinite(raw) && raw > 0) {
      return clampNumber(raw, MIN_SIDEBAR_WIDTH, MAX_SIDEBAR_WIDTH);
    }
  } catch {
    // Fallback to default sidebar width.
  }
  return DEFAULT_SIDEBAR_WIDTH;
}

function readPanelOpen(): boolean {
  try {
    return window.localStorage.getItem(panelOpenKey) === "true";
  } catch {
    return false;
  }
}

function readPanelTab(): BottomPanelTab {
  try {
    const raw = window.localStorage.getItem(panelTabKey);
    if (raw === "output" || raw === "jobs" || raw === "qa" || raw === "terminal") return raw;
  } catch {
    // Fallback to output tab.
  }
  return "output";
}

function readPanelHeight(): number {
  try {
    const raw = Number(window.localStorage.getItem(panelHeightKey));
    if (Number.isFinite(raw) && raw > 0) {
      return clampNumber(raw, MIN_PANEL_HEIGHT, MAX_PANEL_HEIGHT);
    }
  } catch {
    // Fallback to default height.
  }
  return DEFAULT_PANEL_HEIGHT;
}

function currentRoute(): RouteId {
  const id = window.location.hash.replace(/^#\/?/, "").split("?")[0] as RouteId;
  return routes.some((route) => route.id === id) ? id : "home";
}

function stateForError(error: unknown): BackendStatus["state"] {
  if (!(error instanceof DesktopIpcError)) return "disconnected";
  return ["DF620", "DF621", "DF622", "DF623"].includes(error.diagnostic.code)
    ? "unavailable"
    : "disconnected";
}

function workspaceStateLabel(state: WorkspaceResult["state"], t: (key: TranslationKey) => string): string {
  return t(({ not_selected: "status.workspaceNotSelected", missing: "status.workspaceMissing", valid: "status.workspaceReady", invalid: "status.workspaceInvalid", version_mismatch: "status.versionMismatch" } as const)[state]);
}

function serviceStateLabel(state: BackendStatus["state"], t: (key: TranslationKey) => string): string {
  return t(({ starting: "status.starting", connected: "status.ready", unavailable: "status.needsAttention", disconnected: "status.notReady" } as const)[state]);
}

function profileLabel(profile: ProfileCapability["id"], t: (key: TranslationKey) => string): string {
  return t(({ text: "profile.text", subtitle: "profile.subtitle", document: "profile.document", media: "profile.media" } as const)[profile]);
}

function urlClassLabel(urlClass: string, t: (key: TranslationKey) => string): string {
  return urlClass === "DIRECT_FILE" ? t("import.urlClass.direct") : t("import.urlClass.web");
}

function Icon({ name, size = 18 }: { name: string; size?: number }) {
  const common = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true as const,
  };

  const paths: Record<string, ReactNode> = {
    home: <><path d="m3 10 9-7 9 7" /><path d="M5 9v11h14V9" /><path d="M9 20v-6h6v6" /></>,
    source: <><path d="M12 16V4" /><path d="m7 9 5-5 5 5" /><path d="M4 16v4h16v-4" /></>,
    jobs: <><rect x="3" y="4" width="18" height="16" rx="3" /><path d="M8 9h8M8 13h5" /></>,
    datasets: <><ellipse cx="12" cy="5" rx="8" ry="3" /><path d="M4 5v7c0 1.7 3.6 3 8 3s8-1.3 8-3V5" /><path d="M4 12v7c0 1.7 3.6 3 8 3 2 0 3.9-.3 5.3-.9" /></>,
    review: <><path d="M8 4h12v16H8z" /><path d="M4 8H3v12h12v-1" /><path d="m11 12 2 2 4-4" /></>,
    search: <><circle cx="10.8" cy="10.8" r="6.8" /><path d="m16 16 5 5" /></>,
    export: <><path d="M12 15V3" /><path d="m7 8 5-5 5 5" /><path d="M4 14v6h16v-6" /></>,
    diagnostics: <><path d="M4 12h3l2-6 4 12 2-6h5" /><circle cx="12" cy="12" r="9" /></>,
    settings: <><circle cx="12" cy="12" r="3" /><path d="m19.4 15 .1.1 1.1 1.8-1.7 2.9-2.1-.5a8 8 0 0 1-1.7 1l-.4 2.2h-3.4l-.4-2.2a8 8 0 0 1-1.7-1l-2.1.5-1.7-2.9 1.1-1.8A8 8 0 0 1 6 13l-2-1 1-3.3 2.2-.2a8 8 0 0 1 1-1.7l-.6-2.1 3-1.7 1.7 1.3a8 8 0 0 1 2 0l1.7-1.3 3 1.7-.6 2.1a8 8 0 0 1 1 1.7l2.2.2 1 3.3-2 1a8 8 0 0 1-.3 2Z" transform="translate(-1 -1) scale(.92)" /></>,
    chevron: <path d="m9 18 6-6-6-6" />,
    close: <path d="M6 6l12 12M18 6 6 18" />,
    plus: <path d="M12 5v14M5 12h14" />,
    folder: <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z" />,
    brand: <path d="M2.5 8.5 H8 V7 H21.5 V9.5 H18 C16.5 11.5 16.5 14.5 17.8 16.5 H19.5 V18.5 H5.5 V16.5 H7.2 C8.5 14.5 8.5 12.5 7.4 11.2 C4.8 11 3.1 9.9 2.5 8.5 Z" />,
    sidebar: <><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M9 4v16" /></>,
    split: <><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M12 4v16" /></>,
    panel: <><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M3 14h18" /></>,
    spark: <><path d="m12 3 1.6 6.4L20 11l-6.4 1.6L12 19l-1.6-6.4L4 11l6.4-1.6L12 3Z" /><path d="m19 16 .7 2.3L22 19l-2.3.7L19 22l-.7-2.3L16 19l2.3-.7L19 16Z" /></>,
  };

  return <svg {...common}>{paths[name] ?? paths.spark}</svg>;
}

function defaultSplitFor(primary: RouteId): RouteId {
  if (primary === "sources" || primary === "jobs" || primary === "datasets" || primary === "review") return "studio";
  if (primary === "studio") return "eval";
  if (primary === "eval") return "studio";
  return "review";
}

function AppShell() {
  const { t, language, setLanguage } = useI18n();
  const [active, setActive] = useState<RouteId>(currentRoute);
  const [openTabs, setOpenTabs] = useState<RouteId[]>(() => readOpenTabs(currentRoute()));
  const [splitRoute, setSplitRoute] = useState<RouteId | null>(null);
  const [splitRatio, setSplitRatio] = useState(0.5);
  const [tabMenuOpen, setTabMenuOpen] = useState(false);
  const [breadcrumbMenuOpen, setBreadcrumbMenuOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(readSidebarCollapsed);
  const [sidebarWidth, setSidebarWidth] = useState<number>(readSidebarWidth);
  const [panelOpen, setPanelOpen] = useState<boolean>(readPanelOpen);
  const [panelTab, setPanelTab] = useState<BottomPanelTab>(readPanelTab);
  const [panelHeight, setPanelHeight] = useState<number>(readPanelHeight);
  const [isResizing, setIsResizing] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [paletteEntities, setPaletteEntities] = useState<CommandPaletteItem[]>([]);
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [droppedWeights, setDroppedWeights] = useState<DroppedWeightsResult | null>(null);
  const [recentWorkspaces, setRecentWorkspaces] = useState<RecentWorkspaceItem[]>([]);
  const [recentMenuOpen, setRecentMenuOpen] = useState(false);
  const [theme, setTheme] = useState<Theme>(readTheme);
  const [backend, setBackend] = useState<BackendStatus>({ state: "starting", diagnostic: null });
  const [backendVersion, setBackendVersion] = useState("");
  const [workspace, setWorkspace] = useState<WorkspaceResult>({ state: "not_selected" });
  const workspaceRef = useRef(workspace);
  const workspaceGeneration = useRef(0);
  const workspaceRequest = useRef(0);
  const workspaceSwitching = useRef(false);
  const [workspaceLoaded, setWorkspaceLoaded] = useState(false);
  const [onboardingStep, setOnboardingStep] = useState<OnboardingStep>(null);
  const [workspaceIntent, setWorkspaceIntent] = useState<"open" | "create" | null>(null);
  const [jobs, setJobs] = useState<JobDetail[]>([]);
  const jobsFlight = useRef<{ generation: number; promise: Promise<void> } | null>(null);
  const pluginInstallation = usePluginInstallation();
  const [selectedFile, setSelectedFile] = useState<SelectedFile | null>(null);
  const [profiles, setProfiles] = useState<ProfileCapability[]>([]);
  const [selectedProfile, setSelectedProfile] = useState<string>("");
  const localIngestion = useRef<{ file: SelectedFile; result: SourceIngestResult } | null>(null);
  const selectedFileRef = useRef(selectedFile);
  selectedFileRef.current = selectedFile;
  const [sourceResult, setSourceResult] = useState<SourceIngestResult | null>(null);
  const [sftImportResult, setSftImportResult] = useState<StudioSftImportResult | null>(null);
  const [sftImportNonce, setSftImportNonce] = useState(0);
  const [urlDraft, setUrlDraft] = useState("");
  const [urlInspection, setUrlInspection] = useState<UrlInspection | null>(null);
  const [urlProfiles, setUrlProfiles] = useState<ProfileCapability[]>([]);
  const [selectedUrlProfile, setSelectedUrlProfile] = useState("");
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [helpOpen, setHelpOpen] = useState(false);
  const [agentAutoFollow, setAgentAutoFollow] = useState(true);
  const [liveIpcInfo, setLiveIpcInfo] = useState<LiveIpcStatus | null>(null);
  const [agentActivity, setAgentActivity] = useState<{
    active: boolean;
    actor: string;
    method: string;
    summary: string;
  } | null>(null);
  const [pendingGpuAction, setPendingGpuAction] = useState<{
    id: string;
    power?: "on" | "off" | "toggle";
    target?: string;
  } | null>(null);
  const route = routes.find((item) => item.id === active) ?? routes[0];
  const headingRef = useRef<HTMLHeadingElement>(null);
  const previousView = useRef<string | null>(null);
  const tabMenuRef = useRef<HTMLDivElement>(null);
  const breadcrumbMenuRef = useRef<HTMLDivElement>(null);
  const recentMenuRef = useRef<HTMLDivElement>(null);
  const splitContainerRef = useRef<HTMLDivElement>(null);
  const workspaceValidRef = useRef(false);
  const activeRouteRef = useRef<RouteId>(active);
  const agentAutoFollowRef = useRef(agentAutoFollow);
  const panelOpenRef = useRef(panelOpen);
  const panelTabRef = useRef<BottomPanelTab>(panelTab);
  const agentActivityTimerRef = useRef<number | null>(null);
  const navigateToRef = useRef<(id: RouteId, query?: string) => void>(() => undefined);
  workspaceValidRef.current = workspace.state === "valid" && backend.state === "connected";
  activeRouteRef.current = active;
  agentAutoFollowRef.current = agentAutoFollow;
  panelOpenRef.current = panelOpen;
  panelTabRef.current = panelTab;
  const showingOnboarding = active === "home" && onboardingStep !== null;
  const routeLabel = t(routeKeys[route.id].label);
  const helpRoute = (route.id === "home" ? "overview" : route.id === "sources" ? "import" : route.id) as HelpRoute;
  const closeHelp = useCallback(() => setHelpOpen(false), []);

  const refreshJobs = useCallback(async function refreshJobs(): Promise<void> {
    if (workspaceRef.current.state !== "valid") return;
    const generation = workspaceGeneration.current;
    if (jobsFlight.current) {
      const flight = jobsFlight.current;
      try { await flight.promise; }
      catch (error) { if (flight.generation === workspaceGeneration.current) throw error; }
      if (flight.generation !== workspaceGeneration.current) await refreshJobs();
      return;
    }
    const promise = (async () => {
      const result = await desktopIpc.listRecentJobs();
      if (generation !== workspaceGeneration.current) return;
      const next = Array.isArray(result?.jobs) ? result.jobs : [];
      setJobs((current) => JSON.stringify(current) === JSON.stringify(next) ? current : next);
    })();
    jobsFlight.current = { generation, promise };
    try { await promise; }
    finally { if (jobsFlight.current?.promise === promise) jobsFlight.current = null; }
  }, []);

  // Resolve identity before publishing; generations invalidate parent-owned async results.
  const loadWorkspace = useCallback(async (
    action: () => Promise<WorkspaceResult>,
    switching = false,
    knownId?: string,
    picker = false,
  ) => {
    if (!switching && workspaceSwitching.current) return null;
    const request = ++workspaceRequest.current;
    if (switching) {
      workspaceSwitching.current = true;
    }
    try {
      const result = await action();
      if (request !== workspaceRequest.current) return null;
      if (picker && result.state === "not_selected") return null;
      const recent = await desktopIpc.workspaceRecent().catch(() => ({ workspaces: [] }));
      if (request !== workspaceRequest.current) return null;
      const items = Array.isArray(recent?.workspaces) ? recent.workspaces : [];
      const workspaceId = knownId ?? result.workspaceId ?? items.find((item) => item.active)?.id
        ?? workspaceRef.current.workspaceId ?? `session-${workspaceGeneration.current}`;
      if (workspaceId !== workspaceRef.current.workspaceId || result.state !== workspaceRef.current.state) {
        workspaceGeneration.current += 1;
        resetWorkspaceSessionState();
      }
      const identified = { ...result, workspaceId };
      workspaceRef.current = identified;
      setRecentWorkspaces(items);
      setWorkspace(identified);
      setWorkspaceLoaded(true);
      return identified;
    } finally {
      if (request === workspaceRequest.current) workspaceSwitching.current = false;
    }
  }, []);

  const refreshWorkspace = useCallback(async () => {
    const result = await loadWorkspace(desktopIpc.workspaceCheck);
    if (result?.state === "valid") await refreshJobs();
    return result;
  }, [loadWorkspace, refreshJobs]);

  useEffect(() => {
    let active = true;
    const update = (status: BackendStatus) => {
      if (!active) return;
      setBackend((current) => JSON.stringify(current) === JSON.stringify(status) ? current : status);
      if (status.state !== "connected") setBackendVersion("");
    };
    const checkHealth = async () => {
      const health = await desktopIpc.healthPing();
      if (active) setBackendVersion(health?.dataforgeVersion?.trim() ?? "");
    };
    let initialized = false;
    const connect = async () => {
      try {
        update(await desktopIpc.initializeBackend());
        await checkHealth();
        const currentWorkspace = await loadWorkspace(desktopIpc.workspaceCheck);
        if (!active || !currentWorkspace) return;
        if (active) {
          setWorkspaceLoaded(true);
          setOnboardingStep(currentWorkspace.state === "valid" ? null : currentWorkspace.state === "not_selected" ? "welcome" : "workspace");
          if (currentWorkspace.state === "invalid" || currentWorkspace.state === "version_mismatch") {
            appendOutput({
              level: "warn",
              source: "workspace",
              message: `${workspaceStateLabel(currentWorkspace.state, t)}${currentWorkspace.displayName ? `: ${currentWorkspace.displayName}` : ""}`,
            });
          }
        }
        if (currentWorkspace.state === "valid") {
          await refreshJobs();
        }
        if (active && typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
          void desktopIpc.liveIpcStatus()
            .then((info) => {
              if (active) {
                setLiveIpcInfo(info);
                if (typeof info?.autoFollow === "boolean") {
                  agentAutoFollowRef.current = info.autoFollow;
                  setAgentAutoFollow(info.autoFollow);
                }
              }
            })
            .catch(() => undefined);
        }
        initialized = true;
        update({ state: "connected", diagnostic: null });
      } catch (error) {
        initialized = false;
        if (active) setWorkspaceLoaded(true);
        update({
          state: stateForError(error),
          diagnostic: error instanceof DesktopIpcError ? error.diagnostic : null,
        });
      }
    };
    let timer: number | undefined;
    const pollHealth = async () => {
      try {
        if (!initialized) await connect();
        else { await checkHealth(); update({ state: "connected", diagnostic: null }); }
      }
      catch (error) { initialized = false; update({ state: stateForError(error), diagnostic: error instanceof DesktopIpcError ? error.diagnostic : null }); }
      finally { if (active) timer = window.setTimeout(pollHealth, 5000); }
    };
    void connect().finally(() => { if (active) timer = window.setTimeout(pollHealth, 5000); });
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, []);

  useEffect(() => {
    if (backend.state !== "connected" || workspace.state !== "valid") return;
    let active = true;
    let timer: number | undefined;
    const pollJobs = async () => {
      try { await refreshJobs(); }
      catch { /* Keep the last successful snapshot. */ }
      finally { if (active) timer = window.setTimeout(pollJobs, 2500); }
    };
    timer = window.setTimeout(pollJobs, 2500);
    return () => { active = false; window.clearTimeout(timer); };
  }, [backend.state, workspace.state, refreshJobs]);

  useEffect(() => {
    const syncRoute = () => {
      const route = currentRoute();
      setActive(route);
      setSplitRoute((current) => current === route ? defaultSplitFor(route) : current);
    };
    window.addEventListener("hashchange", syncRoute);
    return () => window.removeEventListener("hashchange", syncRoute);
  }, []);

  const openTabsRef = useRef<RouteId[]>(openTabs);
  openTabsRef.current = openTabs;
  const chooseWorkspaceRef = useRef<() => void>(() => undefined);
  chooseWorkspaceRef.current = () => {
    void chooseWorkspace();
  };

  useEffect(() => {
    return subscribeWorkspacePick(() => {
      chooseWorkspaceRef.current();
    });
  }, []);

  useEffect(() => {
    if (!paletteOpen || workspace.state !== "valid" || backend.state !== "connected") {
      if (!paletteOpen) setPaletteEntities([]);
      return;
    }
    let cancelled = false;
    void Promise.allSettled([desktopIpc.listDatasets("15"), desktopIpc.studioOverview()]).then(([dsRes, ovRes]) => {
      if (cancelled) return;
      const dynamicItems: CommandPaletteItem[] = [];
      if (dsRes.status === "fulfilled" && Array.isArray(dsRes.value?.datasets)) {
        const dsGroup = t("palette.groupDatasets");
        for (const ds of dsRes.value.datasets.slice(0, 8)) {
          const name = ds.displayName ?? ds.datasetId ?? ds.manifestArtifactId;
          dynamicItems.push({
            id: `ds:${ds.manifestArtifactId}`,
            group: dsGroup,
            label: name,
            keywords: `dataset ${name} ${ds.manifestArtifactId}`,
            run: () => navigateTo("datasets", `dataset=${encodeURIComponent(ds.manifestArtifactId)}`),
          });
        }
      }
      if (ovRes.status === "fulfilled" && ovRes.value) {
        const runGroup = t("palette.groupRuns");
        const vecGroup = t("palette.groupVectors");
        for (const run of (Array.isArray(ovRes.value.runs) ? ovRes.value.runs : []).slice(0, 6)) {
          dynamicItems.push({
            id: `run:${run.run_id}`,
            group: runGroup,
            label: `${run.run_id} · ${run.base_model}`,
            keywords: `run ${run.run_id} ${run.kind} ${run.base_model} ${run.status}`,
            run: () => navigateTo(run.kind === "finetune" && run.artifacts?.adapter_zip_path ? "eval" : "studio", run.kind === "finetune" && run.artifacts?.adapter_zip_path ? `run=${encodeURIComponent(run.run_id)}` : undefined),
          });
        }
        for (const vec of (Array.isArray(ovRes.value.vectors) ? ovRes.value.vectors : []).slice(0, 6)) {
          dynamicItems.push({
            id: `vec:${vec.vector_id}`,
            group: vecGroup,
            label: `${vec.trait} · ${vec.base_model}`,
            keywords: `vector ${vec.vector_id} ${vec.trait} ${vec.base_model}`,
            run: () => navigateTo("eval", `vector=${encodeURIComponent(vec.vector_id)}`),
          });
        }
      }
      setPaletteEntities(dynamicItems);
    });
    return () => {
      cancelled = true;
    };
  }, [paletteOpen, workspace.state, workspace.workspaceId, backend.state, t]);

  useEffect(() => {
    setOpenTabs((prev) => (prev.includes(active) ? prev : [...prev, active]));
  }, [active]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const isEditable = target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName);
      const lower = event.key.toLowerCase();
      if ((event.metaKey || event.ctrlKey) && lower === "k") {
        event.preventDefault();
        setPaletteOpen((prev) => !prev);
      } else if ((event.metaKey || event.ctrlKey) && event.shiftKey && lower === "p") {
        event.preventDefault();
        setPaletteOpen(true);
      } else if ((event.metaKey || event.ctrlKey) && lower === "j") {
        event.preventDefault();
        setPanelOpen((prev) => !prev);
      } else if ((event.metaKey || event.ctrlKey) && !event.shiftKey && !event.altKey && (event.key === "`" || event.code === "Backquote")) {
        event.preventDefault();
        if (panelOpenRef.current && panelTabRef.current === "terminal") {
          setPanelOpen(false);
        } else {
          setPanelTab("terminal");
          setPanelOpen(true);
        }
      } else if ((event.metaKey || event.ctrlKey) && lower === "b" && !isEditable) {
        event.preventDefault();
        setSidebarCollapsed((prev) => !prev);
      } else if ((event.metaKey || event.ctrlKey) && event.key === "\\" && !isEditable) {
        event.preventDefault();
        setSplitRoute((prev) => (prev ? null : defaultSplitFor(activeRouteRef.current)));
      } else if ((event.metaKey || event.ctrlKey) && !event.shiftKey && !event.altKey && /^[1-9]$/.test(event.key) && !isEditable) {
        const targetTab = openTabsRef.current[Number(event.key) - 1];
        if (targetTab) {
          event.preventDefault();
          navigateTo(targetTab);
        }
      } else if (event.key === "Escape") {
        setPaletteOpen(false);
        setTabMenuOpen(false);
        setBreadcrumbMenuOpen(false);
        setRecentMenuOpen(false);
      }
    };
    const onPointerDown = (event: MouseEvent) => {
      if (tabMenuRef.current && !tabMenuRef.current.contains(event.target as Node)) {
        setTabMenuOpen(false);
      }
      if (breadcrumbMenuRef.current && !breadcrumbMenuRef.current.contains(event.target as Node)) {
        setBreadcrumbMenuOpen(false);
      }
      if (recentMenuRef.current && !recentMenuRef.current.contains(event.target as Node)) {
        setRecentMenuOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("mousedown", onPointerDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("mousedown", onPointerDown);
    };
  }, []);

  useEffect(() => {
    const view = `${active}:${showingOnboarding ? onboardingStep : "app"}`;
    if (previousView.current !== null && previousView.current !== view) {
      headingRef.current?.focus();
      const pageScroll = document.querySelector<HTMLElement>(".page-scroll");
      if (pageScroll) pageScroll.scrollTop = 0;
    }
    previousView.current = view;
  }, [active, onboardingStep, showingOnboarding]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem(themeKey, theme);
    } catch {
      // Appearance still works for this session if storage is unavailable.
    }
  }, [theme]);

  useEffect(() => {
    try {
      window.localStorage.setItem(openTabsKey, JSON.stringify(openTabs));
    } catch {
      // Tab order still works for this session if storage is unavailable.
    }
  }, [openTabs]);

  useEffect(() => {
    try {
      window.localStorage.setItem(sidebarCollapsedKey, String(sidebarCollapsed));
    } catch {
      // Sidebar toggle still works for this session if storage is unavailable.
    }
  }, [sidebarCollapsed]);

  useEffect(() => {
    document.documentElement.style.setProperty(
      "--sidebar-width",
      `${sidebarCollapsed ? 48 : sidebarWidth}px`,
    );
  }, [sidebarCollapsed, sidebarWidth]);

  useEffect(() => {
    try {
      window.localStorage.setItem(sidebarWidthKey, String(sidebarWidth));
    } catch {
      // Width still works in memory if storage is unavailable.
    }
  }, [sidebarWidth]);

  useEffect(() => {
    try {
      window.localStorage.setItem(panelOpenKey, String(panelOpen));
    } catch {
      // Panel toggle still works in memory if storage is unavailable.
    }
  }, [panelOpen]);

  useEffect(() => {
    try {
      window.localStorage.setItem(panelTabKey, panelTab);
    } catch {
      // Panel tab still works in memory if storage is unavailable.
    }
  }, [panelTab]);

  useEffect(() => {
    document.documentElement.style.setProperty("--panel-height", `${panelHeight}px`);
    try {
      window.localStorage.setItem(panelHeightKey, String(panelHeight));
    } catch {
      // Panel height still works in memory if storage is unavailable.
    }
  }, [panelHeight]);

  const handleAgentSyncEvent = useCallback((event: AgentSyncEvent) => {
    if (agentActivityTimerRef.current !== null) {
      window.clearTimeout(agentActivityTimerRef.current);
      agentActivityTimerRef.current = null;
    }
    const actor = redactSensitiveText(event.actor || "agent");
    setAgentActivity({
      active: event.phase === "started",
      actor,
      method: redactSensitiveText(event.method),
      summary: redactSensitiveText(event.summary),
    });
    if (event.phase !== "started") {
      agentActivityTimerRef.current = window.setTimeout(() => {
        setAgentActivity(null);
      }, 4500);
    }

    const level =
      event.phase === "failed" ? "error" : event.phase === "completed" ? "success" : "info";
    const summaryPart = event.summary ? ` — ${event.summary}` : "";
    const errorPart = event.error ? ` (${event.error})` : "";
    appendOutput({
      level,
      source: "agent-cli",
      message: `${actor} · ${event.method}${summaryPart}${errorPart}`,
    });
    if (event.phase !== "started" && actor !== "terminal") {
      const detailParts = [
        event.summary ? event.summary : "",
        event.targetRoute ? `route -> #${event.targetRoute}` : "",
        event.splitRoute !== undefined ? `split -> ${event.splitRoute || "off"}` : "",
        event.error ? event.error : "",
      ].filter(Boolean);
      appendCliFeed({
        source: "agent",
        actor,
        command: event.method,
        method: event.method,
        ok: event.phase !== "failed",
        phase: event.phase,
        durationMs: event.durationMs,
        output: detailParts.join(" · ") || event.phase,
      });
    }

    if (event.method === "live.ui.toast") {
      const kind =
        event.targetQuery === "success" ||
        event.targetQuery === "warning" ||
        event.targetQuery === "error"
          ? event.targetQuery
          : "info";
      pushToast({ kind, title: event.summary, detail: event.error });
    } else if (event.method === "live.ui.follow") {
      const nextFollow = event.targetQuery !== "off";
      agentAutoFollowRef.current = nextFollow;
      setAgentAutoFollow(nextFollow);
    } else if (event.method === "live.workspace.open" && event.phase === "completed") {
      void refreshWorkspace()
        .then((ws) => {
          if (ws?.state === "valid") setOnboardingStep(null);
        })
        .catch(() => undefined);
      void refreshJobs().catch(() => undefined);
    }

    const target = event.targetRoute;
    const isRouteValid =
      typeof target === "string" && routes.some((item) => item.id === target);
    const shouldFollow =
      event.method === "live.ui.navigate" || agentAutoFollowRef.current;
    if (isRouteValid && shouldFollow) {
      navigateToRef.current(target as RouteId, event.targetQuery || undefined);
    }

    if (event.splitRoute !== undefined) {
      if (event.splitRoute === "") {
        setSplitRoute(null);
      } else if (routes.some((item) => item.id === event.splitRoute)) {
        setSplitRoute(event.splitRoute as RouteId);
      }
    }

    if (event.gpuAction && event.gpuAction.power) {
      setPendingGpuAction({
        id: event.opId,
        power: event.gpuAction.power,
        target: event.gpuAction.target,
      });
    }

    if (event.phase === "completed" || event.gpuAction || (event.refreshScopes?.length ?? 0) > 0) {
      const scopes = event.refreshScopes ?? [];
      if (scopes.includes("jobs") || scopes.includes("workspace")) {
        void refreshJobs().catch(() => undefined);
      }
      if (scopes.includes("workspace")) {
        void refreshWorkspace().catch(() => undefined);
      }
      notifyAgentPageSubscribers(event);
    }
  }, [refreshJobs, refreshWorkspace]);

  useEffect(() => {
    return subscribeAgentCommands(handleAgentSyncEvent);
  }, [handleAgentSyncEvent]);

  useEffect(() => {
    if (typeof window === "undefined" || !("__TAURI_INTERNALS__" in window)) return;
    void desktopIpc.liveReportUiState(active, splitRoute, agentAutoFollow).catch(() => undefined);
  }, [active, splitRoute, agentAutoFollow]);

  useEffect(() => {
    if (typeof window === "undefined" || !("__TAURI_INTERNALS__" in window)) return;
    let disposed = false;
    const unlisteners: Array<() => void> = [];
    void import("@tauri-apps/api/event")
      .then(async ({ listen }) => {
        if (disposed) return;
        const u0 = await listen<AgentSyncEvent>("dataforge:agent-sync", (event) => {
          if (event.payload) handleAgentSyncEvent(event.payload);
        });
        const u1 = await listen<{ dragging?: boolean }>("dataforge:drag-state", (event) => {
          setIsDraggingFile(Boolean(event.payload?.dragging));
        });
        const u2 = await listen<DroppedFileEventPayload>("dataforge:file-dropped", async (event) => {
          setIsDraggingFile(false);
          const payload = event.payload;
          if (!payload) return;
          if (!workspaceValidRef.current) {
            pushToast({ kind: "warning", title: t("drop.needWorkspace") });
            appendOutput({ level: "warn", source: "drop", message: t("drop.needWorkspace") });
            return;
          }
          if (payload.kind === "unsupported") {
            const msg = t("drop.unsupported", { name: payload.displayName });
            pushToast({ kind: "warning", title: msg });
            appendOutput({ level: "warn", source: "drop", message: msg });
            return;
          }
          const generation = workspaceGeneration.current;
          try {
            if (payload.kind === "source") {
              const selected = await desktopIpc.acceptDroppedSource();
              if (!selected || generation !== workspaceGeneration.current) return;
              setSelectedFile(selected);
              selectedFileRef.current = selected;
              localIngestion.current = null;
              setSourceResult(null);
              const prof = await desktopIpc.listProfiles();
              if (generation !== workspaceGeneration.current) return;
              setProfiles(prof.profiles);
              setSelectedProfile(prof.profiles.find((item) => item.available)?.id ?? "");
              navigateTo("sources");
              const msg = t("drop.sourceReady", { name: selected.displayName });
              pushToast({ kind: "success", title: msg });
              appendOutput({ level: "success", source: "drop", message: msg });
            } else if (payload.kind === "pairs") {
              const imported = await desktopIpc.importDroppedPairs();
              if (!imported || generation !== workspaceGeneration.current) return;
              setSftImportResult(imported);
              setSftImportNonce((n) => n + 1);
              if (activeRouteRef.current !== "studio") {
                navigateTo("sources");
              }
              const msg = t("drop.pairsImported", {
                count: imported.accepted_count,
                name: imported.display_name || payload.displayName,
              });
              pushToast({ kind: "success", title: msg });
              appendOutput({ level: "success", source: "drop", message: msg });
            } else if (payload.kind === "weights") {
              const weights = await desktopIpc.acceptDroppedWeights();
              if (!weights || generation !== workspaceGeneration.current) return;
              setDroppedWeights(weights);
              navigateTo("eval");
              const msg = t("drop.weightsReady", { name: weights.displayName });
              pushToast({ kind: "success", title: msg });
              appendOutput({ level: "success", source: "drop", message: msg });
            }
          } catch (error) {
            if (generation !== workspaceGeneration.current) return;
            const detail = error instanceof DesktopIpcError ? error.diagnostic.code : undefined;
            pushToast({ kind: "error", title: t("common.error.action"), detail });
            appendOutput({ level: "error", source: "drop", message: detail ?? t("common.error.action") });
          }
        });
        if (disposed) {
          u0();
          u1();
          u2();
        } else {
          unlisteners.push(u0, u1, u2);
        }
      })
      .catch(() => undefined);
    return () => {
      disposed = true;
      for (const unlisten of unlisteners) unlisten();
    };
  }, [t, handleAgentSyncEvent]);

  const link = (id: RouteId) => `#/${id}`;
  const closedRoutes = routes.filter((item) => !openTabs.includes(item.id));
  const tabMenuRoutes = closedRoutes.length > 0 ? closedRoutes : routes;

  function navigateTo(id: RouteId, query?: string) {
    window.location.hash = query ? `#/${id}?${query}` : `#/${id}`;
    setActive(id);
    setOpenTabs((prev) => (prev.includes(id) ? prev : [...prev, id]));
    setSplitRoute((prev) => (prev === id ? defaultSplitFor(id) : prev));
    setTabMenuOpen(false);
    setBreadcrumbMenuOpen(false);
  }
  navigateToRef.current = navigateTo;

  function toggleSplitView() {
    setSplitRoute((prev) => (prev ? null : defaultSplitFor(active)));
  }

  function startSplitResize(event: ReactMouseEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsResizing(true);
    const onMove = (moveEvent: MouseEvent) => {
      const container = splitContainerRef.current;
      if (!container) return;
      const rect = container.getBoundingClientRect();
      if (rect.width <= 0) return;
      const ratio = (moveEvent.clientX - rect.left) / rect.width;
      setSplitRatio(clampNumber(Math.round(ratio * 100) / 100, 0.28, 0.72));
    };
    const onUp = () => {
      setIsResizing(false);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }

  function closeTab(id: RouteId) {
    if (openTabs.length <= 1) return;
    const idx = openTabs.indexOf(id);
    const nextTabs = openTabs.filter((item) => item !== id);
    setOpenTabs(nextTabs);
    if (active === id) {
      const nextId = nextTabs[Math.min(idx, nextTabs.length - 1)] ?? "home";
      window.location.hash = `#/${nextId}`;
      setActive(nextId);
    }
  }

  function cycleTheme() {
    setTheme((prev) => (prev === "system" ? "light" : prev === "light" ? "dark" : "system"));
  }

  function toggleLanguage() {
    setLanguage(language === "en" ? "vi" : "en");
  }

  async function runAction(action: (isCurrent: () => boolean) => Promise<void>, changesWorkspace = false) {
    if (busy) return;
    const generation = workspaceGeneration.current;
    setBusy(true);
    setActionError(null);
    try {
      await action(() => generation === workspaceGeneration.current);
    } catch (error) {
      if (!changesWorkspace && generation !== workspaceGeneration.current) return;
      setActionError(error instanceof DesktopIpcError
        ? `${t("common.error.action")} (${error.diagnostic.code})`
        : t("common.error.action"));
    } finally {
      setBusy(false);
    }
  }

  function resetWorkspaceSessionState() {
    setJobs([]);
    setSelectedFile(null);
    selectedFileRef.current = null;
    localIngestion.current = null;
    setProfiles([]);
    setSourceResult(null);
    setSftImportResult(null);
    setUrlInspection(null);
    setUrlProfiles([]);
    setSelectedUrlProfile("");
    setUrlDraft("");
    setSelectedProfile("");
    setDroppedWeights(null);
    setPendingGpuAction(null);
    setPaletteEntities([]);
  }

  async function chooseWorkspace(intent?: "open" | "create") {
    setRecentMenuOpen(false);
    setWorkspaceIntent(intent ?? null);
    await runAction(async () => {
      const result = await loadWorkspace(desktopIpc.selectWorkspace, true, undefined, true);
      if (!result) return;
      if (result.state === "valid") {
        if (onboardingStep) setOnboardingStep("readiness");
        await refreshJobs();
        const wsName = result.displayName ?? t("status.workspaceReady");
        pushToast({ kind: "success", title: t("toast.workspaceSwitched", { name: wsName }) });
        appendOutput({ level: "success", source: "workspace", message: t("toast.workspaceSwitched", { name: wsName }) });
      } else if (onboardingStep) {
        setOnboardingStep("workspace");
      }
    }, true);
  }

  async function switchRecentWorkspace(id: string) {
    setRecentMenuOpen(false);
    await runAction(async () => {
      const result = await loadWorkspace(() => desktopIpc.workspaceSelectRecent(id), true, id);
      if (!result) return;
      if (result.state === "valid") {
        setOnboardingStep(null);
        await refreshJobs();
        const wsName = result.displayName ?? t("status.workspaceReady");
        pushToast({ kind: "success", title: t("toast.workspaceSwitched", { name: wsName }) });
        appendOutput({ level: "success", source: "workspace", message: t("toast.workspaceSwitched", { name: wsName }) });
      }
    }, true);
  }

  async function initializeWorkspace() {
    await runAction(async () => {
      const result = await loadWorkspace(desktopIpc.initializeWorkspace, true);
      if (!result) return;
      if (result.state === "valid") {
        if (onboardingStep) setOnboardingStep("readiness");
        await refreshJobs();
        const wsName = result.displayName ?? t("status.workspaceReady");
        pushToast({ kind: "success", title: t("toast.workspaceSwitched", { name: wsName }) });
        appendOutput({ level: "success", source: "workspace", message: t("toast.workspaceSwitched", { name: wsName }) });
      }
    }, true);
  }

  async function clearRememberedWorkspace() {
    setRecentMenuOpen(false);
    await runAction(async () => {
      await loadWorkspace(desktopIpc.clearWorkspace, true);
      if (activeRouteRef.current === "home") {
        setOnboardingStep("workspace");
      }
      const msg = t("workspace.recoveryCleared");
      pushToast({ kind: "info", title: msg });
      appendOutput({ level: "info", source: "workspace", message: msg });
    }, true);
  }

  async function chooseSource() {
    await runAction(async (isCurrent) => {
      const selected = await desktopIpc.selectSourceFile();
      if (!selected || !isCurrent()) return;
      setSelectedFile(selected);
      selectedFileRef.current = selected;
      localIngestion.current = null;
      setSourceResult(null);
      const result = await desktopIpc.listProfiles();
      if (!isCurrent()) return;
      setProfiles(result.profiles);
      setSelectedProfile(result.profiles.find((item) => item.available)?.id ?? "");
    });
  }

  async function importSftPairs() {
    await runAction(async (isCurrent) => {
      const imported = await desktopIpc.studioImportPairsFile();
      if (!isCurrent()) return;
      if (imported) {
        setSftImportResult(imported);
        setSftImportNonce((n) => n + 1);
        const msg = t("drop.pairsImported", {
          count: imported.accepted_count,
          name: imported.display_name,
        });
        pushToast({ kind: "success", title: msg });
        appendOutput({ level: "success", source: "import", message: msg });
      }
    });
  }

  async function inspectUrl() {
    const requestedUrl = urlDraft.trim();
    if (!requestedUrl || workspace.state !== "valid") return;
    await runAction(async (isCurrent) => {
      setUrlInspection(null);
      setUrlProfiles([]);
      setSelectedUrlProfile("");
      const inspected = await desktopIpc.inspectUrl(requestedUrl);
      if (!isCurrent()) return;
      const availableProfiles = await desktopIpc.listProfilesForSuffix(inspected.logicalSuffix);
      if (!isCurrent()) return;
      setUrlInspection(inspected);
      setUrlProfiles(availableProfiles.profiles);
      setSelectedUrlProfile(availableProfiles.profiles.find((item) => item.available)?.id ?? "");
    });
  }

  function changeUrl(value: string) {
    setUrlDraft(value);
    setUrlInspection(null);
    setUrlProfiles([]);
    setSelectedUrlProfile("");
  }

  async function importUrlAndStart() {
    if (!urlInspection || !selectedUrlProfile) return;
    await runAction(async (isCurrent) => {
      const imported = await desktopIpc.ingestUrl(urlInspection.canonicalUrl);
      if (!isCurrent()) return;
      setSourceResult(imported);
      await desktopIpc.submitJob(imported.materializationId, selectedUrlProfile);
      if (!isCurrent()) return;
      await refreshJobs();
      if (!isCurrent()) return;
      pushToast({ kind: "success", title: t("toast.jobSubmitted") });
      appendOutput({ level: "success", source: "jobs", message: `${t("toast.jobSubmitted")} (${selectedUrlProfile})` });
      window.location.hash = "#/jobs";
    });
  }

  async function importAndStart() {
    if (!selectedFile || !selectedProfile) return;
    await runAction(async (isCurrent) => {
      const file = selectedFile;
      const imported = localIngestion.current?.file === file
        ? localIngestion.current.result
        : await desktopIpc.ingestSelectedFile();
      if (!isCurrent() || selectedFileRef.current !== file) return;
      localIngestion.current = { file, result: imported };
      setSourceResult(imported);
      await desktopIpc.submitJob(imported.materializationId, selectedProfile);
      if (!isCurrent()) return;
      await refreshJobs();
      if (!isCurrent()) return;
      pushToast({ kind: "success", title: t("toast.jobSubmitted") });
      appendOutput({ level: "success", source: "jobs", message: `${t("toast.jobSubmitted")} (${selectedProfile})` });
      window.location.hash = "#/jobs";
    });
  }

  async function changeJob(jobId: string, operation: "cancel" | "resume" | "retry") {
    await runAction(async (isCurrent) => {
      if (operation === "cancel") await desktopIpc.cancelJob(jobId);
      else if (operation === "resume") await desktopIpc.resumeJob(jobId);
      else await desktopIpc.retryJob(jobId);
      if (!isCurrent()) return;
      await refreshJobs();
      if (!isCurrent()) return;
      const msg = t("toast.jobUpdated", { state: operation });
      pushToast({ kind: "info", title: msg });
      appendOutput({ level: "info", source: "jobs", message: `${msg} · ${jobId}` });
    });
  }

  function startSidebarResize(event: ReactMouseEvent<HTMLDivElement>) {
    if (sidebarCollapsed) return;
    event.preventDefault();
    setIsResizing(true);
    const onMove = (moveEvent: MouseEvent) => {
      setSidebarWidth(clampNumber(moveEvent.clientX, MIN_SIDEBAR_WIDTH, MAX_SIDEBAR_WIDTH));
    };
    const onUp = () => {
      setIsResizing(false);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }

  function startPanelResize(event: ReactMouseEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsResizing(true);
    const onMove = (moveEvent: MouseEvent) => {
      const nextHeight = window.innerHeight - 24 - moveEvent.clientY;
      setPanelHeight(clampNumber(nextHeight, MIN_PANEL_HEIGHT, MAX_PANEL_HEIGHT));
    };
    const onUp = () => {
      setIsResizing(false);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }

  const runningJobCount = jobs.filter((job) => job.state === "RUNNING" || job.state === "QUEUED").length;

  const paletteCommands = useMemo<CommandPaletteItem[]>(() => {
    const navGroup = t("palette.groupNavigation");
    const wsGroup = t("palette.groupWorkspace");
    const wbGroup = t("palette.groupWorkbench");
    const actGroup = t("palette.groupActions");
    const readyForActions = workspace.state === "valid" && backend.state === "connected";

    const items: CommandPaletteItem[] = routes.map((item) => ({
      id: `nav:${item.id}`,
      group: navGroup,
      label: t(routeKeys[item.id].label),
      keywords: `${item.id} ${item.label}`,
      run: () => navigateTo(item.id),
    }));

    items.push({
      id: "ws:open",
      group: wsGroup,
      label: t("statusbar.openOtherWorkspace"),
      keywords: "workspace folder open",
      disabled: backend.state !== "connected",
      run: () => void chooseWorkspace("open"),
    });

    for (const recent of recentWorkspaces) {
      items.push({
        id: `ws:recent:${recent.id}`,
        group: wsGroup,
        label: t("palette.switchWorkspaceTo", { name: recent.displayName }),
        keywords: `workspace ${recent.displayName}`,
        disabled: backend.state !== "connected",
        run: () => void switchRecentWorkspace(recent.id),
      });
    }

    items.push(
      {
        id: "wb:sidebar",
        group: wbGroup,
        label: t("palette.toggleSidebar"),
        keywords: "sidebar collapse",
        shortcut: "⌘B",
        run: () => setSidebarCollapsed((prev) => !prev),
      },
      {
        id: "wb:panel",
        group: wbGroup,
        label: t("palette.togglePanel"),
        keywords: "panel output jobs qa terminal",
        shortcut: "⌘J",
        run: () => setPanelOpen((prev) => !prev),
      },
      {
        id: "wb:terminal",
        group: wbGroup,
        label: t("palette.openTerminal"),
        keywords: "cli terminal dforge command shell",
        shortcut: "⌘`",
        run: () => {
          setPanelTab("terminal");
          setPanelOpen(true);
        },
      },
      {
        id: "wb:closeTab",
        group: wbGroup,
        label: t("palette.closeTab"),
        keywords: "tab close",
        disabled: openTabs.length <= 1,
        run: () => closeTab(active),
      },
      {
        id: "wb:split",
        group: wbGroup,
        label: t("palette.splitView"),
        keywords: "split pane view compare",
        shortcut: "⌘\\",
        disabled: showingOnboarding,
        run: toggleSplitView,
      },
      {
        id: "wb:theme",
        group: wbGroup,
        label: t("palette.cycleTheme"),
        keywords: "theme dark light system color",
        run: cycleTheme,
      },
      {
        id: "wb:lang",
        group: wbGroup,
        label: t("palette.toggleLanguage"),
        keywords: "language english vietnamese i18n",
        run: toggleLanguage,
      },
      {
        id: "act:probe",
        group: actGroup,
        label: t("palette.runProbe"),
        keywords: "probe gpu hardware python local",
        disabled: !readyForActions,
        run: async () => {
          try {
            const probe = await desktopIpc.studioLocalProbe();
            const summary = `${probe.cuda_device_name ?? probe.accelerator} · ${probe.system_ram_gb ?? "?"} GB RAM`;
            pushToast({ kind: "success", title: t("toast.probeComplete"), detail: summary });
            appendOutput({ level: "success", source: "probe", message: summary });
            navigateTo("studio");
          } catch (error) {
            const code = error instanceof DesktopIpcError ? error.diagnostic.code : undefined;
            pushToast({ kind: "error", title: t("common.error.action"), detail: code });
            appendOutput({ level: "error", source: "probe", message: code ?? t("common.error.action") });
          }
        },
      },
      {
        id: "act:doctor",
        group: actGroup,
        label: t("palette.runDoctor"),
        keywords: "diagnostics doctor check health",
        disabled: !readyForActions,
        run: async () => {
          try {
            const doctor = await desktopIpc.diagnosticDoctor();
            const passed = doctor.reports.filter((report) => report.ok).length;
            const title = t("toast.doctorComplete", { passed });
            pushToast({ kind: "info", title });
            appendOutput({ level: "info", source: "doctor", message: title });
            navigateTo("diagnostics");
          } catch (error) {
            const code = error instanceof DesktopIpcError ? error.diagnostic.code : undefined;
            pushToast({ kind: "error", title: t("common.error.action"), detail: code });
            appendOutput({ level: "error", source: "doctor", message: code ?? t("common.error.action") });
          }
        },
      },
      {
        id: "act:jobs",
        group: actGroup,
        label: t("palette.refreshJobs"),
        keywords: "jobs refresh",
        disabled: !readyForActions,
        run: async () => {
          await refreshJobs();
          appendOutput({ level: "info", source: "jobs", message: t("palette.refreshJobs") });
        },
      },
      {
        id: "act:update",
        group: actGroup,
        label: t("palette.checkUpdates"),
        keywords: "update version upgrade settings",
        run: () => navigateTo("settings"),
      },
    );

    if (paletteEntities.length > 0) {
      items.push(...paletteEntities);
    }

    return items;
  }, [active, backend.state, language, openTabs.length, paletteEntities, recentWorkspaces, showingOnboarding, t, workspace.state]);

  function renderRouteBody(targetRouteId: RouteId) {
    const targetRoute = routes.find((item) => item.id === targetRouteId) ?? routes[0];
    if (targetRouteId === "home") {
      if (!workspaceLoaded) {
        return <div className="empty-inline" role="status" aria-live="polite">{t("onboarding.connecting")}</div>;
      }
      if (onboardingStep) {
        return (
          <OnboardingPage
            step={onboardingStep}
            backend={backend}
            workspace={workspace}
            workspaceIntent={workspaceIntent}
            recentWorkspaces={recentWorkspaces}
            busy={busy}
            onBegin={() => setOnboardingStep("workspace")}
            onChooseWorkspace={chooseWorkspace}
            onInitializeWorkspace={initializeWorkspace}
            onClearWorkspace={() => void clearRememberedWorkspace()}
            onSwitchRecent={(id) => void switchRecentWorkspace(id)}
            onOpenDataForge={() => setOnboardingStep(null)}
          />
        );
      }
      return <HomePage go={link} backend={backend} workspace={workspace} jobs={jobs} onChooseWorkspace={chooseWorkspace} onInitializeWorkspace={initializeWorkspace} />;
    }
    if (targetRouteId === "sources") {
      return <SourcesPage workspace={workspace} selectedFile={selectedFile} profiles={profiles} selectedProfile={selectedProfile} sourceResult={localIngestion.current?.file === selectedFile ? localIngestion.current.result : null} sftImportResult={sftImportResult} urlDraft={urlDraft} urlInspection={urlInspection} urlProfiles={urlProfiles} selectedUrlProfile={selectedUrlProfile} busy={busy} onUrlChange={changeUrl} onInspectUrl={inspectUrl} onSelectUrlProfile={setSelectedUrlProfile} onImportUrlAndStart={importUrlAndStart} onChooseWorkspace={chooseWorkspace} onInitializeWorkspace={initializeWorkspace} onChooseSource={chooseSource} onImportSftPairs={importSftPairs} onSelectProfile={setSelectedProfile} onImportAndStart={importAndStart} />;
    }
    if (targetRouteId === "jobs") {
      return <JobsPage jobs={jobs} workspace={workspace} sourceResult={sourceResult} busy={busy} onRefresh={() => runAction(async () => { await refreshWorkspace(); })} onChange={changeJob} />;
    }
    if (targetRouteId === "datasets") {
      return <DatasetsPage ready={workspace.state === "valid" && backend.state === "connected"} />;
    }
    if (targetRouteId === "review") {
      return <ReviewPage ready={workspace.state === "valid" && backend.state === "connected"} />;
    }
    if (targetRouteId === "search") {
      return <SearchPage ready={workspace.state === "valid" && backend.state === "connected"} />;
    }
    if (targetRouteId === "export") {
      return <ExportPage ready={workspace.state === "valid" && backend.state === "connected"} />;
    }
    if (targetRouteId === "studio") {
      return (
        <ModelStudioPage
          ready={workspace.state === "valid" && backend.state === "connected"}
          workspace={workspace}
          backend={backend}
          pairsRefreshNonce={sftImportNonce}
          pendingGpuAction={pendingGpuAction}
          onConsumePendingGpuAction={(id) =>
            setPendingGpuAction((prev) => (prev?.id === id ? null : prev))
          }
          onChooseWorkspace={chooseWorkspace}
          onInitializeWorkspace={initializeWorkspace}
        />
      );
    }
    if (targetRouteId === "eval") {
      return (
        <EvalLabPage
          ready={workspace.state === "valid" && backend.state === "connected"}
          workspace={workspace}
          backend={backend}
          droppedWeights={droppedWeights}
          onConsumeDroppedWeights={() => setDroppedWeights(null)}
          onChooseWorkspace={chooseWorkspace}
          onInitializeWorkspace={initializeWorkspace}
        />
      );
    }
    if (targetRouteId === "settings") {
      return (
        <SettingsPage
          pluginInstallation={pluginInstallation}
          theme={theme}
          setTheme={setTheme}
          language={language}
          setLanguage={setLanguage}
          liveIpcInfo={liveIpcInfo}
          agentAutoFollow={agentAutoFollow}
          onToggleAutoFollow={(next) => {
            setAgentAutoFollow(next);
            if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
              void desktopIpc.liveSetAutoFollow(next).catch(() => undefined);
            }
          }}
        />
      );
    }
    if (targetRouteId === "diagnostics") {
      return <DiagnosticsPage backend={backend} workspace={workspace} />;
    }
    return <EmptyPage route={targetRoute} />;
  }

  return (
    <div className={`desktop-shell${sidebarCollapsed ? " sidebar-collapsed" : ""}${isResizing ? " is-resizing" : ""}`}>
      <aside className={`sidebar${sidebarCollapsed ? " collapsed" : ""}`} aria-label={t("app.localWorkspace")}>
        <a className="brand" href={link("home")} aria-label={t("nav.overview")}>
          <span className="brand-mark" aria-hidden="true"><Icon name="brand" size={16} /></span>
          <span className="brand-copy">
            <span className="brand-name">DataForge</span>
          </span>
        </a>

        <nav className="primary-nav" aria-label={t("app.mainNavigation")}>
          {(["start", "step1", "step2", "step3", "system"] as const).map((group) => {
            const groupRoutes = routes.filter((item) => item.stepGroup === group);
            const title = t(stepGroupHeadings[group]);
            return (
              <div className="nav-group" key={group}>
                <h2 className="nav-heading">{title}</h2>
                {groupRoutes.map((item) => {
                  const label = t(routeKeys[item.id].label);
                  const tooltip = item.stepNumber
                    ? `${t("nav.stepPrefix", { n: item.stepNumber })} · ${label}`
                    : label;
                  return (
                    <a
                      key={item.id}
                      className={`nav-link${item.secondary ? " nav-link-secondary" : ""}${active === item.id ? " active" : ""}`}
                      href={link(item.id)}
                      title={tooltip}
                      data-tooltip={sidebarCollapsed ? tooltip : undefined}
                      aria-current={active === item.id ? "page" : undefined}
                    >
                      {sidebarCollapsed ? (
                        <>
                          <Icon name={item.icon} size={17} />
                          {item.stepNumber && (
                            <span className="nav-step-pill" aria-hidden="true">{item.stepNumber}</span>
                          )}
                        </>
                      ) : item.stepNumber ? (
                        <span className="nav-step-badge" aria-hidden="true">{item.stepNumber}</span>
                      ) : (
                        <Icon name={item.icon} />
                      )}
                      <span className="nav-link-label">{label}</span>
                      {active === item.id && <span className="nav-active-mark" aria-hidden="true" />}
                    </a>
                  );
                })}
              </div>
            );
          })}
        </nav>

        {!sidebarCollapsed && (
          <div
            className="sidebar-sash"
            role="separator"
            aria-orientation="vertical"
            aria-label={t("workbench.resizeSidebar")}
            tabIndex={0}
            onMouseDown={startSidebarResize}
            onDoubleClick={() => setSidebarWidth(DEFAULT_SIDEBAR_WIDTH)}
            onKeyDown={(event) => {
              if (event.key === "ArrowRight") {
                event.preventDefault();
                setSidebarWidth((prev) => clampNumber(prev + 12, MIN_SIDEBAR_WIDTH, MAX_SIDEBAR_WIDTH));
              } else if (event.key === "ArrowLeft") {
                event.preventDefault();
                setSidebarWidth((prev) => clampNumber(prev - 12, MIN_SIDEBAR_WIDTH, MAX_SIDEBAR_WIDTH));
              }
            }}
          />
        )}
      </aside>

      <main className="main-panel">
        <header className="editor-tabs-bar">
          <button
            type="button"
            className="sidebar-toggle"
            aria-label={t("app.toggleSidebar")}
            title="⌘B"
            aria-expanded={!sidebarCollapsed}
            onClick={() => setSidebarCollapsed((prev) => !prev)}
          >
            <Icon name="sidebar" size={16} />
          </button>

          <div className="editor-tabs-list" role="tablist" aria-label={t("app.openTabs")}>
            {openTabs.map((tabId) => {
              const tabRoute = routes.find((item) => item.id === tabId) ?? routes[0];
              const tabLabel = t(routeKeys[tabId].label);
              return (
                <div
                  key={tabId}
                  className={`editor-tab${active === tabId ? " active" : ""}`}
                  onMouseDown={(event) => {
                    if (event.button === 1 && openTabs.length > 1) {
                      event.preventDefault();
                    }
                  }}
                  onAuxClick={(event) => {
                    if (event.button === 1 && openTabs.length > 1) {
                      event.preventDefault();
                      closeTab(tabId);
                    }
                  }}
                >
                  <button
                    type="button"
                    role="tab"
                    aria-selected={active === tabId}
                    className="editor-tab-trigger"
                    onClick={() => navigateTo(tabId)}
                  >
                    <Icon name={tabRoute.icon} size={13} />
                    <span>{tabLabel}</span>
                  </button>
                  {openTabs.length > 1 && (
                    <button
                      type="button"
                      className="editor-tab-close"
                      aria-label={t("app.closeTab", { label: tabLabel })}
                      onClick={(event) => {
                        event.stopPropagation();
                        closeTab(tabId);
                      }}
                    >
                      <Icon name="close" size={11} />
                    </button>
                  )}
                </div>
              );
            })}
          </div>

          <div className="editor-tab-add-wrap" ref={tabMenuRef}>
            <button
              type="button"
              className="editor-tab-add"
              aria-label={t("app.newTab")}
              aria-expanded={tabMenuOpen}
              aria-haspopup="menu"
              onClick={() => setTabMenuOpen((prev) => !prev)}
            >
              <Icon name="plus" size={13} />
            </button>
            {tabMenuOpen && (
              <div className="editor-tab-menu" role="menu" aria-label={t("app.newTab")}>
                {tabMenuRoutes.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    role="menuitem"
                    className={`editor-tab-menu-item${active === item.id ? " active" : ""}`}
                    onClick={() => navigateTo(item.id)}
                  >
                    <Icon name={item.icon} size={13} />
                    <span>{t(routeKeys[item.id].label)}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="topbar-right">
            {(liveIpcInfo?.active || agentActivity !== null || !agentAutoFollow) && (
              <div
                className={`agent-live-pill${agentActivity?.active ? " is-active" : ""}`}
                title={agentActivity ? `${agentActivity.actor} · ${agentActivity.summary}` : t("live.autoFollowTitle")}
              >
                <span className="agent-live-dot" aria-hidden="true" />
                <span className="agent-live-label">
                  {agentActivity
                    ? t("live.agentBusy", { actor: agentActivity.actor, method: agentActivity.method })
                    : t("live.cliBadge")}
                </span>
                <button
                  type="button"
                  className={`agent-follow-btn${agentAutoFollow ? " on" : ""}`}
                  aria-pressed={agentAutoFollow}
                  title={t("live.autoFollowTitle")}
                  onClick={() => {
                    const next = !agentAutoFollow;
                    agentAutoFollowRef.current = next;
                    setAgentAutoFollow(next);
                    if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
                      void desktopIpc.liveSetAutoFollow(next).catch(() => undefined);
                    }
                  }}
                >
                  {agentAutoFollow ? t("live.autoFollowOn") : t("live.autoFollowOff")}
                </button>
              </div>
            )}
            <button
              type="button"
              className={`editor-tab-split${splitRoute ? " active" : ""}`}
              aria-label={t("workbench.splitView")}
              aria-pressed={splitRoute !== null}
              title="⌘\\"
              disabled={showingOnboarding}
              onClick={toggleSplitView}
            >
              <Icon name="split" size={14} />
            </button>
            <button
              type="button"
              className="command-palette-trigger"
              aria-label={t("palette.title")}
              title="⌘K"
              onClick={() => setPaletteOpen(true)}
            >
              <Icon name="search" size={13} />
              <span>{t("palette.trigger")}</span>
              <kbd>⌘K</kbd>
            </button>
            <button
              type="button"
              className="topbar-settings"
              aria-label={t("app.openSettings")}
              onClick={() => navigateTo("settings")}
            >
              <Icon name="settings" size={16} />
            </button>
          </div>
        </header>

        <div className="breadcrumb-bar" aria-label={t("app.currentLocation")}>
          <div className="breadcrumb" ref={breadcrumbMenuRef}>
            <span>DataForge</span>
            <Icon name="chevron" size={12} />
            <span>{t(stepGroupHeadings[route.stepGroup])}</span>
            <Icon name="chevron" size={12} />
            <div className="breadcrumb-jump-wrap">
              <button
                type="button"
                className="breadcrumb-jump-btn"
                aria-expanded={breadcrumbMenuOpen}
                aria-haspopup="menu"
                aria-label={t("workbench.breadcrumbJump")}
                onClick={() => setBreadcrumbMenuOpen((prev) => !prev)}
              >
                <strong>{routeLabel}</strong>
                <span aria-hidden="true">▾</span>
              </button>
              {breadcrumbMenuOpen && (
                <div className="editor-tab-menu breadcrumb-jump-menu" role="menu" aria-label={t("workbench.breadcrumbJump")}>
                  {routes.map((item) => (
                    <button
                      key={`crumb-${item.id}`}
                      type="button"
                      role="menuitem"
                      className={`editor-tab-menu-item${active === item.id ? " active" : ""}`}
                      onClick={() => navigateTo(item.id)}
                    >
                      {item.stepNumber
                        ? <span className="nav-step-badge" aria-hidden="true">{item.stepNumber}</span>
                        : <Icon name={item.icon} size={13} />}
                      <span>{t(routeKeys[item.id].label)}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>

        <div className={splitRoute && !showingOnboarding ? "split-workspace" : "page-scroll-wrap"} ref={splitContainerRef}>
          <div
            className="page-scroll"
            style={splitRoute && !showingOnboarding ? { flex: `0 0 ${splitRatio * 100}%` } : undefined}
          >
            <section className="page-heading">
              <div>
                {showingOnboarding && <div className="eyebrow">{t("onboarding.gettingStarted")}</div>}
                <h1 ref={headingRef} tabIndex={-1}>{showingOnboarding ? onboardingStep === "welcome" ? t("onboarding.welcome") : onboardingStep === "workspace" ? t("onboarding.chooseWorkspace") : t("onboarding.systemCheck") : route.id === "home" ? t("home.title") : routeLabel}</h1>
                <p className="page-subtitle">{showingOnboarding ? t("onboarding.subtitle") : t(routeKeys[route.id].description)}</p>
              </div>
              <div className="page-heading-actions">
                <button className="help-trigger" type="button" aria-label={t("help.open")} title={t("help.open")} onClick={() => setHelpOpen(true)}>?</button>
              </div>
            </section>

            <ContextHelpDialog route={helpRoute} open={helpOpen} onClose={closeHelp} />

            {actionError && <div className="action-error" role="alert">{actionError}</div>}

            {!showingOnboarding && workspaceLoaded && backend.state === "connected" && (workspace.state === "invalid" || workspace.state === "version_mismatch") && route.id !== "settings" && route.id !== "diagnostics" && (
              <WorkspaceRecoveryCard
                workspace={workspace}
                recentWorkspaces={recentWorkspaces}
                busy={busy}
                backendReady={backend.state === "connected"}
                onChooseWorkspace={() => void chooseWorkspace("open")}
                onInitializeWorkspace={() => void initializeWorkspace()}
                onClearWorkspace={() => void clearRememberedWorkspace()}
                onSwitchRecent={(id) => void switchRecentWorkspace(id)}
              />
            )}

            <PaneErrorBoundary
              key={`${workspace.workspaceId}:${workspace.state}`}
              scope="pane"
              resetKey={`${route.id}:${workspace.state}:${workspace.workspaceId ?? ""}`}
              onReturnHome={() => navigateTo("home")}
            >
              <Suspense fallback={<div className="pane-loading" role="status" aria-live="polite">{t("resilience.loadingView")}</div>}>
                {renderRouteBody(route.id)}
              </Suspense>
            </PaneErrorBoundary>
          </div>

          {splitRoute && !showingOnboarding && (
            <>
              <div
                className="split-sash"
                role="separator"
                aria-orientation="vertical"
                aria-label={t("workbench.splitView")}
                tabIndex={0}
                onMouseDown={startSplitResize}
                onDoubleClick={() => setSplitRatio(0.5)}
                onKeyDown={(event) => {
                  if (event.key === "ArrowRight") {
                    event.preventDefault();
                    setSplitRatio((prev) => clampNumber(Math.round((prev + 0.04) * 100) / 100, 0.28, 0.72));
                  } else if (event.key === "ArrowLeft") {
                    event.preventDefault();
                    setSplitRatio((prev) => clampNumber(Math.round((prev - 0.04) * 100) / 100, 0.28, 0.72));
                  }
                }}
              />
              <div className="page-scroll split-secondary-pane" data-testid="split-secondary-pane">
                <div className="split-pane-header">
                  <select
                    className="split-pane-select"
                    aria-label={t("workbench.splitView")}
                    value={splitRoute}
                    onChange={(e) => {
                      const nextId = e.currentTarget.value as RouteId;
                      if (nextId === active) return;
                      setSplitRoute(nextId);
                    }}
                  >
                    {routes.map((item) => (
                      <option key={`split-${item.id}`} value={item.id} disabled={item.id === active}>
                        {item.stepNumber ? `${item.stepNumber}. ` : ""}{t(routeKeys[item.id].label)}
                      </option>
                    ))}
                  </select>
                  <div className="split-pane-actions">
                    <button
                      type="button"
                      className="bottom-panel-btn"
                      aria-label={t("workbench.swapSplit")}
                      title={t("workbench.swapSplit")}
                      onClick={() => {
                        const prevPrimary = active;
                        const prevSecondary = splitRoute;
                        setSplitRoute(prevPrimary);
                        setActive(prevSecondary);
                        window.location.hash = `#/${prevSecondary}`;
                        setOpenTabs((prev) => (prev.includes(prevSecondary) ? prev : [...prev, prevSecondary]));
                      }}
                    >
                      ⇄
                    </button>
                    <button
                      type="button"
                      className="bottom-panel-btn"
                      aria-label={t("workbench.closeSplit")}
                      title={t("workbench.closeSplit")}
                      onClick={() => setSplitRoute(null)}
                    >
                      ×
                    </button>
                  </div>
                </div>
                <PaneErrorBoundary
                  key={`${workspace.workspaceId}:${workspace.state}`}
                  scope="split"
                  resetKey={`${splitRoute}:${workspace.state}:${workspace.workspaceId ?? ""}`}
                  onReturnHome={() => setSplitRoute(null)}
                >
                  <Suspense fallback={<div className="pane-loading" role="status" aria-live="polite">{t("resilience.loadingView")}</div>}>
                    {renderRouteBody(splitRoute)}
                  </Suspense>
                </PaneErrorBoundary>
              </div>
            </>
          )}
        </div>

        <BottomPanel
          key={`${workspace.workspaceId}:${workspace.state}`}
          open={panelOpen}
          activeTab={panelTab}
          onSelectTab={setPanelTab}
          onClose={() => setPanelOpen(false)}
          onResizeStart={startPanelResize}
          onResetHeight={() => setPanelHeight(DEFAULT_PANEL_HEIGHT)}
          onAdjustHeight={(delta) =>
            setPanelHeight((prev) => clampNumber(prev + delta, MIN_PANEL_HEIGHT, MAX_PANEL_HEIGHT))
          }
          jobs={jobs}
          workspaceReady={workspace.state === "valid" && backend.state === "connected"}
          onNavigate={(targetRoute, query) => navigateTo(targetRoute, query)}
          onChangeJob={(jobId, op) => void changeJob(jobId, op)}
          agentAutoFollow={agentAutoFollow}
          onToggleAutoFollow={() => {
            const next = !agentAutoFollow;
            agentAutoFollowRef.current = next;
            setAgentAutoFollow(next);
            if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
              void desktopIpc.liveSetAutoFollow(next).catch(() => undefined);
            }
          }}
          onRunCliCommand={(command, mode) => desktopIpc.cliRunCommand(command, mode, agentAutoFollow)}
        />

        <div className="statusbar">
          <div className="statusbar-left">
            <div className="statusbar-workspace-wrap" ref={recentMenuRef}>
              <button
                type="button"
                className={`statusbar-workspace${workspace.state === "valid" ? " is-valid" : workspace.state === "invalid" || workspace.state === "version_mismatch" ? " is-attention" : ""}`}
                aria-label={t("statusbar.switchWorkspace")}
                aria-expanded={recentWorkspaces.length > 0 ? recentMenuOpen : undefined}
                aria-haspopup={recentWorkspaces.length > 0 ? "menu" : undefined}
                disabled={backend.state !== "connected"}
                onClick={() => {
                  if (recentWorkspaces.length > 0) {
                    setRecentMenuOpen((prev) => !prev);
                  } else {
                    void chooseWorkspace("open");
                  }
                }}
              >
                <Icon name="folder" size={12} />
                <span>
                  {workspace.state === "valid" && workspace.displayName
                    ? workspace.displayName
                    : workspace.state === "invalid" || workspace.state === "version_mismatch"
                      ? workspace.displayName
                        ? `${workspace.displayName} · !`
                        : workspaceStateLabel(workspace.state, t)
                      : t("statusbar.noWorkspace")}
                </span>
              </button>
              {recentMenuOpen && recentWorkspaces.length > 0 && (
                <div className="statusbar-recent-menu" role="menu" aria-label={t("statusbar.recentWorkspaces")}>
                  <div className="statusbar-recent-heading">{t("statusbar.recentWorkspaces")}</div>
                  {recentWorkspaces.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      role="menuitem"
                      className={`statusbar-recent-item${item.active ? " active" : ""}`}
                      disabled={busy}
                      onClick={() => void switchRecentWorkspace(item.id)}
                    >
                      <span>{item.displayName}</span>
                      {item.active && <span aria-hidden="true">✓</span>}
                    </button>
                  ))}
                  <div className="statusbar-recent-divider" aria-hidden="true" />
                  <button
                    type="button"
                    role="menuitem"
                    className="statusbar-recent-item"
                    disabled={busy}
                    onClick={() => void chooseWorkspace("open")}
                  >
                    <span>{t("statusbar.openOtherWorkspace")}</span>
                  </button>
                </div>
              )}
            </div>
            <span className={`statusbar-engine statusbar-engine-${backend.state}`} role="status" aria-live="polite">
              <span className="statusbar-dot" aria-hidden="true" />
              {backend.state === "connected"
                ? t("statusbar.engineConnected")
                : backend.state === "starting"
                  ? t("statusbar.engineStarting")
                  : t("statusbar.engineAttention")}
            </span>
            <button
              type="button"
              className={`statusbar-panel-toggle${panelOpen ? " active" : ""}`}
              aria-label={t("panel.toggle")}
              aria-expanded={panelOpen}
              title="⌘J"
              onClick={() => {
                setPanelOpen((prev) => {
                  const next = !prev;
                  if (next && runningJobCount > 0) setPanelTab("jobs");
                  return next;
                });
              }}
            >
              <Icon name="panel" size={12} />
              <span>{t("panel.toggle")}</span>
              {runningJobCount > 0 && <span className="statusbar-job-badge">{runningJobCount}</span>}
            </button>
          </div>
          <div className="statusbar-right">
            <button
              type="button"
              className="statusbar-item"
              aria-label={t("statusbar.toggleLanguage")}
              onClick={toggleLanguage}
            >
              {language.toUpperCase()}
            </button>
            <button
              type="button"
              className="statusbar-item"
              aria-label={t("statusbar.cycleTheme")}
              onClick={cycleTheme}
            >
              <span aria-hidden="true">{theme === "system" ? "Auto" : theme === "light" ? "Light" : "Dark"}</span>
            </button>
            <span className="statusbar-version">{backend.state === "connected" && backendVersion ? `DataForge ${backendVersion}` : "DataForge"}</span>
          </div>
        </div>
      </main>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        commands={paletteCommands}
      />
      <ToastViewport />
      {isDraggingFile && (
        <div className="drop-overlay" role="status" aria-live="polite">
          <div className="drop-overlay-card">
            <Icon name="source" size={28} />
            <strong>{t("drop.overlayTitle")}</strong>
            <span>{t("drop.overlayHint")}</span>
          </div>
        </div>
      )}
    </div>
  );
}

function HomePage({
  go,
  backend,
  workspace,
  jobs,
  onChooseWorkspace,
  onInitializeWorkspace,
}: {
  go: (id: RouteId) => string;
  backend: BackendStatus;
  workspace: WorkspaceResult;
  jobs: JobDetail[];
  onChooseWorkspace: () => void;
  onInitializeWorkspace: () => void;
}) {
  const { t } = useI18n();
  const connectionMessage = backend.state === "connected"
    ? workspace.state === "valid"
      ? `${workspaceStateLabel(workspace.state, t)}${workspace.displayName ? `: ${workspace.displayName}` : "."}`
      : workspace.state === "not_selected"
        ? t("home.chooseLocalWorkspace")
        : `${workspaceStateLabel(workspace.state, t)}. ${t("home.noChanges")}`
    : backend.state === "starting"
      ? t("home.checkingService")
      : t("home.serviceUnavailable");
  return (
    <div className="home-content">
      <section className="welcome-panel" aria-labelledby="welcome-title">
        <div className="welcome-copy">
          <div className="welcome-kicker"><span className="welcome-kicker-dot" /> {t("home.localWorkspace")}</div>
          <h2 id="welcome-title">{t("home.heroTitle")}<br /><em>{t("home.heroEmphasis")}</em></h2>
          <p>{connectionMessage}</p>
          <div className="welcome-actions-row">
            <button className="primary-action" type="button" onClick={onChooseWorkspace} disabled={backend.state !== "connected"}>{t("home.openWorkspace")}</button>
            {workspace.state === "valid" && (
              <a className="secondary-action" href={jobs.length === 0 ? go("sources") : go("studio")}>
                {jobs.length === 0 ? t("home.startStep1") : t("home.openStep3")}
              </a>
            )}
          </div>
          {workspace.state === "missing" && <button className="secondary-action" type="button" onClick={onInitializeWorkspace}>{t("home.createWorkspace")}</button>}
        </div>
      </section>

      <section className="section-block" aria-labelledby="start-heading">
        <div className="section-title-row">
          <div><div className="eyebrow">{t("home.workspace")}</div><h2 id="start-heading">{t("home.chooseWhereToBegin")}</h2></div>
          <span className="section-caption">{workspaceStateLabel(workspace.state, t)}{workspace.displayName ? ` · ${workspace.displayName}` : ""}</span>
        </div>
        <div className="workflow-grid">
          <WorkflowCard number="01" title={t("nav.import")} body={t("home.importBody")} icon="source" href={go("sources")} />
          <WorkflowCard number="02" title={t("nav.datasets")} body={t("home.datasetsBody")} icon="datasets" href={go("datasets")} />
          <WorkflowCard number="03" title={t("nav.studio")} body={t("home.studioBody")} icon="spark" href={go("studio")} />
          <WorkflowCard number="04" title={t("nav.eval")} body={t("home.evalBody")} icon="diagnostics" href={go("eval")} />
        </div>
      </section>

      {workspace.state === "valid" && (
        <section className="recent-jobs" aria-labelledby="recent-jobs-title">
          <div className="section-title-row"><div><div className="eyebrow">{t("home.processingActivity")}</div><h2 id="recent-jobs-title">{t("home.recentJobs")}</h2></div><a className="banner-link" href={go("jobs")}>{t("home.openList")} <Icon name="chevron" size={14} /></a></div>
          {jobs.length === 0 ? <p className="muted-copy">{t("home.noJobs")}</p> : jobs.slice(0, 3).map((job) => <JobRow key={job.jobId} job={job} />)}
        </section>
      )}

      <Suspense fallback={null}>
        <HomeDataSummary ready={workspace.state === "valid" && backend.state === "connected"} />
      </Suspense>

      {backend.state !== "connected" && (
        <section className="connection-banner" aria-label={t("home.dataForgeStatus")}>
          <span className="banner-symbol"><Icon name="diagnostics" size={18} /></span>
          <div><strong>{serviceStateLabel(backend.state, t)}</strong><p>{connectionMessage}</p></div>
          <a href={go("diagnostics")} className="banner-link">{t("home.viewDetails")} <Icon name="chevron" size={14} /></a>
        </section>
      )}
    </div>
  );
}

function WorkspaceRecoveryCard({
  workspace,
  recentWorkspaces,
  busy,
  backendReady,
  onChooseWorkspace,
  onInitializeWorkspace,
  onClearWorkspace,
  onSwitchRecent,
}: {
  workspace: WorkspaceResult;
  recentWorkspaces: RecentWorkspaceItem[];
  busy: boolean;
  backendReady: boolean;
  onChooseWorkspace: () => void;
  onInitializeWorkspace: () => void;
  onClearWorkspace: () => void;
  onSwitchRecent: (id: string) => void;
}) {
  const { t } = useI18n();
  const folderName = workspace.displayName ?? t("import.localWorkspace");
  const body = workspace.state === "version_mismatch"
    ? t("workspace.recoveryVersionBody", { name: folderName })
    : workspace.state === "missing"
      ? t("workspace.recoveryMissingBody", { name: folderName })
      : t("workspace.recoveryInvalidBody", { name: folderName });
  const switchableRecent = recentWorkspaces.filter((item) => !item.active);

  return (
    <section className="workspace-recovery-card" role="alert" data-testid="workspace-recovery-card">
      <div className="workspace-recovery-header">
        <strong>{t("workspace.recoveryTitle")}</strong>
      </div>
      <p className="workspace-recovery-body">{body}</p>
      <div className="workspace-recovery-actions">
        {workspace.state === "missing" && (
          <button className="primary-action" type="button" onClick={onInitializeWorkspace} disabled={busy || !backendReady}>
            {t("onboarding.createHere")}
          </button>
        )}
        <button
          className={workspace.state === "missing" ? "secondary-action" : "primary-action"}
          type="button"
          onClick={onChooseWorkspace}
          disabled={busy || !backendReady}
        >
          {t("workspace.recoveryChooseOther")}
        </button>
        <button className="secondary-action" type="button" onClick={onClearWorkspace} disabled={busy}>
          {t("workspace.recoveryForget")}
        </button>
      </div>
      {switchableRecent.length > 0 && (
        <div className="workspace-recovery-recent">
          <span>{t("workspace.recoveryRecentHeading")}</span>
          {switchableRecent.map((item) => (
            <button
              key={`rec-${item.id}`}
              type="button"
              className="workspace-recovery-chip"
              disabled={busy || !backendReady}
              onClick={() => onSwitchRecent(item.id)}
            >
              {item.displayName}
            </button>
          ))}
        </div>
      )}
    </section>
  );
}

function OnboardingPage({
  step,
  backend,
  workspace,
  workspaceIntent,
  recentWorkspaces,
  busy,
  onBegin,
  onChooseWorkspace,
  onInitializeWorkspace,
  onClearWorkspace,
  onSwitchRecent,
  onOpenDataForge,
}: {
  step: Exclude<OnboardingStep, null>;
  backend: BackendStatus;
  workspace: WorkspaceResult;
  workspaceIntent: "open" | "create" | null;
  recentWorkspaces: RecentWorkspaceItem[];
  busy: boolean;
  onBegin: () => void;
  onChooseWorkspace: (intent: "open" | "create") => void;
  onInitializeWorkspace: () => void;
  onClearWorkspace: () => void;
  onSwitchRecent: (id: string) => void;
  onOpenDataForge: () => void;
}) {
  const { t } = useI18n();
  const switchableRecent = recentWorkspaces.filter((item) => !item.active);
  return (
    <section className="onboarding-surface" aria-labelledby="onboarding-title">
      {step === "welcome" ? <>
        <div className="eyebrow">{t("onboarding.dataStaysLocal")}</div>
        <h2 id="onboarding-title">{t("onboarding.clearPlace")}</h2>
        <p>{t("onboarding.explainer")}</p>
        <button className="primary-action" type="button" onClick={onBegin}>{t("onboarding.getStarted")}</button>
      </> : step === "workspace" ? <>
        <div className="eyebrow">{t("onboarding.step1")}</div>
        <h2 id="onboarding-title">{t("onboarding.openOrCreate")}</h2>
        <p>{t("onboarding.existingWorkspace")}</p>
        <div className="onboarding-actions">
          <button className="primary-action" type="button" onClick={() => onChooseWorkspace("open")} disabled={busy || backend.state !== "connected"}>{t("onboarding.openExisting")}</button>
          <button className="secondary-action" type="button" onClick={() => onChooseWorkspace("create")} disabled={busy || backend.state !== "connected"}>{t("onboarding.chooseNewFolder")}</button>
        </div>
        {(workspace.state === "invalid" || workspace.state === "version_mismatch") && (
          <WorkspaceRecoveryCard
            workspace={workspace}
            recentWorkspaces={recentWorkspaces}
            busy={busy}
            backendReady={backend.state === "connected"}
            onChooseWorkspace={() => onChooseWorkspace("open")}
            onInitializeWorkspace={onInitializeWorkspace}
            onClearWorkspace={onClearWorkspace}
            onSwitchRecent={onSwitchRecent}
          />
        )}
        {workspace.state === "missing" && <div className="onboarding-note" role="status">
          <p>{t(workspaceIntent === "open" ? "onboarding.notWorkspaceOpen" : "onboarding.notWorkspaceCreate")} {t("onboarding.nothingChanged")}</p>
          <button className="primary-action" type="button" onClick={onInitializeWorkspace} disabled={busy}>{t("onboarding.createHere")}</button>
          <button className="secondary-action" type="button" onClick={() => onChooseWorkspace("open")} disabled={busy || backend.state !== "connected"}>{t("onboarding.chooseAnother")}</button>
        </div>}
        {workspace.state !== "invalid" && workspace.state !== "version_mismatch" && switchableRecent.length > 0 && (
          <div className="workspace-recovery-recent">
            <span>{t("workspace.recoveryRecentHeading")}</span>
            {switchableRecent.map((item) => (
              <button
                key={`onb-rec-${item.id}`}
                type="button"
                className="workspace-recovery-chip"
                disabled={busy || backend.state !== "connected"}
                onClick={() => onSwitchRecent(item.id)}
              >
                {item.displayName}
              </button>
            ))}
          </div>
        )}
        {backend.state !== "connected" && <p className="onboarding-note" role="status">{t("onboarding.serviceNotReady")}</p>}
      </> : <>
        <div className="eyebrow">{t("onboarding.step2")}</div>
        <h2 id="onboarding-title">{t("onboarding.yourWorkspaceReady")}</h2>
        <div className="readiness-card" role="status" aria-live="polite">
          <strong>{backend.state === "connected" ? t("onboarding.serviceConnected") : backend.state === "starting" ? t("onboarding.checkingService") : t("onboarding.serviceUnavailable")}</strong>
          <span>{workspace.displayName ?? t("onboarding.workspaceOnMac")}</span>
        </div>
        <p>{t("onboarding.optionalFeatures")}</p>
        <div className="onboarding-actions">
          <a className="secondary-action" href="#/diagnostics">{t("onboarding.viewSystemStatus")}</a>
          <button className="primary-action" type="button" onClick={onOpenDataForge}>{t("onboarding.openDataForge")}</button>
        </div>
      </>}
    </section>
  );
}

function SourcesPage({
  workspace,
  selectedFile,
  profiles,
  selectedProfile,
  sourceResult,
  sftImportResult,
  urlDraft,
  urlInspection,
  urlProfiles,
  selectedUrlProfile,
  busy,
  onChooseWorkspace,
  onInitializeWorkspace,
  onChooseSource,
  onImportSftPairs,
  onSelectProfile,
  onImportAndStart,
  onUrlChange,
  onInspectUrl,
  onSelectUrlProfile,
  onImportUrlAndStart,
}: {
  workspace: WorkspaceResult;
  selectedFile: SelectedFile | null;
  profiles: ProfileCapability[];
  selectedProfile: string;
  sourceResult: SourceIngestResult | null;
  sftImportResult: StudioSftImportResult | null;
  urlDraft: string;
  urlInspection: UrlInspection | null;
  urlProfiles: ProfileCapability[];
  selectedUrlProfile: string;
  busy: boolean;
  onChooseWorkspace: () => void;
  onInitializeWorkspace: () => void;
  onChooseSource: () => void;
  onImportSftPairs: () => void;
  onSelectProfile: (profile: string) => void;
  onImportAndStart: () => void;
  onUrlChange: (value: string) => void;
  onInspectUrl: () => void;
  onSelectUrlProfile: (profile: string) => void;
  onImportUrlAndStart: () => void;
}) {
  const { t } = useI18n();
  return (
      <section className="workflow-surface" aria-labelledby="sources-title">
      <div className="workflow-step"><span className="step-number">1</span><div><h2 id="sources-title">{t("import.workspace")}</h2><p>{workspace.state === "valid" ? t("import.using", { name: workspace.displayName ?? t("import.localWorkspace") }) : workspaceStateLabel(workspace.state, t)}</p></div><button className="secondary-action" type="button" onClick={onChooseWorkspace} disabled={busy}>{t("import.openWorkspace")}</button></div>
      {workspace.state === "missing" && <div className="inline-note">{t("import.folderMissing")}</div>}
      {workspace.state === "missing" && <button className="primary-action" type="button" onClick={onInitializeWorkspace} disabled={busy}>{t("import.createInFolder")}</button>}
      {workspace.state === "valid" ? (
        <>
          <div className="drop-hint">{t("drop.importHint")}</div>
          <div className="workflow-step sft-quick-import">
            <span className="step-number">★</span>
            <div>
              <h2>{t("import.sftTitle")}</h2>
              <p>{t("import.sftBody")}</p>
            </div>
            <button className="primary-action" type="button" onClick={onImportSftPairs} disabled={busy}>
              {t("import.sftButton")}
            </button>
          </div>
          {sftImportResult && (
            <div className="source-result" role="status">
              <strong>{t("import.sftReady")}: {sftImportResult.display_name}</strong>
              <span>{t("import.sftSummary", { accepted: sftImportResult.accepted_count, format: sftImportResult.source_format.toUpperCase() })}</span>
              {(sftImportResult.qa_warnings?.length ?? 0) > 0 && (
                <div className="sft-qa-warnings">
                  <strong>{t("import.sftQaTitle")}</strong>
                  <ul>
                    {sftImportResult.qa_warnings!.map((warn) => (
                      <li key={warn.code} className={warn.severity === "warning" ? "qa-warn" : "qa-info"}>
                        <code>{warn.code}</code>: {warn.message}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              <div className="welcome-actions-row">
                <a
                  className="primary-action"
                  href={`#/studio?dataset=${encodeURIComponent(sftImportResult.manifest_artifact_id)}`}
                >
                  {t("import.sftGoToStudio")}
                </a>
              </div>
            </div>
          )}
          <div className="workflow-step"><span className="step-number">2</span><div><h2>{t("import.oneFile")}</h2><p>{selectedFile ? `${selectedFile.displayName} · ${formatBytes(selectedFile.sizeBytes)} · ${selectedFile.suffix}` : t("import.fileHint")}</p></div><button className="secondary-action" type="button" onClick={onChooseSource} disabled={busy}>{t("import.chooseFile")}</button></div>
          {selectedFile && <div className="profile-picker"><div><h2>{t("import.options")}</h2><p>{t("import.optionsHelp")}</p></div>{profiles.length === 0 ? <p className="muted-copy">{t("import.noOptions")}</p> : <div className="profile-options">{profiles.map((profile) => <label className={`profile-option${profile.available ? "" : " unavailable"}`} key={profile.id}><input type="radio" name="profile" value={profile.id} checked={selectedProfile === profile.id} disabled={!profile.available || busy} onChange={() => onSelectProfile(profile.id)} /><span><strong>{profileLabel(profile.id, t)}</strong><small>{profile.available ? t("import.ready") : profile.reason === "optional_runtime_unavailable" ? t("import.optionalNotInstalled") : t("import.notConfigured")}</small></span></label>)}</div>}</div>}
          {sourceResult && <div className="source-result" role="status"><strong>{t("import.sourcePrepared")}</strong><span>{sourceResult.reused ? t("import.verifiedReused") : t("import.addedToWorkspace")}</span><details><summary>{t("import.technicalDetails")}</summary><dl><dt>{t("import.sourceId")}</dt><dd><code>{sourceResult.sourceAssetId}</code></dd><dt>{t("import.contentHash")}</dt><dd><code>{sourceResult.contentHash}</code></dd></dl></details></div>}
          {selectedFile && <button className="primary-action" type="button" onClick={onImportAndStart} disabled={busy || !selectedProfile}>{busy ? t("import.sending") : t("import.start")}</button>}
          <section className="url-import" aria-labelledby="url-import-title">
            <div><h2 id="url-import-title">{t("import.fromUrl")}</h2><p>{t("import.urlHelp")}</p></div>
            <label className="url-input-label" htmlFor="source-url">{t("import.urlLabel")}</label>
            <div className="url-import-controls">
              <input id="source-url" type="url" autoComplete="url" placeholder="https://example.com/file.txt" value={urlDraft} onChange={(event) => onUrlChange(event.currentTarget.value)} disabled={busy} />
              <button className="secondary-action" type="button" onClick={onInspectUrl} disabled={busy || !urlDraft.trim()}>{busy ? t("import.checkingUrl") : t("import.analyzeUrl")}</button>
            </div>
            {urlInspection && <div className="url-inspection" role="status">
              <strong>{t("import.urlReady", { kind: urlClassLabel(urlInspection.urlClass, t) })}</strong>
              <code>{urlInspection.canonicalUrl}</code>
              <span>{t("import.urlHandler", { plugin: urlInspection.pluginId, version: urlInspection.pluginVersion })}</span>
              <span>{t("import.urlContent", { type: urlInspection.contentType, suffix: urlInspection.logicalSuffix, length: urlInspection.contentLength === null ? t("import.unknownSize") : formatBytes(urlInspection.contentLength) })}</span>
              <span>{t("import.urlPermissions", { permissions: urlInspection.permissions.join(", ") })}</span>
              {urlProfiles.length === 0 ? <p>{t("import.noOptions")}</p> : <div className="profile-options">{urlProfiles.map((profile) => <label className={`profile-option${profile.available ? "" : " unavailable"}`} key={profile.id}><input type="radio" name="url-profile" value={profile.id} checked={selectedUrlProfile === profile.id} disabled={!profile.available || busy} onChange={() => onSelectUrlProfile(profile.id)} /><span><strong>{profileLabel(profile.id, t)}</strong><small>{profile.available ? t("import.ready") : profile.reason === "optional_runtime_unavailable" ? t("import.optionalNotInstalled") : t("import.notConfigured")}</small></span></label>)}</div>}
              {urlProfiles.some((profile) => profile.available) && <button className="primary-action" type="button" onClick={onImportUrlAndStart} disabled={busy || !selectedUrlProfile}>{busy ? t("import.sending") : t("import.importUrl")}</button>}
            </div>}
          </section>
        </>
      ) : <div className="empty-inline"><p>{t("import.chooseWorkspaceFirst")}</p></div>}
    </section>
  );
}

function JobsPage({ jobs, workspace, sourceResult, busy, onRefresh, onChange }: {
  jobs: JobDetail[];
  workspace: WorkspaceResult;
  sourceResult: SourceIngestResult | null;
  busy: boolean;
  onRefresh: () => void;
  onChange: (jobId: string, operation: "cancel" | "resume" | "retry") => void;
}) {
  const { t } = useI18n();
  return (
    <section className="jobs-surface" aria-labelledby="jobs-title">
      <div className="jobs-toolbar"><div><h2 id="jobs-title">{t("jobs.processingStatus")}</h2><p>{t("jobs.statusHelp")}</p></div><button className="secondary-action" type="button" onClick={onRefresh} disabled={busy}>{t("jobs.refresh")}</button></div>
      {sourceResult && <div className="source-result" role="status"><strong>{t("jobs.sourceReady")}</strong><span>{sourceResult.reused ? t("import.verifiedReused") : t("import.addedToWorkspace")}</span><details><summary>{t("import.technicalDetails")}</summary><dl><dt>{t("import.sourceId")}</dt><dd><code>{sourceResult.sourceAssetId}</code></dd><dt>{t("import.contentHash")}</dt><dd><code>{sourceResult.contentHash}</code></dd></dl></details></div>}
      {workspace.state !== "valid" ? <div className="empty-inline">{t("jobs.noWorkspace")}</div> : jobs.length === 0 ? <div className="empty-inline">{t("jobs.none")}</div> : <div className="job-list">{jobs.map((job) => <article className="job-card" key={job.jobId}><JobRow job={job} /><details className="job-technical-details"><summary>{t("jobs.workDetails")}</summary><div className="job-counts">{Object.entries(job.counts).filter(([, count]) => count > 0).map(([state, count]) => <span key={state}>{state}: {count}</span>)}</div><div className="job-tasks">{job.tasks.map((task) => <div className="task-row" key={task.taskId}><span>{task.taskKind}</span><strong>{task.state}</strong><span>{t("jobs.attempts", { count: task.attemptCount })}</span>{task.diagnosticCode && <code>{task.diagnosticCode}</code>}</div>)}</div>{job.tasksTruncated && <p>{t("jobs.onlyFirstItems")}</p>}</details><div className="job-actions">{job.canCancel && <button type="button" className="text-action danger-action" disabled={busy} onClick={() => onChange(job.jobId, "cancel")}>{t("jobs.cancel")}</button>}{job.canResume && <button type="button" className="text-action" disabled={busy} onClick={() => onChange(job.jobId, "resume")}>{t("jobs.resume")}</button>}{job.canRetry && <button type="button" className="text-action" disabled={busy} onClick={() => onChange(job.jobId, "retry")}>{t("jobs.retry")}</button>}{["COMPLETE", "SUCCEEDED", "COMPLETED"].includes(job.state) && <><a className="secondary-action" href="#/datasets">{t("jobs.openDatasets")}</a><a className="primary-action" href="#/studio">{t("jobs.openStudio")}</a></>}</div></article>)}</div>}
    </section>
  );
}

function JobRow({ job }: { job: JobDetail }) {
  const { t, language } = useI18n();
  const labels: Record<string, TranslationKey> = {
    QUEUED: "jobs.queued",
    RUNNING: "jobs.running",
    CANCELLING: "jobs.stopping",
    CANCELLED: "jobs.cancelled",
    FAILED: "jobs.failed",
    COMPLETE: "jobs.completed",
    SUCCEEDED: "jobs.completed",
    COMPLETED: "jobs.completed",
    PARTIAL: "jobs.attention",
  };
  return <div className="job-row"><span className={`job-state state-${job.state.toLowerCase()}`}>{t(labels[job.state] ?? "jobs.statusUnavailable")}</span><div className="job-summary"><strong>{t(job.expectedTaskCount === 1 ? "jobs.oneStep" : "jobs.manySteps", { count: job.expectedTaskCount })}</strong><span>{job.updatedAt ? t("jobs.updated", { date: new Date(job.updatedAt).toLocaleString(language === "vi" ? "vi-VN" : "en-US") }) : t("jobs.reportedByDataForge")}</span><details><summary>{t("import.technicalDetails")}</summary><dl><dt>{t("jobs.jobId")}</dt><dd><code>{job.jobId}</code></dd><dt>{t("jobs.backendState")}</dt><dd><code>{job.state}</code></dd><dt>{t("jobs.expectedWorkItems")}</dt><dd>{job.expectedTaskCount}</dd></dl></details></div></div>;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function WorkflowCard({ number, title, body, icon, href }: { number: string; title: string; body: string; icon: string; href: string }) {
  return (
    <a className="workflow-card" href={href}>
      <span className="workflow-icon"><Icon name={icon} size={19} /></span>
      <span className="workflow-number">{number}</span>
      <strong>{title}</strong><span className="workflow-body">{body}</span>
      <span className="workflow-arrow" aria-hidden="true"><Icon name="chevron" size={17} /></span>
    </a>
  );
}

function EmptyPage({ route }: { route: Route }) {
  const { t } = useI18n();
  const keys = routeKeys[route.id];
  return (
    <section className="empty-surface" aria-labelledby="empty-title">
      <div className="empty-icon"><Icon name={route.icon} size={22} /></div>
      <div className="empty-eyebrow">{t("common.emptyEyebrow")}</div>
      <h2 id="empty-title">{t(keys.emptyTitle)}</h2>
      <p>{t(keys.emptyBody)}</p>
      <div className="empty-divider" />
      <div className="empty-footnote"><span className="mini-status" /> {t("common.nothingImported")}</div>
    </section>
  );
}

function SettingsPage({
  pluginInstallation,
  theme,
  setTheme,
  language,
  setLanguage,
  liveIpcInfo,
  agentAutoFollow,
  onToggleAutoFollow,
}: {
  pluginInstallation: ReturnType<typeof usePluginInstallation>;
  theme: Theme;
  setTheme: (value: Theme) => void;
  language: "en" | "vi";
  setLanguage: (value: "en" | "vi") => void;
  liveIpcInfo: LiveIpcStatus | null;
  agentAutoFollow: boolean;
  onToggleAutoFollow: (next: boolean) => void;
}) {
  const { t } = useI18n();
  const [updatePhase, setUpdatePhase] = useState<
    "idle" | "checking" | "up_to_date" | "available" | "installing" | "installed" | "downloaded" | "error"
  >("idle");
  const [updateInfo, setUpdateInfo] = useState<AppUpdateInfo | null>(null);
  const [installedVersion, setInstalledVersion] = useState("");
  const [cliStatus, setCliStatus] = useState<CliInstallStatus | null>(null);
  const [cliBusy, setCliBusy] = useState(false);

  useEffect(() => {
    if (typeof window === "undefined" || !("__TAURI_INTERNALS__" in window)) return;
    let active = true;
    void desktopIpc.cliInstallStatus()
      .then((res) => { if (active) setCliStatus(res); })
      .catch(() => undefined);
    return () => { active = false; };
  }, []);

  async function handleInstallCli() {
    if (cliBusy) return;
    setCliBusy(true);
    try {
      const res = await desktopIpc.cliInstallLink();
      setCliStatus(res);
      const msg = t("settings.cliInstallSuccess", { dir: res.installDir });
      pushToast({ kind: "success", title: msg });
      appendOutput({ level: "success", source: "cli", message: msg });
    } catch (error) {
      const detail = error instanceof DesktopIpcError ? error.diagnostic.summary : undefined;
      pushToast({ kind: "error", title: t("common.error.action"), detail });
    } finally {
      setCliBusy(false);
    }
  }

  async function handleCopyQuickstart() {
    const cmd = "dforge schema --compact && dforge watch";
    try {
      if (!navigator.clipboard?.writeText) return;
      await navigator.clipboard.writeText(cmd);
      pushToast({ kind: "success", title: t("settings.cliQuickstartCopied") });
    } catch { /* Clipboard access can be denied by the webview. */ }
  }
  const choices: { id: Theme; label: TranslationKey; detail: TranslationKey }[] = [
    { id: "system", label: "settings.system", detail: "settings.followSystem" },
    { id: "light", label: "settings.light", detail: "settings.bright" },
    { id: "dark", label: "settings.dark", detail: "settings.lowLight" },
  ];

  async function handleUpdateAction() {
    if (updatePhase === "checking" || updatePhase === "installing") return;
    if (updatePhase === "installed") {
      try {
        await desktopIpc.appRelaunch();
      } catch (error) {
        const detail = error instanceof DesktopIpcError ? error.diagnostic.code : undefined;
        pushToast({ kind: "error", title: t("settings.updateError"), detail });
      }
      return;
    }
    if (updatePhase === "available" && updateInfo?.canInstallInApp) {
      setUpdatePhase("installing");
      try {
        const res = await desktopIpc.appUpdateInstall();
        if (res.status === "installed") {
          setInstalledVersion(res.version);
          setUpdatePhase("installed");
          const msg = t("settings.updateInstalled", { version: res.version });
          pushToast({ kind: "success", title: msg });
          appendOutput({ level: "success", source: "update", message: msg });
        } else if (res.status === "downloaded") {
          setUpdatePhase("downloaded");
          const msg = t("settings.updateDownloaded");
          pushToast({ kind: "info", title: msg, detail: res.assetName });
          appendOutput({ level: "info", source: "update", message: `${msg} (${res.assetName})` });
        } else {
          setUpdateInfo((prev) => (prev ? { ...prev, updateAvailable: false } : prev));
          setUpdatePhase("up_to_date");
          pushToast({ kind: "info", title: t("settings.updateUpToDate", { version: res.version }) });
        }
      } catch (error) {
        setUpdatePhase("error");
        const detail = error instanceof DesktopIpcError ? error.diagnostic.code : undefined;
        pushToast({ kind: "error", title: t("settings.updateError"), detail });
        appendOutput({ level: "error", source: "update", message: detail ?? t("settings.updateError") });
      }
      return;
    }

    setUpdatePhase("checking");
    try {
      const info = await desktopIpc.appUpdateCheck();
      setUpdateInfo(info);
      if (info.updateAvailable && info.latestVersion) {
        setUpdatePhase("available");
        const msg = t("settings.updateAvailable", { version: info.latestVersion });
        pushToast({ kind: "info", title: msg });
        appendOutput({ level: "info", source: "update", message: msg });
      } else {
        setUpdatePhase("up_to_date");
        const msg = t("settings.updateUpToDate", { version: info.currentVersion });
        pushToast({ kind: "info", title: msg });
      }
    } catch (error) {
      setUpdatePhase("error");
      const detail = error instanceof DesktopIpcError ? error.diagnostic.code : undefined;
      pushToast({ kind: "error", title: t("settings.updateError"), detail });
      appendOutput({ level: "error", source: "update", message: detail ?? t("settings.updateError") });
    }
  }

  const updateButtonLabel =
    updatePhase === "checking"
      ? t("settings.updateChecking")
      : updatePhase === "installing"
        ? t("settings.updateInstalling")
        : updatePhase === "available" && updateInfo?.latestVersion && updateInfo.canInstallInApp
          ? t("settings.updateNow", { version: updateInfo.latestVersion })
          : updatePhase === "installed"
            ? t("settings.updateRestart")
            : t("settings.updateCheck");

  const updateStatusText =
    updatePhase === "up_to_date" && updateInfo
      ? t("settings.updateUpToDate", { version: updateInfo.currentVersion })
      : updatePhase === "available" && updateInfo?.latestVersion
        ? t("settings.updateAvailable", { version: updateInfo.latestVersion })
        : updatePhase === "installed" && installedVersion
          ? t("settings.updateInstalled", { version: installedVersion })
          : updatePhase === "downloaded"
            ? t("settings.updateDownloaded")
            : updatePhase === "error"
              ? t("settings.updateError")
              : null;

  return (
    <section className="settings-surface" aria-label={t("settings.title")}>
      <article className="settings-card" aria-labelledby="appearance-title">
        <div className="settings-section-heading"><div><div className="eyebrow">{t("settings.display")}</div><h2 id="appearance-title">{t("settings.appearance")}</h2></div><span className="settings-ui-only">{t("settings.thisDevice")}</span></div>
        <p className="settings-intro">{t("settings.appearanceHelp")}</p>
        <div className="theme-options" role="group" aria-label={t("settings.appearanceTheme")}>
          {choices.map((choice) => (
            <button key={choice.id} className={`theme-choice${theme === choice.id ? " selected" : ""}`} type="button" aria-pressed={theme === choice.id} onClick={() => setTheme(choice.id)}>
              <span className={`theme-preview ${choice.id}`} aria-hidden="true"><span /><span /><span /></span>
              <span className="theme-choice-copy"><strong>{t(choice.label)}</strong><span>{t(choice.detail)}</span></span>
              <span className="theme-check" aria-hidden="true">{theme === choice.id ? "✓" : ""}</span>
            </button>
          ))}
        </div>
      </article>
      <article className="settings-card settings-language-card" aria-labelledby="language-title">
        <div className="settings-section-heading"><div><div className="eyebrow">{t("settings.language")}</div><h2 id="language-title">{t("settings.applicationLanguage")}</h2></div><span className="settings-ui-only">{t("settings.thisDevice")}</span></div>
        <p className="settings-intro">{t("settings.languageHelp")}</p>
        <div className="language-options" role="group" aria-label={t("settings.applicationLanguage")}>
          {(["en", "vi"] as const).map((choice) => (
            <button key={choice} className={`language-choice${language === choice ? " selected" : ""}`} type="button" aria-pressed={language === choice} onClick={() => setLanguage(choice)}>
              <strong>{choice === "en" ? "English" : "Tiếng Việt"}</strong>
              <span>{t(choice === "en" ? "language.english" : "language.vietnamese")}</span>
              <span className="theme-check" aria-hidden="true">{language === choice ? "✓" : ""}</span>
            </button>
          ))}
        </div>
      </article>
      <PluginManagerSection installation={pluginInstallation} />
      <article className="settings-card settings-cli-card" aria-labelledby="cli-sync-title">
        <div className="settings-section-heading">
          <div>
            <div className="eyebrow">{t("settings.cliSection")}</div>
            <h2 id="cli-sync-title">{t("settings.cliTitle")}</h2>
          </div>
          <span className="settings-ui-only">dataforge.live.v1</span>
        </div>
        <p className="settings-intro">{t("settings.cliHelp")}</p>
        <div className="settings-cli-meta">
          <span className="settings-cli-endpoint">
            {liveIpcInfo?.active
              ? t("settings.cliEndpointActive", { port: liveIpcInfo.port, route: liveIpcInfo.activeRoute })
              : t("settings.cliEndpointInactive")}
          </span>
          <button
            type="button"
            className={`agent-follow-btn${agentAutoFollow ? " on" : ""}`}
            aria-pressed={agentAutoFollow}
            onClick={() => onToggleAutoFollow(!agentAutoFollow)}
          >
            {t("settings.cliAutoFollowLabel")}: {agentAutoFollow ? t("live.autoFollowOn") : t("live.autoFollowOff")}
          </button>
        </div>
        <div className="settings-cli-actions">
          <button
            type="button"
            className="primary-action"
            disabled={cliBusy}
            onClick={() => void handleInstallCli()}
          >
            {cliBusy
              ? t("settings.cliInstalling")
              : cliStatus?.dataforgeInstalled && cliStatus?.dforgeInstalled
                ? t("settings.cliReinstallBtn")
                : t("settings.cliInstallBtn")}
          </button>
          <button type="button" className="secondary-action" onClick={handleCopyQuickstart}>
            {t("settings.cliCopyQuickstart")}
          </button>
        </div>
        {cliStatus && !cliStatus.inPath && (
          <div className="settings-cli-hint">
            {t("settings.cliPathHint", { dir: cliStatus.installDir })}
          </div>
        )}
      </article>
      <div className="settings-footer-row">
        <div className="settings-note"><span className="settings-note-mark">i</span><span>{t("settings.themeSaved")}</span></div>
        <div className="settings-update-control">
          {updateStatusText && <span className="settings-update-status" aria-live="polite">{updateStatusText}</span>}
          <button
            type="button"
            className="secondary-action settings-update-btn"
            disabled={updatePhase === "checking" || updatePhase === "installing"}
            onClick={() => void handleUpdateAction()}
          >
            {updateButtonLabel}
          </button>
        </div>
      </div>
    </section>
  );
}

function usePluginInstallation() {
  const [busy, setBusy] = useState(false);
  const [installOperationId, setOperationId] = useState<string | null>(null);
  const [installState, setInstallState] = useState("PREPARING");
  const [completed, setCompleted] = useState<Awaited<ReturnType<typeof desktopIpc.pluginInstallStatus>> | null>(null);
  const [failed, setFailed] = useState(false);
  const setInstallOperationId = useCallback((id: string | null) => {
    setCompleted(null);
    setFailed(false);
    setOperationId(id);
  }, []);
  useEffect(() => {
    if (!installOperationId) return;
    let active = true;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const operation = await desktopIpc.pluginInstallStatus(installOperationId);
        if (!active) return;
        setInstallState(operation.state);
        if (operation.state === "READY" || operation.state === "FAILED") {
          setCompleted(operation);
          setOperationId(null);
        } else timer = window.setTimeout(poll, 500);
      } catch {
        if (active) { setOperationId(null); setFailed(true); }
      }
    };
    void poll();
    return () => { active = false; window.clearTimeout(timer); };
  }, [installOperationId]);
  return { busy, setBusy, installOperationId, setInstallOperationId, installState, setInstallState, completed, failed };
}

function PluginManagerSection({ installation }: { installation: ReturnType<typeof usePluginInstallation> }) {
  const { t } = useI18n();
  const [manager, setManager] = useState<PluginManagerResult | null>(null);
  const [repositoryUrl, setRepositoryUrl] = useState("");
  const [inspection, setInspection] = useState<PluginInspection | null>(null);
  const [installConfirmed, setInstallConfirmed] = useState(false);
  const { busy, setBusy, installOperationId, setInstallOperationId, installState, setInstallState, completed, failed } = installation;
  const [capabilityWarning, setCapabilityWarning] = useState<"documents" | "asr" | null>(null);
  const [capabilityInstallConfirmed, setCapabilityInstallConfirmed] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [technicalDetail, setTechnicalDetail] = useState<string | null>(null);
  const [developerWarning, setDeveloperWarning] = useState(false);
  const [developerConfirmed, setDeveloperConfirmed] = useState(false);
  const [trustingPlugin, setTrustingPlugin] = useState<string | null>(null);
  const [trustConfirmed, setTrustConfirmed] = useState(false);
  const [removingPlugin, setRemovingPlugin] = useState<string | null>(null);
  const [removeConfirmed, setRemoveConfirmed] = useState(false);

  const refresh = useCallback(async () => {
    setTrustingPlugin(null);
    setTrustConfirmed(false);
    setRemovingPlugin(null);
    setRemoveConfirmed(false);
    try {
      setManager(await desktopIpc.listPlugins());
      setMessage(null);
      setTechnicalDetail(null);
    } catch {
      setMessage(t("plugins.loadFailed"));
    }
  }, [t]);

  useEffect(() => { void refresh(); }, [refresh]);

  useEffect(() => {
    if (failed) { setMessage(t("plugins.actionFailed")); return; }
    if (!completed) return;
    void refresh().then(() => {
      setMessage(completed.state === "READY"
        ? completed.capability
          ? t("plugins.capabilityInstallDone", { capability: t(`plugins.${completed.capability}` as TranslationKey) })
          : t("plugins.installedBlocked")
        : t("plugins.installFailed", { code: completed.error_code ?? "DF910" }));
      setTechnicalDetail(completed.state === "FAILED" ? completed.technical_detail ?? null : null);
    });
  }, [completed, failed, refresh, t]);

  const run = async (action: () => Promise<unknown>, success: string) => {
    setBusy(true);
    setMessage(null);
    try {
      await action();
      await refresh();
      setMessage(success);
    } catch {
      setMessage(t("plugins.actionFailed"));
    } finally {
      setBusy(false);
    }
  };

  const runE4Diagnostic = async (pluginId: string) => {
    setBusy(true);
    setMessage(null);
    setTechnicalDetail(null);
    try {
      const result = await desktopIpc.invokePlugin(pluginId, { text: "hello" });
      setMessage(t("plugins.e4DiagnosticResult", { result: JSON.stringify(result) }));
    } catch (reason) {
      setMessage(reason instanceof DesktopIpcError
        ? `${t("common.error.operation")} (${reason.diagnostic.code})`
        : t("common.error.operation"));
    } finally {
      setBusy(false);
    }
  };

  const inspect = async () => {
    setBusy(true);
    setMessage(null);
    setInspection(null);
    setInstallConfirmed(false);
    try {
      const result = await desktopIpc.inspectPluginRepository(repositoryUrl.trim());
      setInspection(result);
      setMessage(result.status === "ADAPTER_REQUIRED" ? t("plugins.adapterRequired") : null);
    } catch {
      setMessage(t("plugins.inspectFailed"));
    } finally {
      setBusy(false);
    }
  };

  const plugins = manager?.plugins ?? [];
  const e4Fixture = manager?.developer_mode
    ? plugins.find((plugin) => plugin.id === "dataforge-e4-fixture"
      && plugin.repository_url === "https://github.com/rikkurea-boop/dataforge-plugin-fixture-e4"
      && plugin.revision === "26034880e4d2359e0c2406ef40754f4ca28e82c4"
      && plugin.trusted_revision === plugin.revision
      && plugin.runtime_type === "python"
      && plugin.capabilities.includes("transform"))
    : undefined;
  const capabilities = [
    { id: "documents" as const, title: t("plugins.documents"), detail: t("plugins.documentsDetail"), statusId: "documents" },
    { id: "media" as const, title: t("plugins.media"), detail: t("plugins.mediaDetail"), statusId: "media" },
    { id: "asr" as const, title: t("plugins.asr"), detail: t("plugins.asrDetail"), statusId: "asr" },
  ];

  return (
    <article className="settings-card plugin-manager-card" aria-labelledby="plugins-title">
      <div className="settings-section-heading">
        <div><div className="eyebrow">{t("plugins.eyebrow")}</div><h2 id="plugins-title">{t("plugins.title")}</h2></div>
        <button className="secondary-action" type="button" onClick={() => void refresh()} disabled={busy || Boolean(installOperationId)}>{t("plugins.refresh")}</button>
      </div>
      <p className="settings-intro">{t("plugins.intro")}</p>
      {message && <p className="plugin-message" role="status">{message}</p>}
      {technicalDetail && <details className="plugin-technical-details">
        <summary>{t("plugins.technicalDetails")}</summary>
        <pre>{technicalDetail}</pre>
      </details>}
      {installOperationId && <div className="plugin-install-progress" role="status" aria-live="polite">
        <strong>{t(`plugins.phase.${installState.toLowerCase()}` as TranslationKey)}</strong>
        <ol>{(["preparing", "downloading", "installing", "verifying"] as const).map((phase) => <li key={phase} className={phase === installState.toLowerCase() ? "current" : ""}>{t(`plugins.phase.${phase}` as TranslationKey)}</li>)}</ol>
      </div>}

      <section className="plugin-section" aria-labelledby="installed-plugins-title">
        <h3 id="installed-plugins-title">{t("plugins.installed")}</h3>
        {manager === null ? <p>{t("plugins.loading")}</p> : plugins.length === 0 ? <p>{t("plugins.none")}</p> : (
          <div className="plugin-list">
            {plugins.map((plugin) => <PluginCard
              key={pluginIdentity(plugin)}
              plugin={plugin}
              developerMode={manager.developer_mode}
              busy={busy}
              trusting={trustingPlugin === pluginIdentity(plugin)}
              trustConfirmed={trustConfirmed}
              removing={removingPlugin === pluginIdentity(plugin)}
              removeConfirmed={removeConfirmed}
              onTrust={() => { setTrustingPlugin(pluginIdentity(plugin)); setTrustConfirmed(false); }}
              onTrustCancel={() => setTrustingPlugin(null)}
              onTrustConfirm={() => void run(async () => {
                if (!trustConfirmed || trustingPlugin !== pluginIdentity(plugin) || !plugin.repository_url) throw new Error("missing confirmed repository identity");
                return desktopIpc.trustPluginRevision(plugin.id, plugin.repository_url, plugin.revision);
              }, t("plugins.trusted")).then(() => setTrustingPlugin(null))}
              onTrustCheck={setTrustConfirmed}
              onToggle={() => void run(() => desktopIpc.setPluginEnabled(plugin.id, !plugin.enabled), plugin.enabled ? t("plugins.disabled") : t("plugins.enabled"))}
              onRemove={() => { setRemovingPlugin(pluginIdentity(plugin)); setRemoveConfirmed(false); }}
              onRemoveCancel={() => setRemovingPlugin(null)}
              onRemoveConfirm={() => {
                if (!removeConfirmed || removingPlugin !== pluginIdentity(plugin)) return;
                void run(() => desktopIpc.removePlugin(plugin.id), t("plugins.removed")).then(() => setRemovingPlugin(null));
              }}
              onRemoveCheck={setRemoveConfirmed}
              t={t}
            />)}
          </div>
        )}
        {e4Fixture && <button className="secondary-action" type="button" disabled={busy} onClick={() => void runE4Diagnostic(e4Fixture.id)}>{t("plugins.e4Diagnostic")}</button>}
      </section>

      <section className="plugin-section" aria-labelledby="capabilities-title">
        <h3 id="capabilities-title">{t("plugins.availableCapabilities")}</h3>
        <div className="plugin-capability-list">
          {capabilities.map((capability) => {
            const status = manager?.capabilities.find((item) => item.id === capability.statusId);
            return <div className="plugin-capability" key={capability.id}>
              <div><strong>{capability.title}</strong><p>{capability.detail}</p></div>
              <div className="plugin-capability-actions">
                <span className={`plugin-state-badge${status?.state === "READY" ? " is-ready" : ""}`}>{t(`plugins.capabilityState.${(status?.state ?? "NOT_INSTALLED").toLowerCase()}` as TranslationKey)}</span>
                {capability.id === "documents" && status?.state === "NOT_INSTALLED" && <button className="secondary-action" type="button" disabled={busy || Boolean(installOperationId)} onClick={() => { setCapabilityWarning("documents"); setCapabilityInstallConfirmed(false); }}>{t("plugins.installDocuments")}</button>}
                {capability.id === "documents" && status?.state === "ASSETS_REQUIRED" && <button className="secondary-action" type="button" disabled={busy || Boolean(installOperationId)} onClick={() => void desktopIpc.selectCapabilityPath("docling_artifacts").then(() => refresh()).catch(() => setMessage(t("plugins.assetSetupFailed")))}>{t("plugins.chooseDocumentAssets")}</button>}
                {capability.id === "media" && status?.state === "RUNTIME_REQUIRED" && <span className="plugin-inline-help">{t("plugins.ffmpegRequired")}</span>}
                {capability.id === "asr" && status?.state === "RUNTIME_REQUIRED" && <button className="secondary-action" type="button" disabled={busy || Boolean(installOperationId)} onClick={() => { setCapabilityWarning("asr"); setCapabilityInstallConfirmed(false); }}>{t("plugins.installAsr")}</button>}
                {capability.id === "asr" && status?.state === "MODEL_REQUIRED" && <button className="secondary-action" type="button" disabled={busy || Boolean(installOperationId)} onClick={() => void desktopIpc.selectCapabilityPath("asr_model").then(() => refresh()).catch(() => setMessage(t("plugins.assetSetupFailed")))}>{t("plugins.chooseAsrModel")}</button>}
              </div>
            </div>;
          })}
        </div>
        {capabilityWarning && <div className="plugin-warning" role="group" aria-label={t("plugins.capabilityInstallWarningTitle")}>
          <strong>{t("plugins.capabilityInstallWarningTitle")}</strong>
          <p>{t(capabilityWarning === "documents" ? "plugins.documentInstallNotice" : "plugins.asrInstallNotice")}</p>
          <label className="plugin-confirm"><input type="checkbox" checked={capabilityInstallConfirmed} onChange={(event) => setCapabilityInstallConfirmed(event.target.checked)} />{t("plugins.capabilityInstallConfirm")}</label>
          <button className="primary-action" type="button" disabled={busy || Boolean(installOperationId) || !capabilityInstallConfirmed} onClick={() => {
            const capability = capabilityWarning;
            setBusy(true);
            void desktopIpc.installCapability(capability, true).then((operation) => {
              setTechnicalDetail(null);
              setInstallOperationId(operation.install_id);
              setInstallState(operation.state);
              setCapabilityWarning(null);
              setCapabilityInstallConfirmed(false);
            }).catch(() => setMessage(t("plugins.actionFailed"))).finally(() => setBusy(false));
          }}>{t("plugins.installConfirmed")}</button>
          <button className="secondary-action" type="button" onClick={() => setCapabilityWarning(null)}>{t("plugins.cancel")}</button>
        </div>}
      </section>

      <section className="plugin-section" aria-labelledby="repository-title">
        <h3 id="repository-title">{t("plugins.installFromRepository")}</h3>
        <label className="plugin-field-label" htmlFor="plugin-repository-url">{t("plugins.repositoryUrl")}</label>
        <div className="plugin-repository-form">
          <input id="plugin-repository-url" type="url" value={repositoryUrl} onChange={(event) => { setRepositoryUrl(event.target.value); setInspection(null); }} placeholder="https://github.com/owner/plugin" autoComplete="url" />
          <button className="secondary-action" type="button" onClick={() => void inspect()} disabled={busy || Boolean(installOperationId) || !repositoryUrl.trim()}>{busy ? t("plugins.working") : t("plugins.inspect")}</button>
        </div>
        {inspection?.status === "READY_TO_REVIEW" && inspection.manifest && (
          <div className="plugin-review" aria-label={t("plugins.reviewSummary")}>
            <strong>{inspection.manifest.name} · {inspection.manifest.plugin_id}</strong>
            <span>{t("plugins.exactRevision")}: <code>{inspection.revision}</code></span>
            <span>{t("plugins.versionApi", { version: inspection.manifest.version, api: inspection.manifest.plugin_api })}</span>
            <span>{t("plugins.runtimeType")}: {inspection.manifest.runtime_type}</span>
            <span>{t("plugins.requestedPermissions")}: {inspection.manifest.permissions.join(", ") || t("plugins.noneDeclared")}</span>
            <span>{t("plugins.dependencies")}: {inspection.manifest.dependencies.join(", ") || t("plugins.noneDeclared")}</span>
            <span>{t("plugins.permissionDiff", {
              added: inspection.permission_diff?.added.join(", ") || t("plugins.none"),
              removed: inspection.permission_diff?.removed.join(", ") || t("plugins.none"),
            })}</span>
            <span>{t("plugins.codeHashes")}: <code>{inspection.manifest_sha256}</code> · <code>{inspection.tree_sha256}</code></span>
            <p>{t("plugins.repositoryInstallDetails")}</p>
            {inspection.existing_plugin ? <p>{t("plugins.updateReviewOnly")}</p> : <>
              <label className="plugin-confirm"><input type="checkbox" checked={installConfirmed} onChange={(event) => setInstallConfirmed(event.target.checked)} />{t("plugins.confirmInstall")}</label>
              <button className="primary-action" type="button" disabled={busy || Boolean(installOperationId) || !installConfirmed} onClick={() => {
                setBusy(true);
                void desktopIpc.installPluginRepository(inspection).then((operation) => {
                  setInstallOperationId(operation.install_id);
                  setInstallState(operation.state);
                  setInstallConfirmed(false);
                  setMessage(null);
                }).catch(() => setMessage(t("plugins.actionFailed"))).finally(() => setBusy(false));
              }}>{t("plugins.installPinned")}</button>
            </>}
          </div>
        )}
      </section>

      <section className="plugin-section plugin-advanced" aria-labelledby="developer-mode-title">
        <h3 id="developer-mode-title">{t("plugins.advanced")}</h3>
        <div className="plugin-developer-mode">
          <div><strong>{t("plugins.developerMode")}</strong><p>{t("plugins.developerModeHelp")}</p></div>
          <span className={manager?.developer_mode ? "plugin-warning-badge" : "plugin-state-badge"}>{manager?.developer_mode ? t("plugins.on") : t("plugins.off")}</span>
        </div>
        {manager?.developer_mode && <p className="plugin-warning" role="alert">{t("plugins.persistentWarning")}</p>}
        {developerWarning ? <div className="plugin-warning" role="group" aria-label={t("plugins.developerWarningTitle")}>
          <strong>{t("plugins.developerWarningTitle")}</strong>
          <p>{t("plugins.developerWarningBody")}</p>
          <label className="plugin-confirm"><input type="checkbox" checked={developerConfirmed} onChange={(event) => setDeveloperConfirmed(event.target.checked)} />{t("plugins.developerWarningConfirm")}</label>
          <button className="primary-action" type="button" disabled={busy || !developerConfirmed} onClick={() => void run(async () => {
            await desktopIpc.setDeveloperMode(true);
            setDeveloperWarning(false);
            setDeveloperConfirmed(false);
          }, t("plugins.developerModeEnabled"))}>{t("plugins.enableDeveloperMode")}</button>
          <button className="secondary-action" type="button" onClick={() => setDeveloperWarning(false)}>{t("plugins.cancel")}</button>
        </div> : <button className="secondary-action" type="button" disabled={busy || manager === null} onClick={() => manager?.developer_mode ? void run(() => desktopIpc.setDeveloperMode(false), t("plugins.developerModeDisabled")) : (setDeveloperWarning(true), setDeveloperConfirmed(false))}>{manager?.developer_mode ? t("plugins.turnOffDeveloperMode") : t("plugins.turnOnDeveloperMode")}</button>}
      </section>
    </article>
  );
}

function pluginIdentity(plugin: PluginView): string {
  return JSON.stringify([plugin.id, plugin.repository_url, plugin.revision]);
}

function PluginCard({ plugin, developerMode, busy, trusting, trustConfirmed, removing, removeConfirmed, onTrust, onTrustCancel, onTrustConfirm, onTrustCheck, onToggle, onRemove, onRemoveCancel, onRemoveConfirm, onRemoveCheck, t }: {
  plugin: PluginView; developerMode: boolean; busy: boolean; trusting: boolean; trustConfirmed: boolean; removing: boolean; removeConfirmed: boolean;
  onTrust: () => void; onTrustCancel: () => void; onTrustConfirm: () => void; onTrustCheck: (value: boolean) => void;
  onToggle: () => void; onRemove: () => void; onRemoveCancel: () => void; onRemoveConfirm: () => void; onRemoveCheck: (value: boolean) => void;
  t: ReturnType<typeof useI18n>["t"];
}) {
  const verified = plugin.trust_class === "DATAFORGE_VERIFIED";
  const trustedExactRevision = developerMode && plugin.trusted_revision === plugin.revision;
  return <article className="plugin-card" aria-label={`${plugin.name} · ${plugin.id}`}>
    <div className="plugin-card-heading"><div><h4>{plugin.name}</h4><code>{plugin.id}</code></div><span className="plugin-state-badge">{t(`plugins.trust.${plugin.trust_class}` as TranslationKey)}</span></div>
    <div className="plugin-facts">
      <span>{t("plugins.version")}: {plugin.version}</span><span>{t("plugins.revision")}: <code>{plugin.revision}</code></span>
      <span>{t("plugins.source")}: {plugin.source}{plugin.repository_url ? ` · ${plugin.repository_url}` : ""}</span>
      <span>{t("plugins.runtimeType")}: {plugin.runtime_type}</span><span>{t("plugins.state")}: {plugin.state}</span>
      <span>{t("plugins.health")}: {plugin.health}</span><span>{t("plugins.enabledState")}: {plugin.enabled ? t("plugins.on") : t("plugins.off")}</span>
      <span>{t("plugins.capabilities")}: {plugin.capabilities.join(", ") || t("plugins.none")}</span>
      <span>{t("plugins.declaredPermissions")}: {plugin.permissions.join(", ") || t("plugins.noneDeclared")}</span>
    </div>
    <p className="plugin-boundary-note">{t(plugin.permission_semantics === "DECLARED_NOT_OS_ENFORCED" ? "plugins.permissionsInformative" : "plugins.permissionsMediated")} {t("plugins.processNotSandboxed")}</p>
    {!verified && plugin.trust_class === "COMMUNITY" && <p className="plugin-boundary-note">{t("plugins.communityNotAudited")}</p>}
    <div className="plugin-actions">
      {plugin.state === "BLOCKED_BY_TRUST" && developerMode && <button className="primary-action" type="button" disabled={busy} onClick={onTrust}>{t("plugins.reviewTrust")}</button>}
      {plugin.state === "DISABLED" && (verified || trustedExactRevision) && <button className="secondary-action" type="button" disabled={busy} onClick={onToggle}>{t("plugins.enable")}</button>}
      {plugin.enabled && <button className="secondary-action" type="button" disabled={busy} onClick={onToggle}>{t("plugins.disable")}</button>}
      {!verified && <button className="secondary-action" type="button" disabled={busy} onClick={onRemove}>{t("plugins.removeRuntime")}</button>}
    </div>
    {trusting && <div className="plugin-warning" role="group" aria-label={t("plugins.trustWarningTitle")}>
      <strong>{t("plugins.trustWarningTitle")}</strong><p>{t("plugins.trustWarningBody", { revision: plugin.revision })}</p>
      <label className="plugin-confirm"><input type="checkbox" checked={trustConfirmed} onChange={(event) => onTrustCheck(event.target.checked)} />{t("plugins.trustWarningConfirm")}</label>
      <button className="primary-action" type="button" disabled={busy || !trustConfirmed || !plugin.repository_url} onClick={onTrustConfirm}>{t("plugins.trustRevision")}</button>
      <button className="secondary-action" type="button" onClick={onTrustCancel}>{t("plugins.cancel")}</button>
    </div>}
    {removing && <div className="plugin-warning" role="group" aria-label={t("plugins.removeWarningTitle")}>
      <strong>{t("plugins.removeWarningTitle")}</strong><p>{t("plugins.removeWarningBody")}</p>
      <label className="plugin-confirm"><input type="checkbox" checked={removeConfirmed} onChange={(event) => onRemoveCheck(event.target.checked)} />{t("plugins.removeWarningConfirm")}</label>
      <button className="primary-action" type="button" disabled={busy || !removeConfirmed} onClick={onRemoveConfirm}>{t("plugins.removeRuntime")}</button>
      <button className="secondary-action" type="button" onClick={onRemoveCancel}>{t("plugins.cancel")}</button>
    </div>}
  </article>;
}

function App() {
  return (
    <AppErrorBoundary>
      <LanguageProvider>
        <AppShell />
      </LanguageProvider>
    </AppErrorBoundary>
  );
}

export { App, openTabsKey, routes, sidebarCollapsedKey, themeKey };
export default App;
