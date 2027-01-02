import { UnifiedSettingsPage, type SettingsTabId } from "./UnifiedSettingsPage";
import { ThemeToggle } from "./components/ThemeToggle";
import {
  Icon,
  routeKeys,
  workspaceStateLabel,
  type Theme,
  type UiMode,
  type Route,
  type OnboardingStep,
  type RouteId,
  type AnyRouteTarget,
} from "./shell/ShellShared";
import { Suspense, lazy, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { MouseEvent as ReactMouseEvent } from "react";
import { setBehaviorFlagNavigator } from "./behaviorFlagStore";
import {
  DesktopIpcError,
  desktopIpc,
  type BackendStatus,
  type VramSession,
  vramSessionFor,
  type DroppedFileEventPayload,
  type DroppedWeightsResult,
  type JobDetail,
  type LiveIpcStatus,
  type ProfileCapability,
  type ProjectLibraryItem,
  type RecentWorkspaceItem,
  type SelectedFile,
  type SourceIngestResult,
  type StudioSftImportResult,
  type UrlInspection,
  type WorkspaceResult,
} from "./desktopIpc";
import { AppErrorBoundary, PaneErrorBoundary } from "./ErrorBoundary";
import { redactSensitiveText } from "./cliRedaction";
import { DataHubPage, type DataHubTab, type DatasetSubMode } from "./DataHubPage";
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
import { useAppUpdater } from "./shell/useAppUpdater";
import { LanguageProvider, translationCatalogs, useI18n } from "./i18n";
import { HomePage, OnboardingPage, EmptyPage } from "./shell/HomeAndOnboarding";
import { usePluginInstallation } from "./shell/SettingsAndPlugins";

const ResearchLabPage = lazy(() => import("./ResearchLabPage").then(m => ({ default: m.ResearchLabPage })));
const ModelsHubPage = lazy(() => import("./ModelsHubPage").then(m => ({ default: m.ModelsHubPage })));
const ProLabsPage = lazy(() => import("./ProLabsPage").then(m => ({ default: m.ProLabsPage })));
const ForgeImpactPanel = lazy(() => import("./ForgeImpactPanel").then((m) => ({ default: m.ForgeImpactPanel })));
const ModelStudioPage = lazy(() => import("./studio/ModelStudioRoute"));
const EvalLabPage = lazy(async () => {
  const [{ EvalLabPage: Page }, { StudioNavigation, SurgeryNavigation }] = await Promise.all([
    import("./studio/EvalLabPage"), import("./BehaviorLabPanel"),
  ]);
  function EvalWorkspace({
    onOpenStudio,
    ...props
  }: React.ComponentProps<typeof Page> & {
    onOpenStudio?: (target: {
      manifestArtifactId?: string;
      objective: "sft" | "dpo" | "orpo";
      preferenceSource?: "pairs" | "dataset";
      pairTraitFilter?: string;
    }) => void;
  }) {
    const { t } = useI18n();
    const root = useRef<HTMLDivElement>(null);
    // The notebook owns its active cell. Reuse its localized tab within this pane.
    function openSurgery() {
      const pane = root.current;
      if (!pane) return;
      const tab = Array.from(pane.querySelectorAll<HTMLButtonElement>('.studio-notebook-bar [role="tab"]'))
        .find(item => item.textContent === t("eval.cellSurgery"));
      tab?.click();
      tab?.focus();
      requestAnimationFrame(() => {
        pane.querySelector<HTMLButtonElement>('[aria-labelledby="stream-surgery-title"] button[aria-expanded="false"].colab-collapse-btn')?.click();
      });
    }
    return <div ref={root} style={{ display: "contents" }}>
      <StudioNavigation.Provider value={onOpenStudio}>
        <SurgeryNavigation.Provider value={openSurgery}><Page {...props} /></SurgeryNavigation.Provider>
      </StudioNavigation.Provider>
    </div>;
  }
  return { default: EvalWorkspace };
});

const LEGACY_ROUTE_IDS = new Set<string>(["sources", "jobs", "datasets", "review", "search", "export"]);

const LocalAiPage = lazy(() => import("./LocalAiPage").then(m => ({ default: m.LocalAiPage })));

const routes: Route[] = [
  {
    id: "home",
    label: "Home",
    icon: "home",
  },
  {
    id: "data",
    label: "Data",
    icon: "datasets",
  },
  {
    id: "models",
    label: "Model Hub",
    icon: "search",
  },
  {
    id: "studio",
    label: "Model Studio",
    icon: "spark",
  },
  {
    id: "eval",
    label: "Eval Lab",
    icon: "diagnostics",
  },
  { id: "research", label: "Paper2Exec", icon: "research" },
  { id: "pro-labs", label: "Automation & Distributed", icon: "jobs" },
  {
    id: "impact",
    label: "Forge Impact",
    icon: "impact",
  },
  {
    id: "local-ai",
    label: "Local AI",
    icon: "chat",
  },
  {
    id: "diagnostics",
    label: "Setup",
    icon: "diagnostics",
  },
  {
    id: "settings",
    label: "Settings",
    icon: "settings",
  },
];

const allRoutes = routes;

const SIMPLE_MODE_ROUTE_IDS: readonly RouteId[] = [
  "home",
  "models",
  "studio",
  "eval",
  "research",
  "local-ai",
  "diagnostics",
  "settings",
];

function isSimpleModeRoute(id: RouteId): boolean {
  return SIMPLE_MODE_ROUTE_IDS.includes(id);
}

const themeKey = "dataforge.desktop.theme.v2";
const openTabsKey = "dataforge.desktop.openTabs";
const sidebarCollapsedKey = "dataforge.desktop.sidebarCollapsed";
const panelOpenKey = "dataforge.desktop.panelOpen";
const panelTabKey = "dataforge.desktop.panelTab";
const panelHeightKey = "dataforge.desktop.panelHeight";
const uiModeKey = "dataforge.desktop.uiMode";

function readUiMode(): UiMode {
  try {
    const saved = window.localStorage.getItem(uiModeKey);
    if (saved === "simple" || saved === "pro") return saved;
  } catch {
    // Default to Simple Mode when storage is unavailable.
  }
  return "simple";
}

const DEFAULT_PANEL_HEIGHT = 220;
const MIN_PANEL_HEIGHT = 140;
const MAX_PANEL_HEIGHT = 420;

function clampNumber(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function readTheme(): Theme {
  try {
    const saved = window.localStorage.getItem(themeKey);
    if (saved === "light" || saved === "dark" || saved === "amber" || saved === "system") return saved;
  } catch {
    // The shell remains usable if local preference storage is unavailable.
  }
  return "dark";
}

function readOpenTabs(initialRoute: RouteId): RouteId[] {
  return initialRoute === "home" ? ["home"] : ["home", initialRoute];
}

function readSidebarCollapsed(): boolean {
  try {
    return window.localStorage.getItem(sidebarCollapsedKey) === "true";
  } catch {
    return false;
  }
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
    if (raw === "output" || raw === "jobs" || raw === "qa" || raw === "terminal" || raw === "agent") return raw;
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

function parseLocationHash(): {
  route: RouteId;
  dataTab: DataHubTab;
  datasetMode: DatasetSubMode;
  searchQuery: string;
  exportOpen: boolean;
} {
  const hash = window.location.hash;
  const qIdx = hash.indexOf("?");
  const rawPath = (qIdx >= 0 ? hash.slice(0, qIdx) : hash).replace(/^#\/?/, "");
  const params = new URLSearchParams(qIdx >= 0 ? hash.slice(qIdx + 1) : "");
  if (rawPath === "eval" && (params.get("tab") ?? new URLSearchParams(window.location.search).get("tab")) === "impact") {
    return { route: "impact", dataTab: "import", datasetMode: "datasets", searchQuery: "", exportOpen: false };
  }
  if (rawPath === "sources" || rawPath === "jobs") {
    return { route: "data", dataTab: "import", datasetMode: "datasets", searchQuery: "", exportOpen: false };
  }
  if (rawPath === "datasets") {
    return { route: "data", dataTab: "datasets", datasetMode: "datasets", searchQuery: "", exportOpen: false };
  }
  if (rawPath === "review") {
    return { route: "data", dataTab: "datasets", datasetMode: "review", searchQuery: "", exportOpen: false };
  }
  if (rawPath === "search") {
    return { route: "data", dataTab: "datasets", datasetMode: "datasets", searchQuery: params.get("q") ?? "", exportOpen: false };
  }
  if (rawPath === "export") {
    return { route: "data", dataTab: "datasets", datasetMode: "datasets", searchQuery: "", exportOpen: true };
  }
  if (rawPath === "data") {
    const tabParam = params.get("tab");
    const modeParam = params.get("mode");
    return {
      route: "data",
      dataTab: tabParam === "datasets" || modeParam === "review" ? "datasets" : "import",
      datasetMode: modeParam === "review" ? "review" : "datasets",
      searchQuery: params.get("q") ?? "",
      exportOpen: params.get("export") === "1",
    };
  }
  const route = allRoutes.some((item) => item.id === rawPath) ? (rawPath as RouteId) : "home";
  return { route, dataTab: "import", datasetMode: "datasets", searchQuery: "", exportOpen: false };
}

function stateForError(error: unknown): BackendStatus["state"] {
  if (!(error instanceof DesktopIpcError)) return "disconnected";
  return ["DF620", "DF621", "DF622", "DF623"].includes(error.diagnostic.code)
    ? "unavailable"
    : "disconnected";
}

function defaultSplitFor(primary: RouteId): RouteId {
  if (primary === "data") return "studio";
  if (primary === "studio" || primary === "impact") return "eval";
  if (primary === "eval") return "studio";
  return "data";
}

function UpdateModal({ updater, backendVersion, onClose }: {
  updater: ReturnType<typeof useAppUpdater>;
  backendVersion: string;
  onClose: () => void;
}) {
  const { t, language } = useI18n();
  const { updateInfo: info, updatePhase: phase, installedVersion, downloaded } = updater;
  const available = info?.updateAvailable;
  const current = info?.currentVersion || backendVersion || "1.5.1";
  const target = available && info.latestVersion;
  const published = info?.publishedAt ? new Date(info.publishedAt) : null;
  const busy = phase === "checking" || phase === "installing";
  const catalog: Record<string, string> = translationCatalogs()[language];
  const primary = phase === "installed"
    ? catalog["settings.updateRelaunch"] ?? t("settings.updateRestart")
    : available && info.canInstallInApp
      ? catalog["settings.updateInstallNow"] ?? (language === "vi" ? "Cập nhật ngay" : "Update now")
      : t("settings.updateCheck");
  const title = installedVersion ? t("settings.updateInstalled", { version: installedVersion })
    : available ? t("statusbar.updateModalTitleNew")
    : phase === "up_to_date" ? t("statusbar.updateModalTitleCurrent")
    : t("statusbar.updateModalTitleCheck");
  const subtitle = phase === "checking" ? t("settings.updateChecking")
    : phase === "installing" ? t("settings.updateInstalling")
    : phase === "error" ? t("settings.updateError")
    : downloaded ? t("settings.updateDownloaded")
    : target ? t(info.canInstallInApp ? "statusbar.updateReadySub" : "settings.updateAvailable", { version: target })
    : null;

  return (
    <div className="update-modal-backdrop" onClick={event => { if (event.target === event.currentTarget) onClose(); }}>
      <section className="update-modal" role="dialog" aria-modal="true" aria-labelledby="update-title">
        <header className="update-modal-head">
          <h2 id="update-title">{title}</h2>
          <button type="button" autoFocus className="update-modal-close" aria-label={t("statusbar.closeUpdateModal")} onClick={onClose}>
            <Icon name="close" size={16} />
          </button>
        </header>
        {subtitle && <p className="update-modal-sub" aria-live="polite">{subtitle}</p>}
        <dl className="update-modal-rows">
          <div className="update-modal-row"><dt>{t("statusbar.updateRowDesktop")}</dt><dd>v{current}{target && ` → v${target}`}</dd></div>
          <div className="update-modal-row"><dt>{t("statusbar.updateRowPackage")}</dt><dd>{info?.assetName ?? "—"}</dd></div>
          <div className="update-modal-row"><dt>{t("statusbar.updateRowPublished")}</dt><dd>
            {published && Number.isFinite(published.getTime()) ? published.toLocaleDateString(language, { dateStyle: "medium" }) : "—"}
          </dd></div>
        </dl>
        <div className="update-modal-actions">
          <button type="button" className="secondary-action" onClick={onClose}>{t(available ? "statusbar.updateLater" : "statusbar.closeUpdateModal")}</button>
          <button type="button" className="primary-action" disabled={busy} onClick={() => void updater.handleUpdateAction()}>{primary}</button>
        </div>
        {info?.releaseUrl && <button type="button" className="update-modal-notes" onClick={() => void updater.openReleaseNotes()}>{t("statusbar.releaseNotes")} →</button>}
      </section>
    </div>
  );
}

function AppShell() {
  const { t, language, setLanguage } = useI18n();
  const updater = useAppUpdater({ pushToast, t, autoCheckOnMount: true });
  const [updateModalOpen, setUpdateModalOpen] = useState(false);
  const [initialHash] = useState(parseLocationHash);
  const [active, setActive] = useState<RouteId>(initialHash.route);
  const [dataTab, setDataTab] = useState<DataHubTab>(initialHash.dataTab);
  const [datasetMode, setDatasetMode] = useState<DatasetSubMode>(initialHash.datasetMode);
  const [dataSearchQuery, setDataSearchQuery] = useState(initialHash.searchQuery);
  const [dataExportOpen, setDataExportOpen] = useState(initialHash.exportOpen);
  const [openTabs, setOpenTabs] = useState<RouteId[]>(() => readOpenTabs(initialHash.route));
  const [splitRoute, setSplitRoute] = useState<RouteId | null>(null);
  const [, setTabMenuOpen] = useState(false);
  const [, setBreadcrumbMenuOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(readSidebarCollapsed);
  const [uiMode, setUiMode] = useState<UiMode>(readUiMode);
  const [trainingGroupOpen, setTrainingGroupOpen] = useState(true);
  const uiModeRef = useRef<UiMode>(uiMode);
  uiModeRef.current = uiMode;
  useEffect(() => {
    try {
      window.localStorage.setItem(uiModeKey, uiMode);
    } catch {
      // Ignore storage write errors in restricted webviews.
    }
  }, [uiMode]);
  const [panelOpen, setPanelOpen] = useState<boolean>(readPanelOpen);
  const [panelTab, setPanelTab] = useState<BottomPanelTab>(readPanelTab);
  const [researchProject, setResearchProject] = useState<string | null>(null);
  useLayoutEffect(() => {
    function handleProject(event: Event) {
      const id = (event as CustomEvent).detail?.projectId;
      setResearchProject(typeof id === "string" ? id.trim() || null : null);
      if (event.type === "dataforge:open-agent-cli") {
        setPanelTab("agent");
        setPanelOpen(true);
      }
    }
    window.addEventListener("dataforge:active-research-project", handleProject);
    window.addEventListener("dataforge:open-agent-cli", handleProject);
    return () => {
      window.removeEventListener("dataforge:active-research-project", handleProject);
      window.removeEventListener("dataforge:open-agent-cli", handleProject);
    };
  }, []);
  const [panelHeight, setPanelHeight] = useState<number>(readPanelHeight);
  const [isResizing, setIsResizing] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [paletteEntities, setPaletteEntities] = useState<CommandPaletteItem[]>([]);
  const [pendingResearchDrop, setPendingResearchDrop] = useState<{ nonce: number; payload: DroppedFileEventPayload } | null>(null);
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [droppedWeights, setDroppedWeights] = useState<DroppedWeightsResult | null>(null);
  const [recentWorkspaces, setRecentWorkspaces] = useState<RecentWorkspaceItem[]>([]);
  const [projectLibrary, setProjectLibrary] = useState<ProjectLibraryItem[]>([]);
  const [libraryDegraded, setLibraryDegraded] = useState(false);
  const [suggestedLocationLabel, setSuggestedLocationLabel] = useState("DataForgeProjects");
  const [recentMenuOpen, setRecentMenuOpen] = useState(false);
  const [theme, setTheme] = useState<Theme>(readTheme);
  const [settingsTab, setSettingsTab] = useState<SettingsTabId>("general");
  const [backend, setBackend] = useState<BackendStatus>({ state: "starting", diagnostic: null });
  const [backendVersion, setBackendVersion] = useState("");
  const [vramSession, setVramSession] = useState<VramSession>();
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
  const [sftImportResult, setSftImportResult] = useState<StudioSftImportResult | null>(null);
  const [sftImportNonce, setSftImportNonce] = useState(0);
  const [urlDraft, setUrlDraft] = useState("");
  const [urlInspection, setUrlInspection] = useState<UrlInspection | null>(null);
  const [urlProfiles, setUrlProfiles] = useState<ProfileCapability[]>([]);
  const [selectedUrlProfile, setSelectedUrlProfile] = useState("");
  const [busy, setBusy] = useState(false);
  const busyCount = useRef(0);
  const [, setActionError] = useState<string | null>(null);
  const [agentAutoFollow, setAgentAutoFollow] = useState(true);
  const [liveIpcInfo, setLiveIpcInfo] = useState<LiveIpcStatus | null>(null);
  const [pendingGpuAction, setPendingGpuAction] = useState<{
    id: string;
    power?: "on" | "off" | "toggle";
    target?: string;
  } | null>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const previousView = useRef<string | null>(null);
  const tabMenuRef = useRef<HTMLDivElement>(null);
  const breadcrumbMenuRef = useRef<HTMLDivElement>(null);
  const recentMenuRef = useRef<HTMLDivElement>(null);
  const workspaceValidRef = useRef(false);
  const activeRouteRef = useRef<RouteId>(active);
  const agentAutoFollowRef = useRef(agentAutoFollow);
  const panelOpenRef = useRef(panelOpen);
  const panelTabRef = useRef<BottomPanelTab>(panelTab);
  const navigateToRef = useRef<(id: AnyRouteTarget, query?: string) => void>(() => undefined);
  workspaceValidRef.current = workspace.state === "valid" && backend.state === "connected";
  activeRouteRef.current = active;
  agentAutoFollowRef.current = agentAutoFollow;
  panelOpenRef.current = panelOpen;
  panelTabRef.current = panelTab;
  const showingOnboarding = active === "home" && onboardingStep !== null;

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
      const [recent, library] = await Promise.all([
        desktopIpc.workspaceRecent().catch(() => ({ workspaces: [] })),
        desktopIpc.projectLibraryList().catch(() => null),
      ]);
      if (request !== workspaceRequest.current) return null;
      const items = Array.isArray(recent?.workspaces) ? recent.workspaces : [];
      const fallbackLibrary: ProjectLibraryItem[] = items.map((item) => ({
        id: item.id,
        projectId: item.projectId,
        displayName: item.displayName,
        active: item.active,
        lastOpenedAt: item.lastOpenedAt ?? "",
        status: item.status ?? "ready",
        disambiguator: item.disambiguator,
      }));
      const nextLibrary = Array.isArray(library?.projects) ? library.projects : fallbackLibrary;
      const nextDegraded = Boolean(library?.indexDegraded);
      const workspaceId = knownId ?? result.workspaceId ?? items.find((item) => item.active)?.id
        ?? nextLibrary.find((item) => item.active)?.id
        ?? workspaceRef.current.workspaceId ?? `session-${workspaceGeneration.current}`;
      const projectId = result.projectId
        ?? items.find((item) => item.id === workspaceId)?.projectId
        ?? nextLibrary.find((item) => item.id === workspaceId)?.projectId
        ?? items.find((item) => item.active)?.projectId
        ?? nextLibrary.find((item) => item.active)?.projectId
        ?? null;
      if (
        workspaceId !== workspaceRef.current.workspaceId
        || result.state !== workspaceRef.current.state
        || (projectId ?? null) !== (workspaceRef.current.projectId ?? null)
      ) {
        workspaceGeneration.current += 1;
        resetWorkspaceSessionState();
        setActionError(null);
      }
      const identified = { ...result, workspaceId, projectId };
      workspaceRef.current = identified;
      setRecentWorkspaces(items);
      setProjectLibrary(nextLibrary);
      setLibraryDegraded(nextDegraded);
      if (library?.suggestedLocationLabel) {
        setSuggestedLocationLabel(library.suggestedLocationLabel);
      }
      setWorkspace(identified);
      setWorkspaceLoaded(true);
      return { ...identified, hasRegisteredProjects: nextLibrary.length > 0 || nextDegraded };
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
      if (status.state !== "connected") {
        setBackendVersion("");
        setVramSession(undefined);
      }
    };
    const checkHealth = async () => {
      const health = await desktopIpc.healthPing();
      if (!active) return;
      const next = vramSessionFor(health);
      setVramSession((prior) => prior?.id === next?.id && prior?.objective === next?.objective ? prior : next);
      setBackendVersion(health?.dataforgeVersion?.trim() ?? "");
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
          const showLibraryDirectly = Boolean(currentWorkspace.hasRegisteredProjects);
          setOnboardingStep(
            currentWorkspace.state === "valid"
              ? null
              : currentWorkspace.state === "not_selected" && !showLibraryDirectly
                ? "welcome"
                : "workspace",
          );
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
      const parsed = parseLocationHash();
      if (parsed.route === "impact" && /^#\/?eval(?:\?|$)/.test(window.location.hash)) {
        const url = new URL(window.location.href);
        if (url.searchParams.get("tab") === "impact") url.searchParams.delete("tab");
        url.hash = "/impact";
        window.history.replaceState(window.history.state, "", url);
      }
      setActive(parsed.route);
      if (parsed.route === "data") {
        setDataTab(parsed.dataTab);
        setDatasetMode(parsed.datasetMode);
        setDataSearchQuery(parsed.searchQuery);
        setDataExportOpen(parsed.exportOpen);
      }
      setSplitRoute((current) => current === parsed.route ? defaultSplitFor(parsed.route) : current);
    };
    syncRoute();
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
        setUpdateModalOpen(false);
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
    const actor = redactSensitiveText(event.actor || "agent");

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
    } else if (event.method === "live.ui.theme") {
      const nextTheme = event.targetQuery;
      if (nextTheme === "dark" || nextTheme === "light" || nextTheme === "amber" || nextTheme === "system") {
        setTheme(nextTheme);
      }
    } else if (event.method === "live.ui.mode") {
      const nextMode = event.targetQuery;
      if (nextMode === "simple" || nextMode === "pro") {
        setUiMode(nextMode);
      }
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
      typeof target === "string"
      && (allRoutes.some((item) => item.id === target) || LEGACY_ROUTE_IDS.has(target));
    const shouldFollow =
      event.method === "live.ui.navigate" || agentAutoFollowRef.current;
    if (isRouteValid && shouldFollow) {
      navigateToRef.current(target as AnyRouteTarget, event.targetQuery || undefined);
    }

    if (event.splitRoute !== undefined) {
      if (event.splitRoute === "") {
        setSplitRoute(null);
      } else if (LEGACY_ROUTE_IDS.has(event.splitRoute)) {
        setSplitRoute("data");
      } else if (allRoutes.some((item) => item.id === event.splitRoute)) {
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
            const gateMsg = t("projectGate.dropBlocked");
            pushToast({ kind: "warning", title: gateMsg });
            appendOutput({ level: "warn", source: "drop", message: gateMsg });
            setOnboardingStep("workspace");
            navigateTo("home");
            return;
          }
          const inResearch = activeRouteRef.current === "research";
          if (payload.kind === "unsupported" ||
              (!inResearch && (payload.kind === "research" || payload.kind === "directory"))) {
            const msg = t("drop.unsupported", { name: payload.displayName });
            pushToast({ kind: "warning", title: msg });
            appendOutput({ level: "warn", source: "drop", message: msg });
            return;
          }
          if (inResearch && payload.kind !== "weights") {
            setPendingResearchDrop({ nonce: Date.now(), payload });
            return;
          }
          const generation = workspaceGeneration.current;
          const targetProjectId = workspaceRef.current.projectId ?? null;
          const isSameScope = () =>
            generation === workspaceGeneration.current
            && (workspaceRef.current.projectId ?? null) === targetProjectId;
          try {
            if (payload.kind === "source") {
              const selected = await desktopIpc.acceptDroppedSource();
              if (!selected || !isSameScope()) return;
              setSelectedFile(selected);
              selectedFileRef.current = selected;
              localIngestion.current = null;
              const prof = await desktopIpc.listProfiles();
              if (!isSameScope()) return;
              setProfiles(prof.profiles);
              setSelectedProfile(prof.profiles.find((item) => item.available)?.id ?? "");
              navigateTo("data", "tab=import");
              const msg = t("drop.sourceReady", { name: selected.displayName });
              pushToast({ kind: "success", title: msg });
              appendOutput({ level: "success", source: "drop", message: msg });
            } else if (payload.kind === "pairs") {
              const imported = await desktopIpc.importDroppedPairs();
              if (!imported || !isSameScope()) return;
              setSftImportResult(imported);
              setSftImportNonce((n) => n + 1);
              if (activeRouteRef.current !== "studio") {
                navigateTo("data", "tab=import");
              }
              const msg = t("drop.pairsImported", {
                count: imported.accepted_count,
                name: imported.display_name || payload.displayName,
              });
              pushToast({ kind: "success", title: msg });
              appendOutput({ level: "success", source: "drop", message: msg });
            } else if (payload.kind === "weights") {
              const weights = await desktopIpc.acceptDroppedWeights();
              if (!weights || !isSameScope()) return;
              setDroppedWeights(weights);
              navigateTo("eval");
              const msg = t("drop.weightsReady", { name: weights.displayName });
              pushToast({ kind: "success", title: msg });
              appendOutput({ level: "success", source: "drop", message: msg });
            }
          } catch (error) {
            if (!isSameScope()) return;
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

  const link = (id: AnyRouteTarget) => `#/${id}`;

  function navigateTo(id: AnyRouteTarget, query?: string) {
    window.location.hash = query ? `#/${id}?${query}` : `#/${id}`;
    const parsed = parseLocationHash();
    const resolvedRoute = parsed.route;
    setActive(resolvedRoute);
    if (resolvedRoute === "data") {
      setDataTab(parsed.dataTab);
      setDatasetMode(parsed.datasetMode);
      setDataSearchQuery(parsed.searchQuery);
      setDataExportOpen(parsed.exportOpen);
    }
    setOpenTabs((prev) => (prev.includes(resolvedRoute) ? prev : [...prev, resolvedRoute]));
    setSplitRoute((prev) => (prev === resolvedRoute ? defaultSplitFor(resolvedRoute) : prev));
    setTabMenuOpen(false);
    setBreadcrumbMenuOpen(false);
  }
  navigateToRef.current = navigateTo;
  useEffect(() => {
    setBehaviorFlagNavigator(() => navigateToRef.current("eval", "tab=behavior"));
    return () => setBehaviorFlagNavigator(null);
  }, []);
  useEffect(() => {
    if (uiMode !== "simple" || showingOnboarding) return;
    if (!isSimpleModeRoute(active)) {
      navigateToRef.current(workspace.state === "valid" ? "studio" : "home");
    }
  }, [uiMode, active, showingOnboarding, workspace.state]);

  function toggleSplitView() {
    setSplitRoute((prev) => (prev ? null : defaultSplitFor(active)));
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
    setTheme((prev) => (prev === "system" ? "light" : prev === "light" ? "dark" : prev === "dark" ? "amber" : "system"));
  }

  function toggleLanguage() {
    setLanguage(language === "en" ? "vi" : "en");
  }

  async function runAction(action: (isCurrent: () => boolean) => Promise<void>, changesWorkspace = false) {
    if (!changesWorkspace && busyCount.current > 0) return;
    const generation = workspaceGeneration.current;
    const projectId = workspaceRef.current.projectId ?? null;
    const isCurrent = () =>
      generation === workspaceGeneration.current
      && (workspaceRef.current.projectId ?? null) === projectId;
    busyCount.current += 1;
    setBusy(true);
    setActionError(null);
    try {
      await action(isCurrent);
    } catch (error) {
      if (!changesWorkspace && !isCurrent()) return;
      setActionError(error instanceof DesktopIpcError
        ? `${t("common.error.action")} (${error.diagnostic.code})`
        : t("common.error.action"));
    } finally {
      busyCount.current = Math.max(0, busyCount.current - 1);
      if (busyCount.current === 0) setBusy(false);
    }
  }

  function gateToProjectSelection() {
    const msg = t("projectGate.actionBlocked");
    pushToast({ kind: "warning", title: msg });
    appendOutput({ level: "warn", source: "workspace", message: msg });
    setOnboardingStep("workspace");
    navigateTo("home");
  }

  function resetWorkspaceSessionState() {
    setJobs([]);
    setSelectedFile(null);
    selectedFileRef.current = null;
    localIngestion.current = null;
    setProfiles([]);
    setSftImportResult(null);
    setUrlInspection(null);
    setUrlProfiles([]);
    setSelectedUrlProfile("");
    setUrlDraft("");
    setSelectedProfile("");
    setDroppedWeights(null);
    setPendingResearchDrop(null);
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

  async function createProjectQuick(name: string, useDefaultLocation: boolean) {
    setRecentMenuOpen(false);
    await runAction(async () => {
      const result = await loadWorkspace(
        () => desktopIpc.projectLibraryCreate(name, useDefaultLocation),
        true,
        undefined,
        true,
      );
      if (!result) return;
      if (result.state === "valid") {
        setOnboardingStep(null);
        await refreshJobs();
        const wsName = result.displayName ?? name;
        const msg = t("projects.createdToast", { name: wsName });
        pushToast({ kind: "success", title: msg });
        appendOutput({ level: "success", source: "workspace", message: msg });
        // Empty new project routes straight to AutoForge in Simple Mode, or Import in Pro Mode.
        if (uiModeRef.current === "simple") {
          navigateTo("studio");
        } else {
          setDataTab("import");
          window.location.hash = "#/data?tab=import";
        }
      }
    }, true);
  }

  async function openLibraryProject(id: string) {
    setRecentMenuOpen(false);
    await runAction(async () => {
      const result = await loadWorkspace(() => desktopIpc.projectLibraryOpen(id), true, id);
      if (!result) return;
      const boundGeneration = workspaceGeneration.current;
      const boundProjectId = result.projectId ?? null;
      const isBound = () =>
        boundGeneration === workspaceGeneration.current
        && (workspaceRef.current.projectId ?? null) === boundProjectId
        && workspaceRef.current.workspaceId === result.workspaceId;
      if (result.state === "valid") {
        setOnboardingStep(null);
        const recentJobs = await desktopIpc.listRecentJobs().catch(() => ({ jobs: [] }));
        if (!isBound()) return;
        const nextJobs = Array.isArray(recentJobs?.jobs) ? recentJobs.jobs : [];
        setJobs(nextJobs);
        const wsName = result.displayName ?? t("status.workspaceReady");
        pushToast({ kind: "success", title: t("toast.workspaceSwitched", { name: wsName }) });
        appendOutput({ level: "success", source: "workspace", message: t("toast.workspaceSwitched", { name: wsName }) });
        if (uiModeRef.current === "simple") {
          navigateTo("studio");
        } else if (nextJobs.length === 0) {
          setDataTab("import");
          window.location.hash = "#/data?tab=import";
          pushToast({ kind: "info", title: t("projects.emptyProjectRouted") });
        }
      }
    }, true);
  }

  async function renameLibraryProject(id: string, displayName: string) {
    await runAction(async () => {
      const updated = await desktopIpc.projectLibraryRename(id, displayName);
      setProjectLibrary((prev) => prev.map((item) => item.id === id ? { ...item, displayName: updated.displayName } : item));
      setRecentWorkspaces((prev) => prev.map((item) => item.id === id ? { ...item, displayName: updated.displayName } : item));
      if (workspaceRef.current.workspaceId === id) {
        const nextWs = { ...workspaceRef.current, displayName: updated.displayName };
        workspaceRef.current = nextWs;
        setWorkspace(nextWs);
      }
      const msg = t("projects.renameSuccess", { name: updated.displayName });
      pushToast({ kind: "success", title: msg });
      appendOutput({ level: "info", source: "workspace", message: msg });
    });
  }

  async function reconnectLibraryProject(id: string) {
    setRecentMenuOpen(false);
    setActionError(null);
    setBusy(true);
    try {
      const result = await loadWorkspace(() => desktopIpc.projectLibraryReconnect(id), true, undefined, true);
      if (!result) return;
      if (result.state === "valid") {
        setOnboardingStep(null);
        await refreshJobs();
        const wsName = result.displayName ?? t("status.workspaceReady");
        const msg = t("projects.reconnectedToast", { name: wsName });
        pushToast({ kind: "success", title: msg });
        appendOutput({ level: "success", source: "workspace", message: msg });
      }
    } catch (error) {
      const msg = error instanceof DesktopIpcError && error.diagnostic.code === "DF003"
        ? t("projects.reconnectMismatch")
        : t("common.error.action");
      setActionError(msg);
      pushToast({ kind: "error", title: msg });
    } finally {
      setBusy(false);
    }
  }

  async function removeLibraryProject(id: string) {
    await runAction(async () => {
      const result = await desktopIpc.projectLibraryRemove(id);
      const nextProjects = Array.isArray(result?.projects) ? result.projects : [];
      setProjectLibrary(nextProjects);
      setRecentWorkspaces((prev) => prev.filter((item) => item.id !== id));
      if (workspaceRef.current.workspaceId === id) {
        workspaceGeneration.current += 1;
        resetWorkspaceSessionState();
        const cleared: WorkspaceResult = { state: "not_selected", workspaceId: `session-${workspaceGeneration.current}` };
        workspaceRef.current = cleared;
        setWorkspace(cleared);
        setOnboardingStep("workspace");
      }
      const msg = t("projects.removedToast");
      pushToast({ kind: "info", title: msg });
      appendOutput({ level: "info", source: "workspace", message: msg });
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
    if (!workspaceValidRef.current) {
      gateToProjectSelection();
      return;
    }
    await runAction(async (isCurrent) => {
      const selected = await desktopIpc.selectSourceFile();
      if (!selected || !isCurrent()) return;
      setSelectedFile(selected);
      selectedFileRef.current = selected;
      localIngestion.current = null;
      const result = await desktopIpc.listProfiles();
      if (!isCurrent()) return;
      setProfiles(result.profiles);
      setSelectedProfile(result.profiles.find((item) => item.available)?.id ?? "");
    });
  }

  async function importSftPairs() {
    if (!workspaceValidRef.current) {
      gateToProjectSelection();
      return;
    }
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
    if (!requestedUrl) return;
    if (!workspaceValidRef.current) {
      gateToProjectSelection();
      return;
    }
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
    if (!workspaceValidRef.current) {
      gateToProjectSelection();
      return;
    }
    if (!urlInspection || !selectedUrlProfile) return;
    await runAction(async (isCurrent) => {
      const imported = await desktopIpc.ingestUrl(urlInspection.canonicalUrl);
      if (!isCurrent()) return;
      await desktopIpc.submitJob(imported.materializationId, selectedUrlProfile);
      if (!isCurrent()) return;
      await refreshJobs();
      if (!isCurrent()) return;
      pushToast({ kind: "success", title: t("toast.jobSubmitted") });
      appendOutput({ level: "success", source: "jobs", message: `${t("toast.jobSubmitted")} (${selectedUrlProfile})` });
      setDataTab("import");
      window.location.hash = "#/data?tab=import";
    });
  }

  async function importAndStart() {
    if (!workspaceValidRef.current) {
      gateToProjectSelection();
      return;
    }
    if (!selectedFile || !selectedProfile) return;
    await runAction(async (isCurrent) => {
      const file = selectedFile;
      const imported = localIngestion.current?.file === file
        ? localIngestion.current.result
        : await desktopIpc.ingestSelectedFile();
      if (!isCurrent() || selectedFileRef.current !== file) return;
      localIngestion.current = { file, result: imported };
      await desktopIpc.submitJob(imported.materializationId, selectedProfile);
      if (!isCurrent()) return;
      await refreshJobs();
      if (!isCurrent()) return;
      pushToast({ kind: "success", title: t("toast.jobSubmitted") });
      appendOutput({ level: "success", source: "jobs", message: `${t("toast.jobSubmitted")} (${selectedProfile})` });
      setDataTab("import");
      window.location.hash = "#/data?tab=import";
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

  const paletteCommands = useMemo<CommandPaletteItem[]>(() => {
    const navGroup = t("palette.groupNavigation");
    const wsGroup = t("palette.groupWorkspace");
    const wbGroup = t("palette.groupWorkbench");
    const actGroup = t("palette.groupActions");
    const readyForActions = workspace.state === "valid" && backend.state === "connected";

    const items: CommandPaletteItem[] = allRoutes.map((item) => ({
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
        id: "wb:uiMode",
        group: wbGroup,
        label: uiMode === "simple"
          ? (language === "vi" ? "Chế độ: Chuyển sang Pro" : "Mode: Switch to Pro")
          : (language === "vi" ? "Chế độ: Chuyển sang Đơn giản" : "Mode: Switch to Simple"),
        keywords: "mode simple pro beginner advanced",
        run: () => setUiMode((prev) => (prev === "simple" ? "pro" : "simple")),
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
        keywords: "setup diagnostics doctor check health",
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
    const targetRoute = allRoutes.find((item) => item.id === targetRouteId) ?? allRoutes[0];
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
            projectLibrary={projectLibrary}
            indexDegraded={libraryDegraded}
            suggestedLocationLabel={suggestedLocationLabel}
            busy={busy}
            onBegin={() => setOnboardingStep("workspace")}
            onChooseWorkspace={chooseWorkspace}
            onInitializeWorkspace={initializeWorkspace}
            onClearWorkspace={() => void clearRememberedWorkspace()}
            onSwitchRecent={(id) => void switchRecentWorkspace(id)}
            onCreateProject={(name, useDefault) => void createProjectQuick(name, useDefault)}
            onOpenLibraryProject={(id) => void openLibraryProject(id)}
            onReconnectProject={(id) => void reconnectLibraryProject(id)}
            onRenameProject={(id, displayName) => void renameLibraryProject(id, displayName)}
            onRemoveProject={(id) => void removeLibraryProject(id)}
            onOpenDataForge={() => setOnboardingStep(null)}
          />
        );
      }
      return (
        <HomePage
          go={link}
          backend={backend}
          workspace={workspace}
          jobs={jobs}
          projectLibrary={projectLibrary}
          indexDegraded={libraryDegraded}
          suggestedLocationLabel={suggestedLocationLabel}
          busy={busy}
          uiMode={uiMode}
          onChooseWorkspace={() => void chooseWorkspace("open")}
          onInitializeWorkspace={() => void initializeWorkspace()}
          onCreateProject={(name, useDefault) => void createProjectQuick(name, useDefault)}
          onOpenLibraryProject={(id) => void openLibraryProject(id)}
          onReconnectProject={(id) => void reconnectLibraryProject(id)}
          onRenameProject={(id, displayName) => void renameLibraryProject(id, displayName)}
          onRemoveProject={(id) => void removeLibraryProject(id)}
        />
      );
    }
    if (targetRouteId === "data") {
      return (
        <DataHubPage
          activeTab={dataTab}
          onSelectTab={(tab) => {
            setDataTab(tab);
            if (tab === "import") {
              window.location.hash = "#/data?tab=import";
            } else {
              setDatasetMode("datasets");
              window.location.hash = "#/data?tab=datasets";
            }
          }}
          datasetMode={datasetMode}
          onChangeDatasetMode={(nextMode) => {
            setDatasetMode(nextMode);
            window.location.hash = nextMode === "review" ? "#/review" : "#/data?tab=datasets";
          }}
          initialSearchQuery={dataSearchQuery}
          initialExportOpen={dataExportOpen}
          ready={workspace.state === "valid" && backend.state === "connected"}
          workspace={workspace}
          isDraggingFile={isDraggingFile}
          selectedFile={selectedFile}
          profiles={profiles}
          selectedProfile={selectedProfile}
          sourceResult={localIngestion.current?.file === selectedFile ? localIngestion.current.result : null}
          sftImportResult={sftImportResult}
          urlDraft={urlDraft}
          urlInspection={urlInspection}
          urlProfiles={urlProfiles}
          selectedUrlProfile={selectedUrlProfile}
          jobs={jobs}
          busy={busy}
          onChooseWorkspace={() => void chooseWorkspace("open")}
          onInitializeWorkspace={() => void initializeWorkspace()}
          onChooseSource={() => void chooseSource()}
          onImportSftPairs={() => void importSftPairs()}
          onSelectProfile={setSelectedProfile}
          onImportAndStart={() => void importAndStart()}
          onUrlChange={changeUrl}
          onInspectUrl={() => void inspectUrl()}
          onSelectUrlProfile={setSelectedUrlProfile}
          onImportUrlAndStart={() => void importUrlAndStart()}
          onRefreshJobs={() => void runAction(async () => { await refreshWorkspace(); })}
          onChangeJob={(jobId, op) => void changeJob(jobId, op)}
        />
      );
    }
    if (targetRouteId === "local-ai") {
      return <LocalAiPage onBrowse={() => navigateTo("studio", "tab=models")} />;
    }
    if (targetRouteId === "studio") {
      return (
        <ModelStudioPage
          ready={workspace.state === "valid" && backend.state === "connected"}
          workspace={workspace}
          backend={backend}
          vramSession={vramSession}
          uiMode={uiMode}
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
          onOpenStudio={(target) => {
            const params = new URLSearchParams();
            params.set("objective", target.objective);
            if (target.manifestArtifactId) params.set("dataset", target.manifestArtifactId);
            if (target.preferenceSource) params.set("preference_source", target.preferenceSource);
            if (target.pairTraitFilter) params.set("trait", target.pairTraitFilter);
            setSftImportNonce((n) => n + 1);
            navigateTo("studio", params.toString());
          }}
        />
      );
    }
    if (targetRouteId === "research") {
      const ready = workspace.state === "valid" && backend.state === "connected";
      return (
        <ResearchLabPage
          key={ready ? workspace.workspaceId : "demo"}
          ready={ready}
          isDraggingFile={isDraggingFile && active === "research"}
          pendingResearchDrop={pendingResearchDrop}
          onResearchDropHandled={() => setPendingResearchDrop(current => current === pendingResearchDrop ? null : current)}
        />
      );
    }
    if (targetRouteId === "impact") {
      return (
        <div className="impact-route-wrap">
          {workspace.state === "valid" && backend.state === "connected" ? <ForgeImpactPanel /> : (
            <section className="empty-surface">
              <h2>{t("empty.impact.title")}</h2>
              <p>{t("empty.impact.body")}</p>
              <div className="studio-empty-actions">
                <button type="button" className="primary-action" disabled={backend.state !== "connected"} onClick={() => void chooseWorkspace("open")}>
                  {t("home.openWorkspace")}
                </button>
                {workspace.state === "missing" && (
                  <button type="button" className="secondary-action" onClick={() => void initializeWorkspace()}>{t("home.createWorkspace")}</button>
                )}
              </div>
            </section>
          )}
        </div>
      );
    }
    if (targetRouteId === "settings" || targetRouteId === "diagnostics") {
      return (
        <UnifiedSettingsPage
          activeTab={targetRouteId === "diagnostics" ? "doctor" : settingsTab}
          onTabChange={(nextTab) => {
            setSettingsTab(nextTab);
            if (targetRouteId === "diagnostics") navigateTo("settings");
          }}
          backend={backend}
          workspace={workspace}
          updater={updater}
          pluginInstallation={pluginInstallation}
          ready={workspace.state === "valid" && backend.state === "connected"}
          theme={theme}
          setTheme={setTheme}
          uiMode={uiMode}
          setUiMode={setUiMode}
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
    if (targetRouteId === "models") {
      return (
        <ModelsHubPage
          ready={backend.state === "connected"}
          onSelectModel={() => navigateTo("studio")}
          onOpenLocalAi={() => navigateTo("local-ai")}
        />
      );
    }
    if (targetRouteId === "pro-labs") {
      return <ProLabsPage backend={backend} />;
    }
    return <EmptyPage route={targetRoute} />;
  }

  const activePageTitle = uiMode === "simple"
    ? (active === "studio" ? t("uiMode.navAutoForge") : active === "home" ? t("nav.overview") : t(routeKeys[active].label))
    : t(routeKeys[active].label);

  const engineDotClass = backend.state === "connected" ? "is-ok" : backend.state === "starting" ? "is-warn" : "";
  const engineLabel = backend.state === "connected"
    ? (language === "vi" ? "Sẵn sàng" : "Ready")
    : backend.state === "starting"
      ? (language === "vi" ? "Đang nối…" : "Connecting…")
      : (language === "vi" ? "Ngoại tuyến" : "Offline");

  return (
    <div className={`df3-shell${isResizing ? " is-resizing" : ""}`}>
      <aside className={`df3-sidebar${sidebarCollapsed ? " is-collapsed" : ""}`} aria-label={t("app.localWorkspace")}>
        <a className="df3-brand-wrap" href={link("home")} aria-label={t("nav.overview")}>
          <span className="df3-anvil" aria-hidden="true"><Icon name="brand" size={18} /></span>
          {!sidebarCollapsed && <span className="df3-wordmark">DATAFORGE</span>}
        </a>

        {!sidebarCollapsed && (
          <div className="df3-search-wrap">
            <button
              type="button"
              className="df3-search-btn"
              aria-label={t("shell.quickSearch")}
              title="⌘K"
              onClick={() => setPaletteOpen(true)}
            >
              <span className="df3-search-left">
                <Icon name="search" size={14} />
                <span>{t("shell.quickSearch")}</span>
              </span>
              <kbd>⌘K</kbd>
            </button>
          </div>
        )}

        <nav className="df3-nav" aria-label={t("app.mainNavigation")}>
          <a
            className={`df3-nav-item${active === "home" ? " is-active" : ""}`}
            href={link("home")}
            title={t("nav.overview")}
            aria-current={active === "home" ? "page" : undefined}
          >
            <Icon name="home" size={16} />
            {!sidebarCollapsed && <span>{t("nav.overview")}</span>}
          </a>

          <div className="df3-nav-group">
            {!sidebarCollapsed && (
              <button
                type="button"
                className="df3-nav-group-toggle"
                aria-expanded={trainingGroupOpen}
                onClick={() => setTrainingGroupOpen((v) => !v)}
              >
                <span className="df3-nav-group-label">
                  <Icon name="spark" size={16} />
                  <span>{t("group.trainingEdit")}</span>
                </span>
                <span className={`df3-nav-chevron${trainingGroupOpen ? " is-open" : ""}`} aria-hidden="true">
                  <Icon name="chevron" size={13} />
                </span>
              </button>
            )}

            {(trainingGroupOpen || sidebarCollapsed) && (
              <div className={sidebarCollapsed ? "" : "df3-nav-group-items"}>
                <a
                  className={`df3-nav-item${active === "studio" ? " is-active" : ""}`}
                  href={link("studio")}
                  title={uiMode === "simple" ? t("nav.autoForge") : t("nav.studio")}
                  aria-current={active === "studio" ? "page" : undefined}
                >
                  <Icon name="spark" size={15} />
                  {!sidebarCollapsed && <span>{uiMode === "simple" ? t("nav.autoForge") : t("nav.studio")}</span>}
                </a>
                <a
                  className={`df3-nav-item${active === "models" ? " is-active" : ""}`}
                  href={link("models")}
                  title={t("nav.modelHub")}
                  aria-current={active === "models" ? "page" : undefined}
                >
                  <Icon name="search" size={15} />
                  {!sidebarCollapsed && <span>{t("nav.modelHub")}</span>}
                </a>
                <a
                  className={`df3-nav-item${active === "eval" ? " is-active" : ""}`}
                  href={link("eval")}
                  title={t("nav.eval")}
                  aria-current={active === "eval" ? "page" : undefined}
                >
                  <Icon name="diagnostics" size={15} />
                  {!sidebarCollapsed && <span>{t("nav.eval")}</span>}
                </a>
                {uiMode === "pro" && (
                  <>
                    <a
                      className={`df3-nav-item${active === "data" ? " is-active" : ""}`}
                      href={link("data")}
                      title={t("nav.dataHub")}
                      aria-current={active === "data" ? "page" : undefined}
                    >
                      <Icon name="datasets" size={15} />
                      {!sidebarCollapsed && <span>{t("nav.dataHub")}</span>}
                    </a>
                    <a
                      className={`df3-nav-item${active === "impact" ? " is-active" : ""}`}
                      href={link("impact")}
                      title={t("nav.impact")}
                      aria-current={active === "impact" ? "page" : undefined}
                    >
                      <Icon name="impact" size={15} />
                      {!sidebarCollapsed && <span>{t("nav.impact")}</span>}
                    </a>
                  </>
                )}
              </div>
            )}
          </div>

          <a
            className={`df3-nav-item${active === "research" ? " is-active" : ""}`}
            href={link("research")}
            title={t("nav.research")}
            aria-current={active === "research" ? "page" : undefined}
          >
            <Icon name="research" size={16} />
            {!sidebarCollapsed && <span>{t("nav.research")}</span>}
          </a>

          {uiMode === "pro" && (
            <a
              className={`df3-nav-item${active === "pro-labs" ? " is-active" : ""}`}
              href={link("pro-labs")}
              title={t("nav.proLabs")}
              aria-current={active === "pro-labs" ? "page" : undefined}
            >
              <Icon name="jobs" size={16} />
              {!sidebarCollapsed && <span>{t("nav.proLabs")}</span>}
            </a>
          )}

          <a
            className={`df3-nav-item${active === "local-ai" ? " is-active" : ""}`}
            href={link("local-ai")}
            title={t("nav.localAi")}
            aria-current={active === "local-ai" ? "page" : undefined}
          >
            <Icon name="chat" size={16} />
            {!sidebarCollapsed && <span>{t("nav.localAi")}</span>}
          </a>

          {!sidebarCollapsed && (
            <div className="df3-projects-section">
              <div className="df3-projects-head">
                <span>{t("shell.projects")}</span>
                <button
                  type="button"
                  className="df3-projects-add"
                  aria-label={language === "vi" ? "Tạo dự án mới" : "New project"}
                  onClick={() => navigateTo("home", "create=1")}
                >
                  <Icon name="plus" size={14} />
                </button>
              </div>
              {[...projectLibrary].sort((a, b) => Number(b.active) - Number(a.active)).slice(0, 5).map((proj) => (
                <button
                  key={proj.id}
                  type="button"
                  className="df3-project-item"
                  aria-current={proj.active ? "true" : undefined}
                  title={proj.displayName}
                  onClick={() => {
                    void openLibraryProject(proj.id);
                  }}
                >
                  <span className="df3-project-dot" aria-hidden="true" />
                  <span>{proj.active ? "✓ " : ""}{proj.displayName}</span>
                </button>
              ))}
              {projectLibrary.length > 5 && (
                <button type="button" className="df3-project-item" onClick={() => navigateTo("home")}>
                  {language === "vi" ? "Tất cả dự án" : "All projects"} ({projectLibrary.length})
                </button>
              )}
            </div>
          )}
        </nav>

        <div className="df3-sidebar-footer">
          <span className="df3-engine-status" title={engineLabel}>
            <span className={`df3-engine-dot ${engineDotClass}`} aria-hidden="true" />
            {!sidebarCollapsed && <span>{engineLabel}</span>}
          </span>
          {!sidebarCollapsed && (
            <div className="df3-footer-actions">
              <button
                type="button"
                className={`df3-icon-btn${active === "settings" || active === "diagnostics" ? " is-active" : ""}`}
                aria-label={t("nav.settings")}
                title={t("nav.settings")}
                onClick={() => {
                  setSettingsTab("general");
                  navigateTo("settings");
                }}
              >
                <Icon name="settings" size={15} />
              </button>
            </div>
          )}
        </div>
      </aside>

      <main className="df3-main">
        <header className="df3-topbar">
          <div className="df3-topbar-left">
            <button
              type="button"
              className="df3-icon-btn"
              aria-label={t("app.toggleSidebar")}
              title="⌘B"
              aria-expanded={!sidebarCollapsed}
              onClick={() => setSidebarCollapsed((prev) => !prev)}
            >
              <Icon name="sidebar" size={16} />
            </button>
            <h1 ref={headingRef} tabIndex={-1} className="df3-topbar-title">{showingOnboarding && onboardingStep !== "welcome" ? t(onboardingStep === "workspace" ? "onboarding.chooseWorkspace" : "onboarding.systemCheck") : activePageTitle}</h1>
          </div>

          <div className="df3-topbar-right">
            <div className="df3-seg-group" role="group" aria-label={t("uiMode.label")}>
              <button
                type="button"
                className={`df3-seg-btn${uiMode === "simple" ? " is-active" : ""}`}
                aria-pressed={uiMode === "simple"}
                onClick={() => setUiMode("simple")}
              >
                {t("uiMode.simple")}
              </button>
              <button
                type="button"
                className={`df3-seg-btn${uiMode === "pro" ? " is-active" : ""}`}
                aria-pressed={uiMode === "pro"}
                onClick={() => setUiMode("pro")}
              >
                {t("uiMode.pro")}
              </button>
            </div>
            <ThemeToggle
              theme={theme}
              onChange={(next) => setTheme(next)}
            />
            <button
              type="button"
              className={`df3-term-btn${panelOpen ? " is-active" : ""}`}
              aria-pressed={panelOpen}
              title="⌘J"
              onClick={() => setPanelOpen((prev) => !prev)}
            >
              <Icon name="panel" size={14} />
              <span>Terminal</span>
              <kbd>⌘J</kbd>
            </button>
          </div>
        </header>

        <div className="df3-workspace">
          {!showingOnboarding && workspaceLoaded && backend.state === "connected" && workspace.state === "not_selected" &&
            ["data", "studio", "eval", "research", "impact"].includes(active) && (
              <div className="project-gate-banner" data-testid="project-gate-banner" role="alert">
                <strong>{t("projectGate.bannerTitle")}</strong> {t("projectGate.bannerBody")}
                <button type="button" className="primary-action" data-testid="project-gate-select-btn"
                  onClick={() => { setOnboardingStep("workspace"); navigateTo("home"); }}>
                  {t("projectGate.bannerAction")}
                </button>
              </div>
            )}
          <PaneErrorBoundary
            key={`${workspace.workspaceId}:${workspace.state}:${active}`}
            scope="pane"
            resetKey={`${active}:${workspace.state}:${workspace.workspaceId ?? ""}`}
            onReturnHome={() => navigateTo("home")}
          >
            <Suspense fallback={<div className="pane-loading" role="status" aria-live="polite">{t("resilience.loadingView")}</div>}>
              {renderRouteBody(active)}
            </Suspense>
          </PaneErrorBoundary>
        </div>

        <BottomPanel
          key={`${workspace.workspaceId}:${workspace.state}`}
          open={panelOpen}
          activeTab={panelTab}
          projectId={researchProject}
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

        <footer className="df3-statusbar statusbar" role="contentinfo" aria-label={language === "vi" ? "Thanh trạng thái" : "Status bar"}>
          <div className="statusbar-left">
            <div className="statusbar-workspace-wrap" ref={recentMenuRef}>
              <button
                type="button"
                className={`statusbar-workspace${workspace.state === "valid" ? " is-valid" : workspace.state === "invalid" || workspace.state === "version_mismatch" ? " is-attention" : ""}`}
                aria-label={t("statusbar.switchWorkspace")} data-testid="workspace-folder-btn"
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
                      disabled={backend.state !== "connected"}
                      onClick={() => void switchRecentWorkspace(item.id)}
                    >
                      <span>
                        {item.displayName}
                        {item.disambiguator ? ` · ${item.disambiguator}` : ""}
                      </span>
                      {item.active && <span aria-hidden="true">✓</span>}
                    </button>
                  ))}
                  <div className="statusbar-recent-divider" aria-hidden="true" />
                  <button
                    type="button"
                    role="menuitem"
                    className="statusbar-recent-item"
                    disabled={backend.state !== "connected"}
                    onClick={() => void chooseWorkspace("open")}
                  >
                    <span>{t("statusbar.openOtherWorkspace")}</span>
                  </button>
                </div>
              )}
            </div>
            <span role="status" className={`statusbar-engine statusbar-engine-${backend.state}`} title={engineLabel}>
              <span className="statusbar-dot" aria-hidden="true" />
              <span>DataForge Engine · {engineLabel}</span>
            </span>
            {vramSession && (
              <span className="statusbar-item" title={vramSession.id}>
                VRAM · {vramSession.objective ? (language === "vi" ? "Tự động" : "Auto") : "Legacy"}
              </span>
            )}
            {liveIpcInfo?.active && (
              <button
                type="button"
                className="statusbar-item"
                title="Live IPC · Auto-follow"
                onClick={() => {
                  const next = !agentAutoFollow;
                  agentAutoFollowRef.current = next;
                  setAgentAutoFollow(next);
                  if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
                    void desktopIpc.liveSetAutoFollow(next).catch(() => undefined);
                  }
                }}
              >
                IPC :{liveIpcInfo.port} · {agentAutoFollow ? "Follow ON" : "Follow OFF"}
              </button>
            )}
          </div>
          <div className="statusbar-right">
            {jobs.filter((j) => {
              const st = String(j.state || "").toUpperCase();
              return st === "RUNNING" || st === "QUEUED";
            }).length > 0 && (
              <button
                type="button"
                className="statusbar-panel-toggle active"
                onClick={() => {
                  setPanelTab("jobs");
                  setPanelOpen(true);
                }}
              >
                <span>{language === "vi" ? "Tác vụ" : "Jobs"}</span>
                <span className="statusbar-job-badge">
                  {jobs.filter((j) => {
                    const st = String(j.state || "").toUpperCase();
                    return st === "RUNNING" || st === "QUEUED";
                  }).length}
                </span>
              </button>
            )}
            <button
              type="button"
              className={`statusbar-panel-toggle${panelOpen && panelTab === "output" ? " active" : ""}`}
              onClick={() => {
                if (panelOpen && panelTab === "output") setPanelOpen(false);
                else { setPanelTab("output"); setPanelOpen(true); }
              }}
            >
              Output
            </button>
            <button
              type="button"
              className={`statusbar-panel-toggle${panelOpen && panelTab === "terminal" ? " active" : ""}`}
              onClick={() => {
                if (panelOpen && panelTab === "terminal") setPanelOpen(false);
                else { setPanelTab("terminal"); setPanelOpen(true); }
              }}
            >
              Terminal
            </button>
            <button
              type="button"
              className={`statusbar-panel-toggle${panelOpen && panelTab === "agent" ? " active" : ""}`}
              onClick={() => {
                if (panelOpen && panelTab === "agent") setPanelOpen(false);
                else { setPanelTab("agent"); setPanelOpen(true); }
              }}
            >
              Agent CLI
            </button>
            <button
              type="button"
              className="statusbar-version-btn" aria-label={t("statusbar.checkUpdatesAria")}
              title={t("palette.checkUpdates")}
              onClick={() => {
                setUpdateModalOpen(true);
                if (updater.updatePhase === "idle") void updater.checkUpdates();
              }}
            >
              <span className="statusbar-version">v{backendVersion || "1.5.1"}</span>
              {updater.updateInfo?.updateAvailable && (
                <span className="statusbar-update-tag">
                  {language === "vi" ? "Có bản mới" : "Update"}
                </span>
              )}
            </button>
          </div>
        </footer>

      </main>

      {updateModalOpen && <UpdateModal updater={updater} backendVersion={backendVersion} onClose={() => setUpdateModalOpen(false)} />}
      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        commands={paletteCommands}
      />
      <ToastViewport />
      {isDraggingFile && active !== "research" && (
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
