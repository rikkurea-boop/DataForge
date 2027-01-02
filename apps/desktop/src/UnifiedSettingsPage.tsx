import { useCallback, useEffect, useMemo, useState, type ReactElement } from "react";
import {
  desktopIpc,
  type BackendStatus,
  type CliInstallStatus,
  type DiagnosticDoctorResult,
  type DiagnosticReportResult,
  type DiagnosticsMicTestResult,
  type DiagnosticsPreflightResult,
  type LiveIpcStatus,
  type McpSetupStatus,
  type ModelStoreConfig,
  type Paper2ExecAgentEngine,
  type StudioColabSpec,
  type StudioHfStatus,
  type StudioKaggleAcceleratorSpec,
  type StudioKaggleProbeResult,
  type StudioLocalProbeResult,
  type StudioOverview,
  type StudioSshHostKeyPolicy,
  type StudioSshProbeResult,
  type WorkspaceResult,
} from "./desktopIpc";
import { ThemeToggle } from "./components/ThemeToggle";
import { PluginManagerSection, usePluginInstallation } from "./shell/SettingsAndPlugins";
import { useAppUpdater } from "./shell/useAppUpdater";
import { type Theme, workspaceStateLabel } from "./shell/ShellShared";
import { useI18n } from "./i18n";
import { pushToast } from "./workbenchBus";

export type SettingsTabId = "general" | "compute" | "integrations" | "plugins" | "doctor";
type ComputeProviderId = "local" | "colab" | "kaggle" | "ssh";

const FALLBACK_COLAB_SPECS: Array<{ id: string; label: string }> = [
  { id: "gpu_t4", label: "NVIDIA T4 (16 GB VRAM)" },
  { id: "gpu_l4", label: "NVIDIA L4 (24 GB VRAM)" },
  { id: "gpu_a100", label: "NVIDIA A100 (40 / 80 GB VRAM)" },
  { id: "cpu", label: "CPU tiêu chuẩn" },
];

const KAGGLE_SPEC_OPTIONS: Array<{ id: StudioKaggleAcceleratorSpec; label: string }> = [
  { id: "gpu_t4_x2", label: "NVIDIA T4 x2 (32 GB VRAM)" },
  { id: "gpu_p100", label: "NVIDIA P100 (16 GB VRAM)" },
];

/* ── Inline Lucide-style icons (zero external dependency) ── */
function IconSliders() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <line x1="4" y1="21" x2="4" y2="14" />
      <line x1="4" y1="10" x2="4" y2="3" />
      <line x1="12" y1="21" x2="12" y2="12" />
      <line x1="12" y1="8" x2="12" y2="3" />
      <line x1="20" y1="21" x2="20" y2="16" />
      <line x1="20" y1="12" x2="20" y2="3" />
      <line x1="2" y1="14" x2="6" y2="14" />
      <line x1="10" y1="8" x2="14" y2="8" />
      <line x1="18" y1="16" x2="22" y2="16" />
    </svg>
  );
}

function IconCpu() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect x="4" y="4" width="16" height="16" rx="2" />
      <rect x="9" y="9" width="6" height="6" />
      <path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3" />
    </svg>
  );
}

function IconPlug() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M12 22v-5" />
      <path d="M9 8V2" />
      <path d="M15 8V2" />
      <path d="M18 8v5a4 4 0 0 1-4 4h-4a4 4 0 0 1-4-4V8Z" />
    </svg>
  );
}

function IconPuzzle() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M19.439 7.85c-.049.322.059.648.289.878l1.568 1.568c.47.47.706 1.087.706 1.704s-.235 1.233-.706 1.704l-1.611 1.611a.98.98 0 0 1-.837.276c-.47-.07-.802-.48-.968-.925a2.501 2.501 0 1 0-3.214 3.214c.446.166.855.497.925.968a.979.979 0 0 1-.276.837l-1.61 1.61a2.404 2.404 0 0 1-1.705.707 2.402 2.402 0 0 1-1.704-.706l-1.568-1.568a1.026 1.026 0 0 0-.877-.29c-.493.074-.84.504-1.02.968a2.5 2.5 0 1 1-3.237-3.237c.464-.18.894-.527.967-1.02a1.026 1.026 0 0 0-.289-.877l-1.568-1.568A2.402 2.402 0 0 1 1.998 12c0-.617.236-1.234.706-1.704L4.23 8.77c.24-.24.581-.353.917-.303.515.077.877.528 1.073 1.01a2.5 2.5 0 1 0 3.259-3.259c-.482-.196-.933-.558-1.01-1.073-.05-.336.062-.676.303-.917l1.525-1.525A2.402 2.402 0 0 1 12 1.998c.617 0 1.234.236 1.704.706l1.568 1.568c.23.23.556.338.877.29.493-.074.84-.504 1.02-.968a2.5 2.5 0 1 1 3.237 3.237c-.464.18-.894.527-.967 1.02Z" />
    </svg>
  );
}

function IconActivity() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
    </svg>
  );
}

function IconLaptop() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect x="3" y="4" width="18" height="12" rx="2" />
      <line x1="2" y1="20" x2="22" y2="20" />
    </svg>
  );
}

function IconCloud() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z" />
    </svg>
  );
}

function IconFlame() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5Z" />
    </svg>
  );
}

function IconTerminal() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <polyline points="4 17 10 11 4 5" />
      <line x1="12" y1="19" x2="20" y2="19" />
    </svg>
  );
}

const SETTINGS_TABS: Array<{ id: SettingsTabId; label: string; icon: () => ReactElement }> = [
  { id: "general", label: "Chung & Giao diện", icon: IconSliders },
  { id: "compute", label: "Phần cứng & Cloud GPU", icon: IconCpu },
  { id: "integrations", label: "HF · MCP · Agent CLI", icon: IconPlug },
  { id: "plugins", label: "Plugin & Mở rộng", icon: IconPuzzle },
  { id: "doctor", label: "Kiểm tra môi trường", icon: IconActivity },
];

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function copyToClipboard(text: string, label: string) {
  try {
    await navigator.clipboard.writeText(text);
    pushToast({ kind: "success", title: `Đã sao chép ${label}` });
  } catch {
    pushToast({ kind: "error", title: `Không thể sao chép ${label}` });
  }
}

export function UnifiedSettingsPage({
  activeTab,
  onTabChange,
  backend,
  workspace,
  updater,
  pluginInstallation,
  ready,
  theme,
  setTheme,
  uiMode,
  setUiMode,
  language,
  setLanguage,
  liveIpcInfo,
  agentAutoFollow,
  onToggleAutoFollow,
}: {
  activeTab: SettingsTabId;
  onTabChange: (tab: SettingsTabId) => void;
  backend: BackendStatus;
  workspace: WorkspaceResult;
  updater?: ReturnType<typeof useAppUpdater>;
  pluginInstallation: ReturnType<typeof usePluginInstallation>;
  ready: boolean;
  theme: Theme;
  setTheme: (value: Theme) => void;
  uiMode: "simple" | "pro";
  setUiMode: (next: "simple" | "pro") => void;
  language: "en" | "vi";
  setLanguage: (value: "en" | "vi") => void;
  liveIpcInfo: LiveIpcStatus | null;
  agentAutoFollow: boolean;
  onToggleAutoFollow: (next: boolean) => void;
}) {
  const { t } = useI18n();
  const localUpdater = useAppUpdater({ pushToast, t });
  const { updatePhase, updateInfo, installedVersion, handleUpdateAction } = updater ?? localUpdater;

  /* ── Shared summary / preflight state ── */
  const [preflight, setPreflight] = useState<DiagnosticsPreflightResult | null>(null);
  const [overview, setOverview] = useState<StudioOverview | null>(null);
  const [hfStatus, setHfStatus] = useState<StudioHfStatus | null>(null);

  /* ── Tab 1: Model storage ── */
  const [modelStore, setModelStore] = useState<ModelStoreConfig | null>(null);
  const [modelDirDraft, setModelDirDraft] = useState("");
  const [modelStoreBusy, setModelStoreBusy] = useState(false);

  /* ── Tab 2: Compute state ── */
  const [computeProvider, setComputeProvider] = useState<ComputeProviderId>("local");
  const [computeBusy, setComputeBusy] = useState(false);
  const [computeError, setComputeError] = useState<string | null>(null);
  const [computeNotice, setComputeNotice] = useState<string | null>(null);

  // Local probe
  const [localProbe, setLocalProbe] = useState<StudioLocalProbeResult | null>(null);
  const [localProbeBusy, setLocalProbeBusy] = useState(false);

  // Colab
  const [colabSpecs, setColabSpecs] = useState<StudioColabSpec[]>([]);
  const [colabConnecting, setColabConnecting] = useState(false);
  const [colabDisconnecting, setColabDisconnecting] = useState(false);
  const [clientId, setClientId] = useState("");
  const [defaultSpec, setDefaultSpec] = useState("gpu_t4");
  const [idleTimeoutMinutes, setIdleTimeoutMinutes] = useState(30);
  const [allowGpuFallback, setAllowGpuFallback] = useState(true);
  const [fallbackOrderText, setFallbackOrderText] = useState("gpu_a100, gpu_l4, gpu_t4");

  // Kaggle
  const [kaggleUsername, setKaggleUsername] = useState("");
  const [kaggleSpec, setKaggleSpec] = useState<StudioKaggleAcceleratorSpec>("gpu_t4_x2");
  const [kaggleDatasetSlug, setKaggleDatasetSlug] = useState("dataforge-bundle");
  const [kaggleKernelSlug, setKaggleKernelSlug] = useState("dataforge-runner");
  const [kaggleMaxWallClock, setKaggleMaxWallClock] = useState("28800");
  const [kaggleEnableInternet, setKaggleEnableInternet] = useState(true);
  const [kaggleSecretInput, setKaggleSecretInput] = useState("");
  const [kaggleProbe, setKaggleProbe] = useState<StudioKaggleProbeResult | null>(null);
  const [kaggleProbing, setKaggleProbing] = useState(false);

  // SSH
  const [sshHostId, setSshHostId] = useState("default");
  const [sshHostname, setSshHostname] = useState("");
  const [sshPort, setSshPort] = useState("22");
  const [sshUsername, setSshUsername] = useState("");
  const [sshWorkDir, setSshWorkDir] = useState("~/dataforge");
  const [sshPython, setSshPython] = useState("python3");
  const [sshHostKeyPolicy, setSshHostKeyPolicy] = useState<StudioSshHostKeyPolicy>("accept_new");
  const [sshKnownHosts, setSshKnownHosts] = useState("");
  const [sshPrivateKey, setSshPrivateKey] = useState("");
  const [sshProbe, setSshProbe] = useState<StudioSshProbeResult | null>(null);
  const [sshProbing, setSshProbing] = useState(false);

  /* ── Tab 3: Integrations (HF, MCP, CLI, Agent engines) ── */
  const [hfTokenInput, setHfTokenInput] = useState("");
  const [hfBusy, setHfBusy] = useState(false);
  const [mcpStatus, setMcpStatus] = useState<McpSetupStatus | null>(null);
  const [mcpBusy, setMcpBusy] = useState(false);
  const [cliStatus, setCliStatus] = useState<CliInstallStatus | null>(null);
  const [cliBusy, setCliBusy] = useState(false);
  const [agentEngines, setAgentEngines] = useState<Paper2ExecAgentEngine[]>([]);
  const [installingEngine, setInstallingEngine] = useState<string | null>(null);

  /* ── Tab 5: Doctor ── */
  const [doctorBusy, setDoctorBusy] = useState(false);
  const [doctorResult, setDoctorResult] = useState<DiagnosticDoctorResult | null>(null);
  const [micTest, setMicTest] = useState<DiagnosticsMicTestResult | null>(null);
  const [micBusy, setMicBusy] = useState(false);
  const [fixingBusy, setFixingBusy] = useState(false);
  const [verifyKind, setVerifyKind] = useState<"run" | "artifact">("run");
  const [verifyId, setVerifyId] = useState("");
  const [verifyBusy, setVerifyBusy] = useState(false);
  const [verifyReport, setVerifyReport] = useState<DiagnosticReportResult | null>(null);

  /* ── Loaders ── */
  const loadSummary = useCallback(async () => {
    if (!ready) return;
    await Promise.allSettled([
      desktopIpc.diagnosticsPreflight().then(setPreflight),
      desktopIpc.studioHfStatus(false).then(setHfStatus),
      desktopIpc.studioOverview().then((next) => {
        setOverview(next);
        if (next.colab.client_id) setClientId((prev) => prev || next.colab.client_id);
        if (next.colab.default_spec) setDefaultSpec(next.colab.default_spec);
        if (typeof next.colab.idle_timeout_minutes === "number") setIdleTimeoutMinutes(next.colab.idle_timeout_minutes);
        if (typeof next.colab.allow_gpu_fallback === "boolean") setAllowGpuFallback(next.colab.allow_gpu_fallback);
        if (next.colab.colab_gpu_fallback_order?.length) {
          setFallbackOrderText(next.colab.colab_gpu_fallback_order.join(", "));
        }
        if (next.colab.kaggle) {
          if (next.colab.kaggle.username) setKaggleUsername((prev) => prev || next.colab.kaggle!.username);
          if (next.colab.kaggle.default_spec) setKaggleSpec(next.colab.kaggle.default_spec);
          if (next.colab.kaggle.dataset_slug) setKaggleDatasetSlug(next.colab.kaggle.dataset_slug);
          if (next.colab.kaggle.kernel_slug) setKaggleKernelSlug(next.colab.kaggle.kernel_slug);
          if (typeof next.colab.kaggle.max_wall_clock_seconds === "number") {
            setKaggleMaxWallClock(String(next.colab.kaggle.max_wall_clock_seconds));
          }
          if (typeof next.colab.kaggle.enable_internet === "boolean") {
            setKaggleEnableInternet(next.colab.kaggle.enable_internet);
          }
        }
        if (next.colab.ssh_host) {
          const h = next.colab.ssh_host;
          if (h.host_id) setSshHostId(h.host_id);
          if (h.hostname) setSshHostname((prev) => prev || h.hostname);
          if (h.port) setSshPort(String(h.port));
          if (h.username) setSshUsername((prev) => prev || h.username);
          if (h.remote_work_dir) setSshWorkDir(h.remote_work_dir);
          if (h.remote_python) setSshPython(h.remote_python);
          if (h.host_key_policy) setSshHostKeyPolicy(h.host_key_policy);
          if (h.known_hosts_path) setSshKnownHosts(h.known_hosts_path);
        }
      }),
      desktopIpc.modelStoreGetConfig().then((cfg) => {
        setModelStore(cfg);
        setModelDirDraft(cfg.configured_directory ?? cfg.directory ?? "");
      }),
      desktopIpc.mcpSetupStatus().then(setMcpStatus),
      desktopIpc.researchAgentEngines().then((res) => setAgentEngines(res.engines ?? [])),
      typeof window !== "undefined" && "__TAURI_INTERNALS__" in window
        ? desktopIpc.cliInstallStatus().then(setCliStatus)
        : Promise.resolve(),
    ]);
  }, [ready]);

  const loadLocalHardware = useCallback(async () => {
    if (!ready) return;
    setLocalProbeBusy(true);
    try {
      setLocalProbe(await desktopIpc.studioLocalProbe());
    } catch {
      // Optional on startup
    } finally {
      setLocalProbeBusy(false);
    }
  }, [ready]);

  const loadColabSpecs = useCallback(async () => {
    if (!ready) return;
    try {
      const res = await desktopIpc.studioColabSpecs();
      setColabSpecs(res.specs ?? []);
    } catch {
      // Fallback to static spec options
    }
  }, [ready]);

  useEffect(() => {
    void loadSummary();
  }, [loadSummary]);

  useEffect(() => {
    if (activeTab === "compute" && ready) {
      if (!localProbe) void loadLocalHardware();
      if (colabSpecs.length === 0) void loadColabSpecs();
    }
  }, [activeTab, ready, localProbe, colabSpecs.length, loadLocalHardware, loadColabSpecs]);

  /* ── Computed Environment Readiness (8 real checks) ── */
  const colabConnected = Boolean(overview?.colab?.connected);
  const kaggleReady = Boolean(overview?.colab?.kaggle?.has_credentials || overview?.colab?.kaggle?.configured);
  const sshReady = Boolean(overview?.colab?.ssh?.configured || sshHostname.trim());
  const hfAuthenticated = Boolean(hfStatus?.authenticated);

  const backendStateText = useMemo(() => {
    const isVi = language === "vi";
    if (backend.state === "connected") return isVi ? "Đã kết nối" : "Connected";
    if (backend.state === "starting") return isVi ? "Đang khởi động" : "Starting";
    if (backend.state === "unavailable") return isVi ? "Ngoại tuyến" : "Offline";
    return isVi ? "Lỗi kết nối" : "Connection error";
  }, [backend.state, language]);

  const envChecks = useMemo(() => {
    const mcpCount = preflight?.mcp_tools_count ?? 0;
    const micOk = Boolean(micTest ? micTest.input_available : preflight?.mic_input_available);
    return [
      {
        id: "python",
        label: "Python Core Engine",
        detail: backend.state === "connected" ? "Backend đang chạy ổn định" : `Trạng thái: ${backendStateText}`,
        ok: Boolean(preflight?.python_core_ok ?? backend.state === "connected"),
      },
      {
        id: "pty",
        label: "Terminal PTY & WebGL",
        detail: preflight?.pty_available ? "Sẵn sàng chạy Agent CLI trực tiếp" : "Chưa phát hiện PTY khả dụng",
        ok: Boolean(preflight?.pty_available),
      },
      {
        id: "sandbox",
        label: "OS Sandbox / Offline Guard",
        detail: preflight?.sandbox_offline ? "Cô lập an toàn đang hoạt động" : "Chế độ thực thi trực tiếp",
        ok: Boolean(preflight?.sandbox_offline ?? preflight?.workspace_configured),
      },
      {
        id: "mcp",
        label: "MCP Server & AI Tools",
        detail: mcpCount > 0 ? `${mcpCount} công cụ MCP sẵn sàng` : "Chưa phát hiện công cụ MCP",
        ok: mcpCount > 0 || Boolean(mcpStatus?.executableAvailable),
      },
      {
        id: "mic",
        label: "Micro & Voice STT",
        detail: micTest?.message || (micOk ? "Đã phát hiện thiết bị thu âm" : "Chưa cấp quyền hoặc chưa có micro"),
        ok: micOk,
        hasMicAction: true,
      },
      {
        id: "cloud_gpu",
        label: "Cloud GPU (Colab / Kaggle)",
        detail: colabConnected
          ? "Google Colab đã kết nối"
          : kaggleReady
            ? "Kaggle GPU đã cấu hình"
            : "Chưa kết nối Colab hoặc Kaggle",
        ok: colabConnected || kaggleReady,
      },
      {
        id: "ssh",
        label: "SSH Remote GPU",
        detail: sshReady ? (overview?.colab?.ssh?.target || sshHostname || "Đã cấu hình") : "Chưa cấu hình máy chủ từ xa",
        ok: sshReady,
      },
      {
        id: "hf",
        label: "Hugging Face Hub",
        detail: hfAuthenticated ? `Đã xác thực (@${hfStatus?.username || "token"})` : "Chưa nhập HF Access Token",
        ok: hfAuthenticated,
      },
    ];
  }, [backend.state, backendStateText, colabConnected, hfAuthenticated, hfStatus?.username, kaggleReady, mcpStatus?.executableAvailable, micTest, overview?.colab?.ssh?.target, preflight, sshHostname, sshReady]);

  const readyCount = envChecks.filter((c) => c.ok).length;
  const totalCount = envChecks.length;
  const readyPct = Math.round((readyCount / totalCount) * 100);

  /* ── Handlers: General ── */
  async function handleSaveModelDir(resetToDefault = false) {
    setModelStoreBusy(true);
    try {
      const next = await desktopIpc.modelStoreSetDir(resetToDefault ? null : modelDirDraft.trim() || null);
      setModelStore(next);
      setModelDirDraft(next.configured_directory ?? next.directory ?? "");
      pushToast({
        kind: "success",
        title: resetToDefault ? "Đã khôi phục thư mục lưu model mặc định" : "Đã lưu thư mục lưu trữ model",
      });
    } catch (error) {
      pushToast({ kind: "error", title: "Không thể cập nhật thư mục model", detail: errorMessage(error) });
    } finally {
      setModelStoreBusy(false);
    }
  }

  /* ── Handlers: Compute ── */
  async function handleColabLogin() {
    setColabConnecting(true);
    setComputeError(null);
    setComputeNotice(null);
    try {
      await desktopIpc.studioColabLogin(clientId.trim(), false);
      await loadSummary();
      await loadColabSpecs();
      setComputeNotice("Đã kết nối tài khoản Google Colab.");
      pushToast({ kind: "success", title: "Đã kết nối Google Colab" });
    } catch (error) {
      setComputeError(errorMessage(error));
    } finally {
      setColabConnecting(false);
    }
  }

  async function handleColabSave() {
    setComputeBusy(true);
    setComputeError(null);
    setComputeNotice(null);
    try {
      const order = fallbackOrderText
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      await desktopIpc.studioColabConfigure(
        clientId.trim(),
        defaultSpec,
        "colab_api",
        allowGpuFallback,
        undefined,
        undefined,
        Math.max(5, Number(idleTimeoutMinutes) || 30),
        order.length > 0 ? order : undefined,
      );
      await loadSummary();
      setComputeNotice("Đã lưu cấu hình Google Colab.");
      pushToast({ kind: "success", title: "Đã lưu cấu hình Google Colab" });
    } catch (error) {
      setComputeError(errorMessage(error));
    } finally {
      setComputeBusy(false);
    }
  }

  async function handleColabDisconnect() {
    setColabDisconnecting(true);
    setComputeError(null);
    try {
      await desktopIpc.studioColabDisconnect(true);
      await loadSummary();
      setComputeNotice("Đã ngắt runtime Google Colab.");
      pushToast({ kind: "info", title: "Đã ngắt runtime Google Colab" });
    } catch (error) {
      setComputeError(errorMessage(error));
    } finally {
      setColabDisconnecting(false);
    }
  }

  async function handleKaggleSave() {
    setComputeBusy(true);
    setComputeError(null);
    setComputeNotice(null);
    try {
      const next = await desktopIpc.studioKaggleConfigure({
        username: kaggleUsername.trim(),
        defaultSpec: kaggleSpec,
        datasetSlug: kaggleDatasetSlug.trim() || "dataforge-bundle",
        kernelSlug: kaggleKernelSlug.trim() || "dataforge-runner",
        enableInternet: kaggleEnableInternet,
        maxWallClockSeconds: Math.max(600, Number(kaggleMaxWallClock) || 28800),
        setAsDefaultMode: false,
      });
      setOverview((prev) => (prev ? { ...prev, colab: next } : prev));
      setComputeNotice("Đã lưu cấu hình Kaggle GPU.");
      pushToast({ kind: "success", title: "Đã lưu cấu hình Kaggle GPU" });
    } catch (error) {
      setComputeError(errorMessage(error));
    } finally {
      setComputeBusy(false);
    }
  }

  async function handleKaggleSecret(action: "set" | "delete") {
    setComputeBusy(true);
    setComputeError(null);
    try {
      if (action === "set") {
        if (!kaggleSecretInput.trim()) {
          setComputeError("Vui lòng nhập Kaggle API key hoặc nội dung kaggle.json.");
          return;
        }
        await desktopIpc.secretsSet("kaggle_credentials", kaggleSecretInput.trim());
        setKaggleSecretInput("");
        setComputeNotice("Đã lưu khóa Kaggle vào Keychain an toàn.");
        pushToast({ kind: "success", title: "Đã lưu Kaggle API Key" });
      } else {
        await desktopIpc.secretsDelete("kaggle_credentials");
        setComputeNotice("Đã xóa khóa Kaggle.");
        pushToast({ kind: "info", title: "Đã xóa Kaggle API Key" });
      }
      await loadSummary();
    } catch (error) {
      setComputeError(errorMessage(error));
    } finally {
      setComputeBusy(false);
    }
  }

  async function handleKaggleProbe() {
    setKaggleProbing(true);
    setComputeError(null);
    try {
      const res = await desktopIpc.studioKaggleProbe();
      setKaggleProbe(res);
      setComputeNotice(res.ready ? "Kết nối Kaggle GPU sẵn sàng." : res.warning || "Kaggle chưa sẵn sàng.");
    } catch (error) {
      setComputeError(errorMessage(error));
    } finally {
      setKaggleProbing(false);
    }
  }

  async function handleSshSave() {
    setComputeBusy(true);
    setComputeError(null);
    setComputeNotice(null);
    try {
      await desktopIpc.studioSshConfigure({
        hostId: sshHostId.trim() || "default",
        hostname: sshHostname.trim(),
        port: Number(sshPort) || 22,
        username: sshUsername.trim(),
        remoteWorkDir: sshWorkDir.trim() || "~/dataforge",
        remotePython: sshPython.trim() || "python3",
        hostKeyPolicy: sshHostKeyPolicy,
        knownHostsPath: sshKnownHosts.trim() || undefined,
      });
      await loadSummary();
      setComputeNotice("Đã lưu cấu hình SSH Remote GPU.");
      pushToast({ kind: "success", title: "Đã lưu cấu hình SSH" });
    } catch (error) {
      setComputeError(errorMessage(error));
    } finally {
      setComputeBusy(false);
    }
  }

  async function handleSshSecret(action: "set" | "delete") {
    const slot = `ssh_key:${sshHostId.trim() || "default"}`;
    setComputeBusy(true);
    setComputeError(null);
    try {
      if (action === "set") {
        if (!sshPrivateKey.trim()) {
          setComputeError("Vui lòng dán nội dung SSH Private Key trước khi lưu.");
          return;
        }
        await desktopIpc.secretsSet(slot, sshPrivateKey.trim());
        setSshPrivateKey("");
        setComputeNotice("Đã lưu SSH Private Key vào Keychain an toàn.");
        pushToast({ kind: "success", title: "Đã lưu SSH Private Key" });
      } else {
        await desktopIpc.secretsDelete(slot);
        setComputeNotice("Đã xóa SSH Private Key.");
        pushToast({ kind: "info", title: "Đã xóa SSH Private Key" });
      }
      await loadSummary();
    } catch (error) {
      setComputeError(errorMessage(error));
    } finally {
      setComputeBusy(false);
    }
  }

  async function handleSshProbe() {
    setSshProbing(true);
    setComputeError(null);
    try {
      const res = await desktopIpc.studioSshProbe(sshHostId.trim() || "default");
      setSshProbe(res);
      setComputeNotice(res.reachable ? `Kết nối SSH thành công tới ${res.target}.` : res.probe_error || "Không thể kết nối SSH.");
    } catch (error) {
      setComputeError(errorMessage(error));
    } finally {
      setSshProbing(false);
    }
  }

  /* ── Handlers: Integrations ── */
  async function handleHfAction(action: "set" | "verify" | "clear") {
    setHfBusy(true);
    try {
      const next = await desktopIpc.studioHfAuth(action, action === "set" ? hfTokenInput.trim() : undefined);
      setHfStatus(next);
      if (action === "set") setHfTokenInput("");
      pushToast({
        kind: next.auth_error ? "error" : "success",
        title:
          action === "clear"
            ? "Đã xóa Hugging Face Token"
            : action === "verify"
              ? next.verified
                ? `Đã xác minh tài khoản @${next.username}`
                : "Không thể xác minh Token"
              : "Đã lưu Hugging Face Token",
        detail: next.auth_error || undefined,
      });
    } catch (error) {
      pushToast({ kind: "error", title: "Lỗi Hugging Face Token", detail: errorMessage(error) });
    } finally {
      setHfBusy(false);
    }
  }

  async function handleMcpInstall(client: string) {
    setMcpBusy(true);
    try {
      const report = await desktopIpc.mcpSetupInstall(client);
      setMcpStatus(report.status);
      pushToast({ kind: "success", title: "Đã cập nhật cấu hình MCP", detail: client === "all" ? "Tất cả client" : client });
    } catch (error) {
      pushToast({ kind: "error", title: "Không thể cài MCP", detail: errorMessage(error) });
    } finally {
      setMcpBusy(false);
    }
  }

  async function handleCliInstall() {
    setCliBusy(true);
    try {
      const next = await desktopIpc.cliInstallLink();
      setCliStatus(next);
      pushToast({ kind: "success", title: "Đã cài đặt lệnh dforge CLI", detail: next.installDir });
    } catch (error) {
      pushToast({ kind: "error", title: "Không thể cài dforge CLI", detail: errorMessage(error) });
    } finally {
      setCliBusy(false);
    }
  }

  async function handleInstallAgentEngine(engineId: string) {
    setInstallingEngine(engineId);
    try {
      await desktopIpc.researchAgentInstall("settings", engineId);
      const refreshed = await desktopIpc.researchAgentEngines();
      setAgentEngines(refreshed.engines ?? []);
      pushToast({ kind: "success", title: `Đã cài đặt ${engineId}` });
    } catch (error) {
      pushToast({ kind: "error", title: `Không thể cài ${engineId}`, detail: errorMessage(error) });
    } finally {
      setInstallingEngine(null);
    }
  }

  /* ── Handlers: Doctor ── */
  async function handleRunDoctor() {
    setDoctorBusy(true);
    try {
      const [pf, doc] = await Promise.all([
        desktopIpc.diagnosticsPreflight(),
        desktopIpc.diagnosticDoctor(),
      ]);
      setPreflight(pf);
      setDoctorResult(doc);
      pushToast({ kind: "success", title: "Đã hoàn tất kiểm tra môi trường" });
    } catch (error) {
      pushToast({ kind: "error", title: "Lỗi khi chạy Doctor", detail: errorMessage(error) });
    } finally {
      setDoctorBusy(false);
    }
  }

  async function handleMicTest() {
    setMicBusy(true);
    try {
      const res = await desktopIpc.diagnosticsMicTest();
      setMicTest(res);
      pushToast({ kind: res.input_available ? "success" : "info", title: res.message || "Đã kiểm tra micro" });
    } catch (error) {
      pushToast({ kind: "error", title: "Không thể kiểm tra micro", detail: errorMessage(error) });
    } finally {
      setMicBusy(false);
    }
  }

  async function handleSafeFix() {
    if (!doctorResult?.safeFixCandidateCount) return;
    setFixingBusy(true);
    try {
      const res = await desktopIpc.diagnosticFixSafe(doctorResult.safeFixCandidateCount);
      setDoctorResult((prev) => (prev ? { ...prev, reports: res.reports, safeFixAvailable: false, safeFixCandidateCount: 0 } : prev));
      pushToast({ kind: "success", title: `Đã áp dụng ${res.appliedCount} bản sửa lỗi an toàn` });
    } catch (error) {
      pushToast({ kind: "error", title: "Không thể áp dụng sửa lỗi", detail: errorMessage(error) });
    } finally {
      setFixingBusy(false);
    }
  }

  async function handleVerifyTarget() {
    if (!verifyId.trim()) return;
    setVerifyBusy(true);
    try {
      const rep = await desktopIpc.diagnosticVerify(verifyKind, verifyId.trim());
      setVerifyReport(rep);
    } catch (error) {
      pushToast({ kind: "error", title: "Không thể kiểm tra mục đã nhập", detail: errorMessage(error) });
    } finally {
      setVerifyBusy(false);
    }
  }

  const resolvedColabSpecs = useMemo(() => {
    if (colabSpecs.length > 0) {
      return colabSpecs.map((s) => {
        const id = s.spec_id || s.accelerator_type || s.acceleratorType || "gpu_t4";
        const vram = s.vram_gb ? ` (${s.vram_gb} GB VRAM)` : "";
        return { id, label: `${s.accelerator_type || s.acceleratorType || id}${vram}` };
      });
    }
    return FALLBACK_COLAB_SPECS;
  }, [colabSpecs]);

  const localChipLabel = localProbe
    ? localProbe.cuda_available && localProbe.cuda_device_name
      ? `${localProbe.cuda_device_name} (${localProbe.cuda_vram_gb} GB VRAM)`
      : localProbe.apple_silicon || localProbe.mps_available
        ? `${localProbe.mlx_device || "Apple Silicon (Metal)"} · ${localProbe.cpu_count} nhân`
        : `${localProbe.os} ${localProbe.arch} · ${localProbe.cpu_count} CPU`
    : "Đang đọc thông tin phần cứng...";

  const localBackendLabel = localProbe
    ? localProbe.mlx_ready
      ? "MLX Metal · Sẵn sàng"
      : localProbe.cuda_available
        ? "CUDA PyTorch · Sẵn sàng"
        : localProbe.mps_available
          ? "PyTorch MPS"
          : "CPU Mode"
    : backendStateText;

  const doctorFindings = useMemo(
    () => (doctorResult?.reports ?? []).flatMap((r) => r.findings ?? []),
    [doctorResult],
  );

  return (
    <section className="us-page" data-testid="unified-settings-page">
      {/* ── Top Header ── */}
      <header className="us-header">
        <div className="us-header-left">
          <h1 className="us-title">Thiết lập &amp; Cài đặt</h1>
          <span className={`us-pill ${readyCount >= 5 ? "is-success" : "is-warning"}`}>
            <span className="us-pill-dot" aria-hidden="true" />
            Môi trường: {readyCount}/{totalCount} Sẵn sàng
          </span>
        </div>
        <button
          type="button"
          className="us-btn us-btn-secondary"
          onClick={() => {
            onTabChange("doctor");
            void handleRunDoctor();
          }}
          disabled={!ready || doctorBusy}
        >
          <IconActivity />
          <span>{doctorBusy ? "Đang kiểm tra..." : "Chạy Doctor"}</span>
        </button>
      </header>

      {/* ── 5 Pill Tabs ── */}
      <nav className="us-tabs" role="tablist" aria-label="Các mục thiết lập">
        {SETTINGS_TABS.map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              className={`us-tab${isActive ? " is-active" : ""}`}
              onClick={() => onTabChange(tab.id)}
            >
              <Icon />
              <span>{tab.label}</span>
            </button>
          );
        })}
      </nav>

      {/* ── Tab Panels ── */}
      <div className="us-body">
        {/* ================= TAB 1: GENERAL ================= */}
        {activeTab === "general" && (
          <div className="us-stack">
            <div className="us-grid-2">
              {/* Left Card: Display & Language */}
              <div className="us-card">
                <div className="us-card-head">
                  <h2 className="us-card-title">{language === "vi" ? "Hiển thị và ngôn ngữ" : "Display and language"}</h2>
                </div>
                <div className="us-rows">
                  <div className="us-row">
                    <span className="us-row-label">{language === "vi" ? "Chủ đề giao diện" : "Theme"}</span>
                    <ThemeToggle theme={theme} onChange={(next) => setTheme(next)} />
                  </div>
                  <div className="us-row">
                    <span className="us-row-label">{language === "vi" ? "Chế độ làm việc" : "Work mode"}</span>
                    <div className="df-seg-group" role="group" aria-label={language === "vi" ? "Chế độ làm việc" : "Work mode"}>
                      <button
                        type="button"
                        className={`df-seg-btn${uiMode === "simple" ? " is-active" : ""}`}
                        aria-pressed={uiMode === "simple"}
                        onClick={() => setUiMode("simple")}
                      >
                        {t("uiMode.simple")}
                      </button>
                      <button
                        type="button"
                        className={`df-seg-btn${uiMode === "pro" ? " is-active" : ""}`}
                        aria-pressed={uiMode === "pro"}
                        onClick={() => setUiMode("pro")}
                      >
                        {t("uiMode.pro")}
                      </button>
                    </div>
                  </div>
                  <div className="us-row">
                    <span className="us-row-label">{language === "vi" ? "Ngôn ngữ" : "Language"}</span>
                    <div className="df-seg-group" role="group" aria-label={language === "vi" ? "Ngôn ngữ" : "Language"}>
                      <button
                        type="button"
                        className={`df-seg-btn${language === "vi" ? " is-active" : ""}`}
                        aria-pressed={language === "vi"}
                        onClick={() => setLanguage("vi")}
                      >
                        Tiếng Việt
                      </button>
                      <button
                        type="button"
                        className={`df-seg-btn${language === "en" ? " is-active" : ""}`}
                        aria-pressed={language === "en"}
                        onClick={() => setLanguage("en")}
                      >
                        English
                      </button>
                    </div>
                  </div>
                </div>
              </div>

              {/* Right Card: Model Storage & App Updates */}
              <div className="us-card">
                <div className="us-card-head">
                  <h2 className="us-card-title">Lưu trữ Model &amp; Ứng dụng</h2>
                  <span className="us-pill is-neutral">v{installedVersion || updateInfo?.currentVersion || "1.5.1"}</span>
                </div>

                <div className="us-field">
                  <label className="us-label" htmlFor="us-model-dir">Thư mục lưu trữ trọng số Model</label>
                  <div className="us-inline-input">
                    <input
                      id="us-model-dir"
                      className="us-input us-mono"
                      value={modelDirDraft}
                      onChange={(e) => setModelDirDraft(e.target.value)}
                      placeholder={modelStore?.default_directory || "~/.dataforge/models"}
                    />
                    <button
                      type="button"
                      className="us-btn us-btn-primary"
                      disabled={!ready || modelStoreBusy}
                      onClick={() => void handleSaveModelDir(false)}
                    >
                      Lưu
                    </button>
                    <button
                      type="button"
                      className="us-btn us-btn-secondary"
                      disabled={!ready || modelStoreBusy}
                      onClick={() => void handleSaveModelDir(true)}
                    >
                      Mặc định
                    </button>
                  </div>
                </div>

                <div className="us-divider" />

                <div className="us-row">
                  <div className="us-row-stack">
                    <span className="us-row-label">Cập nhật DataForge</span>
                    <span className="us-meta">
                      {updatePhase === "available" && updateInfo?.latestVersion
                        ? `Có bản mới v${updateInfo.latestVersion}`
                        : updatePhase === "up_to_date"
                          ? "Đang dùng phiên bản mới nhất"
                          : `Workspace: ${workspace.displayName || workspaceStateLabel(workspace.state, t)}`}
                    </span>
                  </div>
                  <button
                    type="button"
                    className="us-btn us-btn-secondary"
                    disabled={updatePhase === "installing" || updatePhase === "checking"}
                    onClick={() => void handleUpdateAction()}
                  >
                    {updatePhase === "installing"
                      ? "Đang cài..."
                      : updatePhase === "checking"
                        ? "Đang kiểm tra..."
                        : updatePhase === "installed"
                          ? "Khởi động lại"
                          : updatePhase === "available" && updateInfo?.latestVersion
                            ? `Cập nhật v${updateInfo.latestVersion}`
                            : "Kiểm tra cập nhật"}
                  </button>
                </div>
              </div>
            </div>

            {/* Bottom Full-Width Card: Shortcuts */}
            <div className="us-card">
              <div className="us-card-head">
                <h2 className="us-card-title">Phím tắt nhanh</h2>
              </div>
              <div className="us-grid-3">
                <div className="us-tile us-shortcut-tile">
                  <span className="us-tile-label">Command Palette &amp; Tìm kiếm</span>
                  <kbd className="us-kbd">⌘K</kbd>
                </div>
                <div className="us-tile us-shortcut-tile">
                  <span className="us-tile-label">Bật / tắt Terminal &amp; Agent CLI</span>
                  <kbd className="us-kbd">⌘J</kbd>
                </div>
                <div className="us-tile us-shortcut-tile">
                  <span className="us-tile-label">Đóng hộp thoại / ngăn đang mở</span>
                  <kbd className="us-kbd">ESC</kbd>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ================= TAB 2: COMPUTE ================= */}
        {activeTab === "compute" && (
          <div className="us-stack">
            {/* 4 Provider Cards */}
            <div className="us-provider-grid" role="tablist" aria-label="Nguồn tính toán">
              {[
                {
                  id: "local" as const,
                  title: "Máy cục bộ",
                  ok: Boolean(localProbe?.finetune_ready ?? ready),
                  meta: localProbe ? `${localProbe.system_ram_gb} GB RAM · ${localProbe.accelerator.toUpperCase()}` : "Metal / MLX / CUDA",
                  icon: IconLaptop,
                },
                {
                  id: "colab" as const,
                  title: "Google Colab",
                  ok: colabConnected,
                  meta: colabConnected ? `Đã kết nối · ${defaultSpec}` : "Chưa kết nối",
                  icon: IconCloud,
                },
                {
                  id: "kaggle" as const,
                  title: "Kaggle GPU",
                  ok: kaggleReady,
                  meta: kaggleReady ? `${kaggleUsername || "Đã cấu hình"} · ${kaggleSpec}` : "Chưa cấu hình",
                  icon: IconFlame,
                },
                {
                  id: "ssh" as const,
                  title: "SSH Remote GPU",
                  ok: sshReady,
                  meta: sshReady ? (overview?.colab?.ssh?.target || sshHostname || "Đã cấu hình") : "Chưa cấu hình",
                  icon: IconTerminal,
                },
              ].map((item) => {
                const Icon = item.icon;
                const isActive = computeProvider === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    role="tab"
                    aria-selected={isActive}
                    className={`us-provider-card${isActive ? " is-active" : ""}`}
                    onClick={() => {
                      setComputeProvider(item.id);
                      setComputeError(null);
                      setComputeNotice(null);
                    }}
                  >
                    <div className="us-provider-top">
                      <span className="us-provider-icon"><Icon /></span>
                      <span className={`us-status-dot${item.ok ? " is-ok" : ""}`} aria-hidden="true" />
                    </div>
                    <div className="us-provider-name">{item.title}</div>
                    <div className="us-provider-meta">{item.meta}</div>
                  </button>
                );
              })}
            </div>

            {computeError && <div className="us-banner is-danger" role="alert">{computeError}</div>}
            {computeNotice && <div className="us-banner is-accent">{computeNotice}</div>}

            {/* Local Hardware Detail Card */}
            {computeProvider === "local" && (
              <div className="us-card">
                <div className="us-card-head">
                  <div className="us-head-group">
                    <h2 className="us-card-title">Phần cứng máy cục bộ</h2>
                    <span className={`us-pill ${localProbe?.finetune_ready ? "is-success" : "is-neutral"}`}>
                      {localProbe?.finetune_ready ? "Sẵn sàng Fine-tune" : "Chế độ cục bộ"}
                    </span>
                  </div>
                  <button
                    type="button"
                    className="us-btn us-btn-secondary"
                    disabled={!ready || localProbeBusy}
                    onClick={() => void loadLocalHardware()}
                  >
                    {localProbeBusy ? "Đang quét..." : "Quét lại phần cứng"}
                  </button>
                </div>

                <div className="us-grid-3">
                  <div className="us-tile">
                    <span className="us-tile-kicker">Chip / GPU</span>
                    <strong className="us-tile-val">{localChipLabel}</strong>
                  </div>
                  <div className="us-tile">
                    <span className="us-tile-kicker">Bộ nhớ &amp; Ổ trống</span>
                    <strong className="us-tile-val">
                      {localProbe
                        ? `${localProbe.system_ram_gb} GB RAM · ${localProbe.disk_free_gb} GB trống`
                        : "Đang kiểm tra..."}
                    </strong>
                  </div>
                  <div className="us-tile">
                    <span className="us-tile-kicker">Backend tăng tốc</span>
                    <strong className="us-tile-val">
                      {localBackendLabel}
                      {localProbe?.python_version ? ` · Py ${localProbe.python_version}` : ""}
                    </strong>
                  </div>
                </div>
              </div>
            )}

            {/* Google Colab Detail Card */}
            {computeProvider === "colab" && (
              <div className="us-card">
                <div className="us-card-head">
                  <div className="us-head-group">
                    <h2 className="us-card-title">Google Colab</h2>
                    <span className={`us-pill ${colabConnected ? "is-success" : "is-warning"}`}>
                      {colabConnected ? "Đã kết nối" : "Chưa kết nối"}
                    </span>
                  </div>
                  <div className="us-btn-group">
                    <button
                      type="button"
                      className="us-btn us-btn-primary"
                      disabled={!ready || colabConnecting || computeBusy}
                      onClick={() => void handleColabLogin()}
                    >
                      {colabConnecting ? "Đang kết nối..." : colabConnected ? "Kết nối lại Colab" : "Đăng nhập Google Colab"}
                    </button>
                    {colabConnected && (
                      <button
                        type="button"
                        className="us-btn us-btn-secondary"
                        disabled={colabDisconnecting}
                        onClick={() => void handleColabDisconnect()}
                      >
                        {colabDisconnecting ? "Đang ngắt..." : "Ngắt Runtime"}
                      </button>
                    )}
                  </div>
                </div>

                <div className="us-form-grid-2">
                  <div className="us-field">
                    <label className="us-label" htmlFor="us-colab-spec">GPU mặc định</label>
                    <select
                      id="us-colab-spec"
                      className="us-select"
                      value={defaultSpec}
                      onChange={(e) => setDefaultSpec(e.target.value)}
                    >
                      {resolvedColabSpecs.map((spec) => (
                        <option key={spec.id} value={spec.id}>{spec.label}</option>
                      ))}
                    </select>
                  </div>

                  <div className="us-field">
                    <label className="us-label" htmlFor="us-colab-timeout">Tự ngắt khi rảnh (phút)</label>
                    <input
                      id="us-colab-timeout"
                      type="number"
                      min={5}
                      max={360}
                      className="us-input"
                      value={idleTimeoutMinutes}
                      onChange={(e) => setIdleTimeoutMinutes(Number(e.target.value) || 30)}
                    />
                  </div>

                  <div className="us-field">
                    <label className="us-label" htmlFor="us-colab-client">OAuth Client ID (tuỳ chọn)</label>
                    <input
                      id="us-colab-client"
                      className="us-input us-mono"
                      value={clientId}
                      onChange={(e) => setClientId(e.target.value)}
                      placeholder="xxxx.apps.googleusercontent.com"
                    />
                  </div>

                  <div className="us-field">
                    <label className="us-label" htmlFor="us-colab-fallback">Thứ tự GPU dự phòng</label>
                    <input
                      id="us-colab-fallback"
                      className="us-input us-mono"
                      value={fallbackOrderText}
                      onChange={(e) => setFallbackOrderText(e.target.value)}
                      placeholder="gpu_a100, gpu_l4, gpu_t4"
                    />
                  </div>
                </div>

                <div className="us-card-foot">
                  <label className="us-check">
                    <input
                      type="checkbox"
                      checked={allowGpuFallback}
                      onChange={(e) => setAllowGpuFallback(e.target.checked)}
                    />
                    <span>Tự động chuyển GPU dự phòng nếu hết hạn mức</span>
                  </label>
                  <button
                    type="button"
                    className="us-btn us-btn-primary"
                    disabled={!ready || computeBusy}
                    onClick={() => void handleColabSave()}
                  >
                    {computeBusy ? "Đang lưu..." : "Lưu cấu hình Colab"}
                  </button>
                </div>
              </div>
            )}

            {/* Kaggle GPU Detail Card */}
            {computeProvider === "kaggle" && (
              <div className="us-card">
                <div className="us-card-head">
                  <div className="us-head-group">
                    <h2 className="us-card-title">Kaggle GPU</h2>
                    <span className={`us-pill ${kaggleReady ? "is-success" : "is-warning"}`}>
                      {kaggleReady ? "Đã cấu hình" : "Chưa cấu hình"}
                    </span>
                  </div>
                  <button
                    type="button"
                    className="us-btn us-btn-secondary"
                    disabled={!ready || kaggleProbing}
                    onClick={() => void handleKaggleProbe()}
                  >
                    {kaggleProbing ? "Đang kiểm tra..." : "Kiểm tra kết nối"}
                  </button>
                </div>

                <div className="us-form-grid-2">
                  <div className="us-field">
                    <label className="us-label" htmlFor="us-kaggle-user">Kaggle Username</label>
                    <input
                      id="us-kaggle-user"
                      className="us-input"
                      value={kaggleUsername}
                      onChange={(e) => setKaggleUsername(e.target.value)}
                      placeholder="ten_tai_khoan_kaggle"
                    />
                  </div>

                  <div className="us-field">
                    <label className="us-label" htmlFor="us-kaggle-spec">GPU mặc định</label>
                    <select
                      id="us-kaggle-spec"
                      className="us-select"
                      value={kaggleSpec}
                      onChange={(e) => setKaggleSpec(e.target.value as StudioKaggleAcceleratorSpec)}
                    >
                      {KAGGLE_SPEC_OPTIONS.map((opt) => (
                        <option key={opt.id} value={opt.id}>{opt.label}</option>
                      ))}
                    </select>
                  </div>

                  <div className="us-field">
                    <label className="us-label" htmlFor="us-kaggle-dataset">Dataset Slug</label>
                    <input
                      id="us-kaggle-dataset"
                      className="us-input us-mono"
                      value={kaggleDatasetSlug}
                      onChange={(e) => setKaggleDatasetSlug(e.target.value)}
                    />
                  </div>

                  <div className="us-field">
                    <label className="us-label" htmlFor="us-kaggle-kernel">Kernel Slug</label>
                    <input
                      id="us-kaggle-kernel"
                      className="us-input us-mono"
                      value={kaggleKernelSlug}
                      onChange={(e) => setKaggleKernelSlug(e.target.value)}
                    />
                  </div>

                  <div className="us-field">
                    <label className="us-label" htmlFor="us-kaggle-wall">Thời lượng tối đa (giây)</label>
                    <input
                      id="us-kaggle-wall"
                      type="number"
                      min={600}
                      max={43200}
                      className="us-input"
                      value={kaggleMaxWallClock}
                      onChange={(e) => setKaggleMaxWallClock(e.target.value)}
                    />
                  </div>

                  <div className="us-field">
                    <label className="us-label" htmlFor="us-kaggle-key">Kaggle API Key / kaggle.json</label>
                    <div className="us-inline-input">
                      <input
                        id="us-kaggle-key"
                        type="password"
                        className="us-input us-mono"
                        value={kaggleSecretInput}
                        onChange={(e) => setKaggleSecretInput(e.target.value)}
                        placeholder={overview?.colab?.kaggle?.has_credentials ? "Đã lưu trong Keychain" : "Dán API key hoặc JSON..."}
                      />
                      <button
                        type="button"
                        className="us-btn us-btn-secondary"
                        disabled={!ready || computeBusy}
                        onClick={() => void handleKaggleSecret("set")}
                      >
                        Lưu khóa
                      </button>
                      {overview?.colab?.kaggle?.has_credentials && (
                        <button
                          type="button"
                          className="us-btn us-btn-ghost"
                          disabled={computeBusy}
                          onClick={() => void handleKaggleSecret("delete")}
                        >
                          Xóa
                        </button>
                      )}
                    </div>
                  </div>
                </div>

                {kaggleProbe && (
                  <div className="us-probe-strip">
                    <span>Trạng thái: <strong>{kaggleProbe.ready ? "Sẵn sàng" : "Chưa sẵn sàng"}</strong></span>
                    {kaggleProbe.username && <span>Tài khoản: <strong>@{kaggleProbe.username}</strong></span>}
                    {kaggleProbe.warning && <span>{kaggleProbe.warning}</span>}
                  </div>
                )}

                <div className="us-card-foot">
                  <label className="us-check">
                    <input
                      type="checkbox"
                      checked={kaggleEnableInternet}
                      onChange={(e) => setKaggleEnableInternet(e.target.checked)}
                    />
                    <span>Bật Internet trong Kaggle Kernel</span>
                  </label>
                  <button
                    type="button"
                    className="us-btn us-btn-primary"
                    disabled={!ready || computeBusy}
                    onClick={() => void handleKaggleSave()}
                  >
                    {computeBusy ? "Đang lưu..." : "Lưu cấu hình Kaggle"}
                  </button>
                </div>
              </div>
            )}

            {/* SSH Remote GPU Detail Card */}
            {computeProvider === "ssh" && (
              <div className="us-card">
                <div className="us-card-head">
                  <div className="us-head-group">
                    <h2 className="us-card-title">SSH Remote GPU</h2>
                    <span className={`us-pill ${sshReady ? "is-success" : "is-warning"}`}>
                      {sshReady ? "Đã cấu hình" : "Chưa cấu hình"}
                    </span>
                  </div>
                  <button
                    type="button"
                    className="us-btn us-btn-secondary"
                    disabled={!ready || sshProbing || !sshHostname.trim()}
                    onClick={() => void handleSshProbe()}
                  >
                    {sshProbing ? "Đang kiểm tra..." : "Kiểm tra phần cứng SSH"}
                  </button>
                </div>

                <div className="us-form-grid-3">
                  <div className="us-field">
                    <label className="us-label" htmlFor="us-ssh-hostid">Host ID</label>
                    <input
                      id="us-ssh-hostid"
                      className="us-input us-mono"
                      value={sshHostId}
                      onChange={(e) => setSshHostId(e.target.value)}
                    />
                  </div>

                  <div className="us-field">
                    <label className="us-label" htmlFor="us-ssh-host">Hostname / IP</label>
                    <input
                      id="us-ssh-host"
                      className="us-input us-mono"
                      value={sshHostname}
                      onChange={(e) => setSshHostname(e.target.value)}
                      placeholder="192.168.1.50 hoặc gpu.example.com"
                    />
                  </div>

                  <div className="us-field">
                    <label className="us-label" htmlFor="us-ssh-port">Port</label>
                    <input
                      id="us-ssh-port"
                      type="number"
                      className="us-input us-mono"
                      value={sshPort}
                      onChange={(e) => setSshPort(e.target.value)}
                    />
                  </div>

                  <div className="us-field">
                    <label className="us-label" htmlFor="us-ssh-user">Username</label>
                    <input
                      id="us-ssh-user"
                      className="us-input us-mono"
                      value={sshUsername}
                      onChange={(e) => setSshUsername(e.target.value)}
                      placeholder="ubuntu"
                    />
                  </div>

                  <div className="us-field">
                    <label className="us-label" htmlFor="us-ssh-dir">Thư mục làm việc</label>
                    <input
                      id="us-ssh-dir"
                      className="us-input us-mono"
                      value={sshWorkDir}
                      onChange={(e) => setSshWorkDir(e.target.value)}
                    />
                  </div>

                  <div className="us-field">
                    <label className="us-label" htmlFor="us-ssh-py">Python đường dẫn</label>
                    <input
                      id="us-ssh-py"
                      className="us-input us-mono"
                      value={sshPython}
                      onChange={(e) => setSshPython(e.target.value)}
                    />
                  </div>

                  <div className="us-field">
                    <label className="us-label" htmlFor="us-ssh-policy">Host Key Policy</label>
                    <select
                      id="us-ssh-policy"
                      className="us-select"
                      value={sshHostKeyPolicy}
                      onChange={(e) => setSshHostKeyPolicy(e.target.value as StudioSshHostKeyPolicy)}
                    >
                      <option value="accept_new">Chấp nhận host mới (accept_new)</option>
                      <option value="strict">Nghiêm ngặt (strict)</option>
                    </select>
                  </div>

                  <div className="us-field us-span-2">
                    <label className="us-label" htmlFor="us-ssh-known">Known Hosts Path (tuỳ chọn)</label>
                    <input
                      id="us-ssh-known"
                      className="us-input us-mono"
                      value={sshKnownHosts}
                      onChange={(e) => setSshKnownHosts(e.target.value)}
                      placeholder="~/.ssh/known_hosts"
                    />
                  </div>
                </div>

                <div className="us-field" style={{ marginTop: 14 }}>
                  <label className="us-label" htmlFor="us-ssh-key">
                    SSH Private Key {overview?.colab?.ssh?.has_key ? "(Đã lưu trong Keychain)" : ""}
                  </label>
                  <textarea
                    id="us-ssh-key"
                    className="us-textarea us-mono"
                    rows={3}
                    value={sshPrivateKey}
                    onChange={(e) => setSshPrivateKey(e.target.value)}
                    placeholder="-----BEGIN OPENSSH PRIVATE KEY-----"
                  />
                </div>

                {sshProbe && (
                  <div className="us-probe-strip">
                    <span>Kết nối: <strong>{sshProbe.reachable ? "Thành công" : "Thất bại"}</strong></span>
                    {sshProbe.gpu_name && <span>GPU: <strong>{sshProbe.gpu_name} ({sshProbe.gpu_vram_gb} GB)</strong></span>}
                    {sshProbe.disk_free_gb > 0 && <span>Ổ trống: <strong>{sshProbe.disk_free_gb} GB</strong></span>}
                    {sshProbe.probe_error && <span>{sshProbe.probe_error}</span>}
                  </div>
                )}

                <div className="us-card-foot">
                  <div className="us-btn-group">
                    <button
                      type="button"
                      className="us-btn us-btn-secondary"
                      disabled={!ready || computeBusy}
                      onClick={() => void handleSshSecret("set")}
                    >
                      Lưu SSH Key
                    </button>
                    {overview?.colab?.ssh?.has_key && (
                      <button
                        type="button"
                        className="us-btn us-btn-ghost"
                        disabled={computeBusy}
                        onClick={() => void handleSshSecret("delete")}
                      >
                        Xóa Key
                      </button>
                    )}
                  </div>
                  <button
                    type="button"
                    className="us-btn us-btn-primary"
                    disabled={!ready || computeBusy || !sshHostname.trim()}
                    onClick={() => void handleSshSave()}
                  >
                    {computeBusy ? "Đang lưu..." : "Lưu cấu hình SSH"}
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {/* ================= TAB 3: INTEGRATIONS ================= */}
        {activeTab === "integrations" && (
          <div className="us-stack">
            {/* Card 1: Hugging Face Token */}
            <div className="us-card">
              <div className="us-card-head">
                <div className="us-head-group">
                  <h2 className="us-card-title">Hugging Face Token</h2>
                  <span className={`us-pill ${hfAuthenticated ? "is-success" : "is-neutral"}`}>
                    {hfAuthenticated
                      ? `Đã kết nối${hfStatus?.username ? ` · @${hfStatus.username}` : ""}`
                      : "Chưa kết nối"}
                  </span>
                </div>
                {hfAuthenticated && (
                  <div className="us-btn-group">
                    <button
                      type="button"
                      className="us-btn us-btn-secondary"
                      disabled={!ready || hfBusy}
                      onClick={() => void handleHfAction("verify")}
                    >
                      Xác minh
                    </button>
                    <button
                      type="button"
                      className="us-btn us-btn-ghost"
                      disabled={!ready || hfBusy}
                      onClick={() => void handleHfAction("clear")}
                    >
                      Xóa Token
                    </button>
                  </div>
                )}
              </div>

              <div className="us-inline-input">
                <input
                  type="password"
                  className="us-input us-mono"
                  aria-label="Hugging Face Token"
                  value={hfTokenInput}
                  onChange={(e) => setHfTokenInput(e.target.value)}
                  placeholder={hfStatus?.token_masked ? `Token hiện tại: ${hfStatus.token_masked}` : "hf_xxxxxxxxxxxxxxxxxxxxxxxx"}
                />
                <button
                  type="button"
                  className="us-btn us-btn-primary"
                  disabled={!ready || hfBusy || !hfTokenInput.trim()}
                  onClick={() => void handleHfAction("set")}
                >
                  {hfBusy ? "Đang lưu..." : "Lưu Token"}
                </button>
              </div>
            </div>

            {/* Card 2: MCP Auto-Setup */}
            <div className="us-card">
              <div className="us-card-head">
                <div className="us-head-group">
                  <h2 className="us-card-title">Kết nối AI tự động (MCP)</h2>
                  <span className={`us-pill ${mcpStatus?.executableAvailable ? "is-success" : "is-warning"}`}>
                    {mcpStatus?.executableAvailable ? "MCP Server sẵn sàng" : "Chưa sẵn sàng"}
                  </span>
                </div>
                <button
                  type="button"
                  className="us-btn us-btn-primary"
                  disabled={!ready || mcpBusy}
                  onClick={() => void handleMcpInstall("all")}
                >
                  {mcpBusy ? "Đang cài..." : "Cài cho tất cả client"}
                </button>
              </div>

              <div className="us-grid-2">
                {(mcpStatus?.clients ?? []).map((client) => (
                  <div key={client.id} className="us-tile us-client-tile">
                    <div className="us-row-stack">
                      <strong className="us-tile-label">{client.label}</strong>
                      <span className="us-meta">
                        {client.configured ? "Đã cấu hình MCP" : client.detected ? "Đã phát hiện trên máy" : "Chưa cài đặt"}
                      </span>
                    </div>
                    <button
                      type="button"
                      className="us-btn us-btn-secondary"
                      disabled={!ready || mcpBusy}
                      onClick={() => void handleMcpInstall(client.id)}
                    >
                      {client.configured ? "Cập nhật" : "Cài đặt"}
                    </button>
                  </div>
                ))}
                {(!mcpStatus?.clients?.length) && (
                  <div className="us-meta">Chưa đọc được danh sách MCP client từ backend.</div>
                )}
              </div>

              <details className="us-details">
                <summary>Cấu hình JSON thủ công</summary>
                <div className="us-details-body">
                  <div className="us-code-bar">
                    <span className="us-meta">Cấu hình mặc định (DataForge MCP)</span>
                    <button
                      type="button"
                      className="us-btn us-btn-ghost"
                      onClick={() =>
                        void copyToClipboard(
                          mcpStatus?.manualSnippetDefault || JSON.stringify({ mcpServers: { dataforge: { command: "dforge-mcp" } } }, null, 2),
                          "JSON MCP",
                        )
                      }
                    >
                      Sao chép JSON
                    </button>
                  </div>
                  <pre className="us-pre">
                    {mcpStatus?.manualSnippetDefault || JSON.stringify({ mcpServers: { dataforge: { command: "dforge-mcp" } } }, null, 2)}
                  </pre>
                </div>
              </details>
            </div>

            {/* Card 3: Agent CLI & Live Sync */}
            <div className="us-card">
              <div className="us-card-head">
                <div className="us-head-group">
                  <h2 className="us-card-title">Agent CLI &amp; Live Sync (dforge)</h2>
                  <span className={`us-pill ${liveIpcInfo?.active ? "is-success" : "is-neutral"}`}>
                    {liveIpcInfo?.active ? `Live IPC :${liveIpcInfo.port}` : "Live IPC tắt"}
                  </span>
                </div>
                <button
                  type="button"
                  className="us-btn us-btn-secondary"
                  disabled={!ready || cliBusy}
                  onClick={() => void handleCliInstall()}
                >
                  {cliBusy ? "Đang cài..." : cliStatus?.dforgeInstalled ? "Cài lại dforge CLI" : "Cài dforge CLI"}
                </button>
              </div>

              <div className="us-rows">
                <div className="us-row">
                  <span className="us-row-label">Tự động theo dõi Agent CLI (Auto-follow)</span>
                  <div className="df-seg-group" role="group" aria-label="Auto-follow Agent CLI">
                    <button
                      type="button"
                      className={`df-seg-btn${agentAutoFollow ? " is-active" : ""}`}
                      aria-pressed={agentAutoFollow}
                      onClick={() => onToggleAutoFollow(true)}
                    >
                      Bật
                    </button>
                    <button
                      type="button"
                      className={`df-seg-btn${!agentAutoFollow ? " is-active" : ""}`}
                      aria-pressed={!agentAutoFollow}
                      onClick={() => onToggleAutoFollow(false)}
                    >
                      Tắt
                    </button>
                  </div>
                </div>

                <div className="us-row">
                  <span className="us-row-label">Đường dẫn dforge CLI</span>
                  <span className="us-meta us-mono">{cliStatus?.installDir || "Chưa cài đặt trong PATH"}</span>
                </div>
              </div>

              {agentEngines.length > 0 && (
                <>
                  <div className="us-divider" />
                  <div className="us-grid-2">
                    {agentEngines.map((eng) => (
                      <div key={eng.id} className="us-tile us-client-tile">
                        <div className="us-row-stack">
                          <strong className="us-tile-label">{eng.label}</strong>
                          <span className="us-meta">{eng.available ? "Đã sẵn sàng" : eng.vendor || "Chưa cài"}</span>
                        </div>
                        {eng.available ? (
                          <span className="us-pill is-success">Sẵn sàng</span>
                        ) : (
                          <button
                            type="button"
                            className="us-btn us-btn-secondary"
                            disabled={!ready || installingEngine === eng.id || eng.install_supported === false}
                            onClick={() => void handleInstallAgentEngine(eng.id)}
                          >
                            {installingEngine === eng.id ? "Đang cài..." : "Cài nhanh"}
                          </button>
                        )}
                      </div>
                    ))}
                  </div>
                </>
              )}
            </div>
          </div>
        )}

        {/* ================= TAB 4: PLUGINS ================= */}
        {activeTab === "plugins" && (
          <div className="us-card us-plugin-wrap">
            <PluginManagerSection installation={pluginInstallation} />
          </div>
        )}

        {/* ================= TAB 5: DOCTOR ================= */}
        {activeTab === "doctor" && (
          <div className="us-stack">
            <div className="us-card">
              <div className="us-card-head">
                <div className="us-head-group">
                  <h2 className="us-card-title">Kiểm tra môi trường (Doctor)</h2>
                  <span className={`us-pill ${readyCount >= 6 ? "is-success" : "is-warning"}`}>
                    {readyCount}/{totalCount} · {readyPct}%
                  </span>
                  {preflight?.system_ram_gb && (
                    <span className="us-pill is-neutral">{preflight.system_ram_gb} GB RAM</span>
                  )}
                </div>
                <div className="us-btn-group">
                  <button
                    type="button"
                    className="us-btn us-btn-primary"
                    disabled={!ready || doctorBusy}
                    onClick={() => void handleRunDoctor()}
                  >
                    {doctorBusy ? "Đang chạy..." : "Chạy Doctor đầy đủ"}
                  </button>
                  {doctorResult?.safeFixAvailable && (
                    <button
                      type="button"
                      className="us-btn us-btn-secondary"
                      disabled={fixingBusy}
                      onClick={() => void handleSafeFix()}
                    >
                      {fixingBusy ? "Đang sửa..." : `Sửa lỗi an toàn (${doctorResult.safeFixCandidateCount})`}
                    </button>
                  )}
                  <button
                    type="button"
                    className="us-btn us-btn-secondary"
                    disabled={!preflight?.redacted_report_json}
                    onClick={() =>
                      void copyToClipboard(preflight?.redacted_report_json || "{}", "báo cáo ẩn danh")
                    }
                  >
                    Sao chép báo cáo
                  </button>
                </div>
              </div>

              <div className="us-progress-track" aria-hidden="true">
                <div className="us-progress-fill" style={{ width: `${readyPct}%` }} />
              </div>

              <div className="us-grid-2" style={{ marginTop: 16 }}>
                {envChecks.map((check) => (
                  <div key={check.id} className="us-tile us-check-tile">
                    <div className="us-row-stack">
                      <strong className="us-tile-label">{check.label}</strong>
                      <span className="us-meta">{check.detail}</span>
                    </div>
                    <div className="us-btn-group">
                      {check.hasMicAction && (
                        <button
                          type="button"
                          className="us-btn us-btn-ghost"
                          disabled={!ready || micBusy}
                          onClick={() => void handleMicTest()}
                        >
                          {micBusy ? "Đang thử..." : "Test Micro"}
                        </button>
                      )}
                      <span className={`us-pill ${check.ok ? "is-success" : "is-warning"}`}>
                        {check.ok ? "Sẵn sàng" : "Cần thiết lập"}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {doctorFindings.length > 0 && (
              <div className="us-card">
                <div className="us-card-head">
                  <h2 className="us-card-title">Chi tiết chẩn đoán ({doctorFindings.length})</h2>
                </div>
                <div className="us-stack-sm">
                  {doctorFindings.map((f, idx) => (
                    <div key={`${f.code}-${idx}`} className="us-tile us-finding-tile">
                      <div className="us-row-stack">
                        <strong className="us-tile-label">{f.safeSummary}</strong>
                        {f.suggestedAction && <span className="us-meta">{f.suggestedAction}</span>}
                      </div>
                      <span className={`us-pill ${f.severity >= 2 ? "is-danger" : "is-warning"}`}>{f.code}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="us-card">
              <details className="us-details us-details-flat">
                <summary>Kiểm tra Run / Artifact &amp; Báo cáo kỹ thuật</summary>
                <div className="us-details-body">
                  <div className="us-inline-input">
                    <select
                      className="us-select"
                      style={{ maxWidth: 140 }}
                      value={verifyKind}
                      onChange={(e) => setVerifyKind(e.target.value as "run" | "artifact")}
                    >
                      <option value="run">Run ID</option>
                      <option value="artifact">Artifact ID</option>
                    </select>
                    <input
                      className="us-input us-mono"
                      value={verifyId}
                      onChange={(e) => setVerifyId(e.target.value)}
                      placeholder="Nhập mã Run hoặc Artifact cần xác minh..."
                    />
                    <button
                      type="button"
                      className="us-btn us-btn-secondary"
                      disabled={!ready || verifyBusy || !verifyId.trim()}
                      onClick={() => void handleVerifyTarget()}
                    >
                      {verifyBusy ? "Đang kiểm tra..." : "Xác minh"}
                    </button>
                  </div>

                  {verifyReport && (
                    <div className="us-probe-strip" style={{ marginTop: 12 }}>
                      <span>Kết quả: <strong>{verifyReport.ok ? "Hợp lệ" : "Có lỗi"}</strong></span>
                      <span>Phát hiện: <strong>{verifyReport.findings.length}</strong></span>
                    </div>
                  )}

                  {preflight?.redacted_report_json && (
                    <pre className="us-pre" style={{ marginTop: 12 }}>
                      {preflight.redacted_report_json}
                    </pre>
                  )}
                </div>
              </details>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
