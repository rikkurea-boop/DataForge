import { useEffect, useState } from "react";
import { desktopIpc, type BackendStatus, type LiveIpcStatus } from "./desktopIpc";
import { useI18n } from "./i18n";

type BackendHealth = Awaited<ReturnType<typeof desktopIpc.healthPing>>;
type SecretsSnapshot = Awaited<ReturnType<typeof desktopIpc.secretsStatus>>;
type ColabSnapshot = Awaited<ReturnType<typeof desktopIpc.studioColabStatus>>;
type LabCatalogItem = Awaited<ReturnType<typeof desktopIpc.labsList>>["modules"][number];
type ProTab = "labs" | "multiworker" | "sandbox";

export interface ProLabsPageProps {
  backend: BackendStatus;
}

/**
 * Automation, Distributed & 12-Module Labs Hub (Pro-only).
 * Every module here operates live in both the Desktop App UI and via MCP (`dataforge_labs` / `dataforge_pro`).
 */
export function ProLabsPage({ backend }: ProLabsPageProps) {
  const { language } = useI18n();
  const isVi = language === "vi";
  const [activeTab, setActiveTab] = useState<ProTab>("labs");
  const [health, setHealth] = useState<BackendHealth | null>(null);
  const [secrets, setSecrets] = useState<SecretsSnapshot | null>(null);
  const [liveIpc, setLiveIpc] = useState<LiveIpcStatus | null>(null);
  const [colabStatus, setColabStatus] = useState<ColabSnapshot | null>(null);
  const [mcpToolsCount, setMcpToolsCount] = useState<number | null>(null);
  const [checking, setChecking] = useState(false);

  // Tab 1: 12 Labs Modules (App + MCP)
  const [labs, setLabs] = useState<LabCatalogItem[]>([]);
  const [selectedLab, setSelectedLab] = useState<string>("auto_repair");
  const [labAction, setLabAction] = useState<string>("diagnose");
  const [labParamsJson, setLabParamsJson] = useState<string>("{}");
  const [labResult, setLabResult] = useState<Record<string, unknown> | null>(null);
  const [labBusy, setLabBusy] = useState(false);
  const [labError, setLabError] = useState<string | null>(null);

  // Tab 2: Multi-Worker & Lease
  const [multiworkerData, setMultiworkerData] = useState<Record<string, unknown> | null>(null);
  const [mwBusy, setMwBusy] = useState(false);

  // Tab 3: Agent Sandbox & Policy
  const [sandboxPolicy, setSandboxPolicy] = useState<Record<string, unknown> | null>(null);
  const [sandboxAudits, setSandboxAudits] = useState<Record<string, unknown> | null>(null);
  const [sandboxCmd, setSandboxCmd] = useState<string>("python3 --version");
  const [sandboxAllowExec, setSandboxAllowExec] = useState<boolean>(false);
  const [sandboxExecOut, setSandboxExecOut] = useState<Record<string, unknown> | null>(null);
  const [sandboxBusy, setSandboxBusy] = useState(false);

  async function refreshCapability() {
    setChecking(true);
    try {
      const [hRes, sRes, lRes, cRes, labsRes, pfRes] = await Promise.allSettled([
        desktopIpc.healthPing(),
        desktopIpc.secretsStatus(),
        desktopIpc.liveIpcStatus(),
        desktopIpc.studioColabStatus(),
        desktopIpc.labsList(),
        desktopIpc.diagnosticsPreflight(),
      ]);
      setHealth(hRes.status === "fulfilled" ? hRes.value : null);
      setSecrets(sRes.status === "fulfilled" ? sRes.value : null);
      setLiveIpc(lRes.status === "fulfilled" ? lRes.value : null);
      setColabStatus(cRes.status === "fulfilled" ? cRes.value : null);
      if (labsRes.status === "fulfilled" && Array.isArray(labsRes.value?.modules)) {
        setLabs(labsRes.value.modules);
      }
      if (pfRes.status === "fulfilled" && typeof pfRes.value?.mcp_tools_count === "number" && pfRes.value.mcp_tools_count > 0) {
        setMcpToolsCount(pfRes.value.mcp_tools_count);
      } else {
        setMcpToolsCount(null);
      }
    } finally {
      setChecking(false);
    }
  }

  async function refreshMultiworker() {
    setMwBusy(true);
    try {
      const res = await desktopIpc.proMultiworkerStatus();
      setMultiworkerData(res);
    } catch (err) {
      setMultiworkerData({ ok: false, error: err instanceof Error ? err.message : String(err) });
    } finally {
      setMwBusy(false);
    }
  }

  async function refreshSandbox() {
    setSandboxBusy(true);
    try {
      const [pol, aud] = await Promise.allSettled([
        desktopIpc.proSandboxPolicyGet(),
        desktopIpc.proSandboxAuditList(20),
      ]);
      setSandboxPolicy(pol.status === "fulfilled" ? pol.value : { ok: false });
      setSandboxAudits(aud.status === "fulfilled" ? aud.value : { ok: false });
    } finally {
      setSandboxBusy(false);
    }
  }

  async function runLabModule(moduleId: string, actionName: string) {
    setLabBusy(true);
    setLabResult(null);
    setLabError(null);
    try {
      let parsed: Record<string, unknown> = {};
      if (labParamsJson.trim()) {
        const val = JSON.parse(labParamsJson);
        if (val && typeof val === "object" && !Array.isArray(val)) {
          parsed = val as Record<string, unknown>;
        } else throw new Error(isVi ? "Cần một đối tượng JSON" : "Expected a JSON object");
      }
      const res = await desktopIpc.labsInvoke(moduleId, actionName, parsed);
      setLabResult(res);
    } catch (err) {
      setLabError(err instanceof Error ? err.message : String(err));
    } finally {
      setLabBusy(false);
    }
  }

  async function runSandboxCommand() {
    if (!sandboxCmd.trim()) return;
    setSandboxBusy(true);
    try {
      const res = await desktopIpc.proSandboxExec(sandboxCmd.trim(), sandboxAllowExec);
      setSandboxExecOut(res);
      await refreshSandbox();
    } catch (err) {
      setSandboxExecOut({ ok: false, error: err instanceof Error ? err.message : String(err) });
    } finally {
      setSandboxBusy(false);
    }
  }

  useEffect(() => {
    if (backend.state === "connected") {
      void refreshCapability();
    }
  }, [backend.state]);

  useEffect(() => {
    if (backend.state !== "connected") return;
    if (activeTab === "multiworker" && !multiworkerData) {
      void refreshMultiworker();
    } else if (activeTab === "sandbox" && !sandboxPolicy) {
      void refreshSandbox();
    }
  }, [activeTab, backend.state]);

  const sidecarReady = backend.state === "connected" && health !== null;
  const activeLabMeta = labs.find((m) => m.id === selectedLab) ?? labs[0];

  return (
    <div className="prolabs-page">
      <div className="prolabs-header">
        <div>
          <h1 className="prolabs-title">
            {isVi ? "Tự động & Phân tán · 12 Labs (App + MCP)" : "Automation & Distributed · 12 Labs (App + MCP)"}
          </h1>
        </div>
        <button
          type="button"
          className="secondary-action"
          disabled={checking}
          onClick={() => void refreshCapability()}
        >
          {checking
            ? (isVi ? "Đang kiểm tra…" : "Checking…")
            : (isVi ? "Làm mới Backend & IPC" : "Refresh Backend & IPC")}
        </button>
      </div>

      {!sidecarReady && (
        <div className="prolabs-status-banner is-warn" role="status">
          <span className="prolabs-status-dot" aria-hidden="true" />
          <span>
            {isVi ? "Backend chưa kết nối IPC." : "Backend IPC is offline."}
          </span>
        </div>
      )}

      <div className="prolabs-live-grid">
        <div className="prolabs-live-tile">
          <span className="prolabs-live-kicker">{isVi ? "Động cơ Sidecar" : "Sidecar Engine"}</span>
          <strong>{sidecarReady ? `v${health.dataforgeVersion || "1.5.1"}` : (isVi ? "Ngoại tuyến" : "Offline")}</strong>
          <small>
            {sidecarReady
              ? (isVi ? `Số công cụ MCP sẵn sàng · ${mcpToolsCount ?? "—"}` : `Available MCP tools · ${mcpToolsCount ?? "—"}`)
              : (isVi ? "Chưa phản hồi" : "Unreachable")}
          </small>
        </div>
        <div className="prolabs-live-tile">
          <span className="prolabs-live-kicker">Live IPC · MCP Server</span>
          <strong>{liveIpc?.active ? `Port :${liveIpc.port}` : (isVi ? "Chưa bật" : "Inactive")}</strong>
          <small>{liveIpc?.autoFollow ? "Auto-follow ON" : "Auto-follow OFF"}</small>
        </div>
        <div className="prolabs-live-tile">
          <span className="prolabs-live-kicker">{isVi ? "Kho khóa Keychain" : "OS Keychain Secrets"}</span>
          <strong>
            {secrets
              ? `${secrets.slots.filter((s) => s.present).length}/${secrets.slots.length} ${isVi ? "khóa đã lưu" : "slots saved"}`
              : "—"}
          </strong>
          <small>{secrets?.backend || (isVi ? "Chưa kiểm tra" : "Not probed")}</small>
        </div>
        <div className="prolabs-live-tile">
          <span className="prolabs-live-kicker">{isVi ? "Hạ tầng Cloud GPU" : "Cloud GPU Compute"}</span>
          <strong>{colabStatus?.connected ? "Colab Connected" : colabStatus?.kaggle?.configured ? "Kaggle Ready" : (isVi ? "Cục bộ / Chưa nối" : "Local / Unlinked")}</strong>
          <small>{colabStatus?.execution_mode || "local"}</small>
        </div>
      </div>

      <div className="notebook-tabs" role="tablist" aria-label={isVi ? "Phân hệ Pro Labs" : "Pro Labs Tabs"} style={{ marginBottom: 16 }}>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "labs"}
          className={`notebook-tab${activeTab === "labs" ? " is-active" : ""}`}
          onClick={() => setActiveTab("labs")}
        >
          {isVi ? `Labs Hub · ${labs.length} Module (App + MCP)` : `Labs Hub · ${labs.length} Modules (App + MCP)`}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "multiworker"}
          className={`notebook-tab${activeTab === "multiworker" ? " is-active" : ""}`}
          onClick={() => setActiveTab("multiworker")}
        >
          {isVi ? "Multi-Worker & Lease" : "Multi-Worker & Lease"}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "sandbox"}
          className={`notebook-tab${activeTab === "sandbox" ? " is-active" : ""}`}
          onClick={() => setActiveTab("sandbox")}
        >
          {isVi ? "Agent Sandbox & Policy" : "Agent Sandbox & Policy"}
        </button>
      </div>

      {activeTab === "labs" && (
        <div>
          {labs.length === 0 ? (
            <section className="prolabs-card" role="status">
              <div className="prolabs-card-head">
                <h2>{isVi ? "Chưa tải được danh sách 12 Labs" : "12 Labs catalog not loaded"}</h2>
                <button
                  type="button"
                  className="secondary-action"
                  disabled={checking}
                  onClick={() => void refreshCapability()}
                >
                  {checking
                    ? (isVi ? "Đang kiểm tra…" : "Checking…")
                    : (isVi ? "Thử tải lại" : "Retry load")}
                </button>
              </div>
              <p className="prolabs-card-body">
                {sidecarReady
                  ? (isVi
                    ? "Backend đã kết nối nhưng chưa trả về danh mục module Labs. Bấm Thử tải lại để đồng bộ."
                    : "Backend is connected, but no Labs modules were returned. Click Retry load to sync.")
                  : (isVi
                    ? "Cần kết nối DataForge Sidecar Engine để nạp 12 module Labs (App + MCP). Hãy đảm bảo sidecar đang chạy rồi bấm Thử tải lại."
                    : "Connect to the DataForge Sidecar Engine to load the 12 Labs modules (App + MCP), then click Retry load.")}
              </p>
            </section>
          ) : (
            <div className="prolabs-grid">
              {labs.map((mod) => {
                const isSelected = mod.id === selectedLab;
                return (
                  <article
                    key={mod.id}
                    className={`prolabs-card${isSelected ? " is-active" : ""}`}
                    style={{ cursor: "pointer", borderColor: isSelected ? "var(--accent)" : undefined }}
                    onClick={() => {
                      setSelectedLab(mod.id);
                      setLabAction(mod.actions?.[0] || "inspect");
                      setLabParamsJson("{}");
                      setLabResult(null);
                      setLabError(null);
                    }}
                  >
                    <div className="prolabs-card-head">
                      <h2>{isVi ? mod.name_vi : mod.name}</h2>
                      <span className="prolabs-badge" style={{ color: "var(--accent)" }}>
                        {mod.available ? "App + MCP" : (isVi ? "Chưa khả dụng" : "Unavailable")}
                      </span>
                    </div>
                    <p className="prolabs-card-body">{isVi ? mod.description_vi : mod.description}</p>
                    <div className="prolabs-card-meta">
                      <code>{mod.mcp_tool}(action="{mod.mcp_action}")</code>
                    </div>
                  </article>
                );
              })}
            </div>
          )}

          {activeLabMeta && (
            <section className="prolabs-card" style={{ marginTop: 16 }}>
              <div className="prolabs-card-head">
                <h2>
                  {isVi ? "Chạy trực tiếp: " : "Run live: "}
                  {isVi ? activeLabMeta.name_vi : activeLabMeta.name}
                </h2>
                <code>{activeLabMeta.mcp_tool} · {activeLabMeta.id}</code>
              </div>
              {labAction !== "inspect" && activeLabMeta.param_hint && (
                <small>{isVi ? "Trường JSON" : "JSON fields"} · {activeLabMeta.param_hint}</small>
              )}
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center", marginTop: 10 }}>
                <select
                  aria-label="Lab action"
                  value={labAction}
                  onChange={(e) => setLabAction(e.target.value)}
                  className="text-input"
                  style={{ maxWidth: 220 }}
                >
                  {(activeLabMeta.actions?.length ? activeLabMeta.actions : ["status"]).map((act) => (
                    <option key={act} value={act}>{act}</option>
                  ))}
                </select>
                <input
                  type="text"
                  className="text-input"
                  style={{ flex: 1, minWidth: 220 }}
                  value={labParamsJson}
                  onChange={(e) => setLabParamsJson(e.target.value)}
                  placeholder="{}"
                  aria-label="Lab params JSON"
                />
                <button
                  type="button"
                  className="primary-action"
                  disabled={!sidecarReady || labBusy || !activeLabMeta.available}
                  onClick={() => void runLabModule(activeLabMeta.id, labAction)}
                >
                  {labBusy ? (isVi ? "Đang chạy…" : "Running…") : (isVi ? "Thực thi" : "Run")}
                </button>
              </div>
              {labError && <p className="field-error" style={{ marginTop: 8 }}>{labError}</p>}
              {labResult && (
                <pre style={{ marginTop: 10, maxHeight: 280, overflow: "auto", fontSize: 12 }}>
                  {JSON.stringify(labResult, null, 2)}
                </pre>
              )}
            </section>
          )}
        </div>
      )}

      {activeTab === "multiworker" && (
        <section className="prolabs-card">
          <div className="prolabs-card-head">
            <h2>{isVi ? "Trạng thái Multi-Worker & Lease" : "Multi-Worker & Lease Status"}</h2>
            <button
              type="button"
              className="secondary-action"
              disabled={!sidecarReady || mwBusy}
              onClick={() => void refreshMultiworker()}
            >
              {mwBusy ? (isVi ? "Đang tải…" : "Loading…") : (isVi ? "Cập nhật" : "Refresh")}
            </button>
          </div>
          <p className="prolabs-card-body">
            {isVi
              ? "Đồng bộ với MCP dataforge_pro(action=\"multiworker_status\") · tác vụ gần đây trên máy này."
              : "Synced with MCP dataforge_pro(action=\"multiworker_status\") · recent local jobs."}
          </p>
          <pre style={{ marginTop: 10, maxHeight: 320, overflow: "auto", fontSize: 12 }}>
            {JSON.stringify(multiworkerData ?? { status: "idle" }, null, 2)}
          </pre>
        </section>
      )}

      {activeTab === "sandbox" && (
        <section className="prolabs-card">
          <div className="prolabs-card-head">
            <h2>{isVi ? "Agent Sandbox & Policy (Default-Deny)" : "Agent Sandbox & Policy (Default-Deny)"}</h2>
            <button
              type="button"
              className="secondary-action"
              disabled={!sidecarReady || sandboxBusy}
              onClick={() => void refreshSandbox()}
            >
              {sandboxBusy ? (isVi ? "Đang tải…" : "Loading…") : (isVi ? "Tải lại Policy & Audit" : "Reload Policy & Audit")}
            </button>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center", marginTop: 10 }}>
            <input
              type="text"
              className="text-input"
              style={{ flex: 1, minWidth: 240 }}
              value={sandboxCmd}
              onChange={(e) => setSandboxCmd(e.target.value)}
              placeholder="python3 --version"
              aria-label="Sandbox command"
            />
            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <input
                type="checkbox"
                checked={sandboxAllowExec}
                onChange={(e) => setSandboxAllowExec(e.target.checked)}
              />
              {isVi ? "Cho phép thực thi thật" : "Allow live exec"}
            </label>
            <button
              type="button"
              className="primary-action"
              disabled={!sidecarReady || sandboxBusy}
              onClick={() => void runSandboxCommand()}
            >
              {isVi ? "Kiểm tra / Chạy Sandbox" : "Check / Run Sandbox"}
            </button>
          </div>
          {sandboxExecOut && (
            <pre style={{ marginTop: 10, maxHeight: 200, overflow: "auto", fontSize: 12 }}>
              {JSON.stringify(sandboxExecOut, null, 2)}
            </pre>
          )}
          <div className="prolabs-live-grid" style={{ marginTop: 12 }}>
            <div className="prolabs-live-tile">
              <span className="prolabs-live-kicker">Policy (pro.sandbox.policy_get)</span>
              <pre style={{ maxHeight: 180, overflow: "auto", fontSize: 11, marginTop: 6 }}>
                {JSON.stringify(sandboxPolicy ?? {}, null, 2)}
              </pre>
            </div>
            <div className="prolabs-live-tile">
              <span className="prolabs-live-kicker">Audit Receipts (pro.sandbox.audit_list)</span>
              <pre style={{ maxHeight: 180, overflow: "auto", fontSize: 11, marginTop: 6 }}>
                {JSON.stringify(sandboxAudits ?? {}, null, 2)}
              </pre>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
