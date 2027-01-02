import { ResearchTools } from "./ResearchTools";
import { useEffect, useRef, useState } from "react";
import {
  desktopIpc, subscribeResearchRefresh,
  type ClaimFidelitySummary, type ClaimRecord, type ResearchSession,
  type DroppedFileEventPayload,
  type ResearchSourceSelection,
  type ResearchBatch,
  type ResearchBatchSummary,
  type ResearchCompatPlan,
  type ResearchProject,
  type ResearchProjectSummary,
  type ResearchRule,
  type ResearchRun,
} from "./desktopIpc";
import { useI18n } from "./i18n";
import { ExperimentRenderer, SymbolTable } from "./ExperimentRenderer";
import { MathFormula } from "./MathFormula";
import { simulate } from "./researchDemo";
import "./ResearchLabPage.css";

const rules: ResearchRule[] = ["highest_score", "complementarity", "uniform"];
const candidates = ["B", "C", "D"] as const;
const sessionDrafts = new Map<string, ResearchProject>();

function classifyClientSourceType(raw: string, picked?: { isDir: boolean }): string {
  if (picked) {
    return picked.isDir ? "local_repo" : "local_file";
  }
  const value = raw.trim();
  if (/^https?:\/\//i.test(value)) {
    try {
      const parsed = new URL(value);
      const host = parsed.hostname.toLowerCase();
      if (host === "arxiv.org" || host.endsWith(".arxiv.org")) return "arxiv";
      if (host === "github.com" || host === "gitlab.com" || host === "bitbucket.org") return "github";
      if (host === "x.com" || host === "www.x.com" || host === "twitter.com" || host === "www.twitter.com") return "x_post";
      if (host === "facebook.com" || host === "www.facebook.com" || host === "m.facebook.com" || host === "fb.com" || host === "fb.watch") return "facebook_post";
      return "web_url";
    } catch {
      return "web_url";
    }
  }
  return /\.[a-z0-9]{1,8}$/i.test(value) ? "local_file" : "local_repo";
}

function isSocialSourceType(sourceType: string): boolean {
  return sourceType === "x_post" || sourceType === "facebook_post";
}

function slugifyProjectId(raw: string, title: string): string {
  const base = (title.trim() || raw.trim().split("/").filter(Boolean).pop() || "paper")
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 40);
  const safe = base || "paper";
  const stamp = Date.now().toString(36).slice(-4);
  return `${safe}-${stamp}`;
}

function Outcome({ run }: { run?: ResearchRun }) {
  const vi = useI18n().language === "vi";
  if (!run) return <p>{vi ? "Chưa chạy" : "Not run yet"}</p>;
  const { rule, selected_candidate, probabilities, per_question } = run.result;
  return (
    <>
      {run.stale && <strong>{vi ? "Dữ liệu đã thay đổi" : "Inputs changed"}</strong>}
      <p className="research-odds">
        {selected_candidate ? (
          <strong>
            {vi ? "Đã chọn" : "Selected"} · {selected_candidate}
          </strong>
        ) : (
          candidates.map((c) => (
            <span key={c}>
              {c} <strong>{probabilities[c] ? Math.round(probabilities[c] * 3) + "/3" : "0"}</strong>
            </span>
          ))
        )}
      </p>
      <table>
        <caption>{vi ? "8 câu hỏi · 1 đúng, 0 sai" : "8 questions · 1 correct, 0 incorrect"}</caption>
        <thead>
          <tr>
            {["#", "A", ...candidates, vi ? "Giải thích" : "Explanation"].map((h) => (
              <th key={h}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {per_question.map((q) => (
            <tr key={q.question}>
              <th scope="row">{q.question}</th>
              {(["A", ...candidates] as const).map((c) => (
                <td key={c} className={q.contributors.includes(c) ? "research-credit" : ""}>
                  {Number(q[c])}
                </td>
              ))}
              <td>
                {rule === "uniform"
                  ? vi
                    ? "Chia đều"
                    : "Equal odds"
                  : rule === "complementarity" && q.A
                    ? vi
                      ? "A đã đúng"
                      : "A already correct"
                    : q.contributors.join(", ") +
                      (rule === "highest_score" ? " +1" : vi ? " bù cho A" : " covers A’s miss")}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

function usePaperHeader(native: boolean, context: {
  id: string; project: ResearchProject | null; onBack: () => void; onRefresh: () => void;
} | { count: number }) {
  const { language, t } = useI18n();
  const vi = language === "vi";
  const opened = "id" in context ? context : null;
  const id = opened?.id ?? "";
  const [activeAgent, setActiveAgent] = useState<ResearchSession>();
  const [lastAgent, setLastAgent] = useState<ResearchSession>();
  const [reconnectingTop, setReconnectingTop] = useState(false);
  const [connectingMcp, setConnectingMcp] = useState(false);
  const [mcpConnectStatus, setMcpConnectStatus] = useState("");
  const [quickExportStatus, setQuickExportStatus] = useState("");

  useEffect(() => {
    if (!native) return;
    let live = true;
    let pending = false;
    async function refreshSessions() {
      if (pending) return;
      pending = true;
      try {
        const { sessions } = await desktopIpc.researchMap(id, { action: "sessions" });
        if (!live) return;
        const matching = (sessions ?? []).filter(s => !id || !s.project_id || s.project_id === id);
        const liveSession = matching.find(s =>
          !s.stale && (s.active ?? ["active", "connected", "online"].includes(s.status?.toLowerCase() ?? "")));
        setActiveAgent(liveSession);
        setLastAgent(liveSession ? undefined : matching.at(-1));
      } catch {
        if (live) {
          setActiveAgent(undefined);
          setLastAgent(undefined);
        }
      } finally {
        pending = false;
      }
    }
    const dispose = subscribeResearchRefresh(refreshSessions);
    void refreshSessions();
    return () => { live = false; dispose(); };
  }, [native, id]);

  async function reconnectTopSession() {
    if (!native || !lastAgent?.session_id) return;
    setReconnectingTop(true);
    setQuickExportStatus("");
    try {
      const updated = await desktopIpc.researchMap(id, {
        action: "session_heartbeat",
        session_id: lastAgent.session_id,
        status: "active",
        current_action: lastAgent.current_action ?? undefined,
      });
      setActiveAgent({
        ...lastAgent,
        ...updated,
        status: updated?.status ?? "active",
        stale: false,
      });
      setLastAgent(undefined);
    } catch {
      setQuickExportStatus(vi ? "Không thể kết nối lại phiên" : "Could not reconnect session");
    } finally {
      setReconnectingTop(false);
    }
  }

  async function connectMcpDirectly() {
    if (!native || connectingMcp) return;
    setConnectingMcp(true);
    setMcpConnectStatus("");
    try {
      const report = await desktopIpc.mcpSetupInstall("all");
      const installed = report.results.filter(item => item.status === "installed").length;
      const errors = report.results.filter(item => item.status === "error");
      if (errors.length > 0) {
        setMcpConnectStatus((vi ? "Lỗi MCP: " : "MCP error: ") + errors.map(e => e.label).join(", "));
      } else if (installed > 0) {
        setMcpConnectStatus(vi ? `Đã đăng ký MCP (${installed} AI)` : `Registered MCP (${installed} AI)`);
      } else {
        setMcpConnectStatus(vi ? "MCP đã đăng ký sẵn" : "MCP already registered");
      }
    } catch {
      setMcpConnectStatus(vi ? "Không thể đăng ký MCP" : "Could not register MCP");
    } finally {
      setConnectingMcp(false);
    }
  }

  async function quickExportSkill() {
    try {
      const folder = await desktopIpc.researchPickSource("folder");
      if (!folder?.isDir) return;
      await desktopIpc.researchMap(id, { action: "skill_export", out_dir: folder.path });
      setQuickExportStatus((vi ? "Đã xuất · " : "Exported · ") + folder.displayName);
    } catch {
      setQuickExportStatus(vi ? "Không thể xuất Paper2Skill" : "Paper2Skill export failed");
    }
  }


  const hasAgentConnection = Boolean(activeAgent || lastAgent);
  const kind = activeAgent?.client_kind?.toUpperCase() || "MCP/CLI";
  const status = activeAgent
    ? [opened ? (vi ? "Agent đã kết nối " : "Connected ") + kind : t("paper2exec.connected"),
        activeAgent.agent_name, !opened && activeAgent.current_action].filter(Boolean).join(" · ")
    : (vi ? "Chờ Agent" : "Waiting for Agent") + " · MCP";
  const header = (
    <header className="paper2exec-header">
      <div>
        <div className="paper2exec-project-meta">
          <h2>Paper2Exec</h2>
          <span className="paper2exec-pill">schema v{opened?.project?.map.schema_version ?? "2.0"}</span>
          <span className="paper2exec-pill">{"count" in context
            ? context.count + (vi ? " dự án" : context.count === 1 ? " project" : " projects")
            : id + (context.project ? " · r" + context.project.revision : "")}</span>
          <span className="paper2exec-pill">{vi ? "Không tự chạy mã khi nhập gói" : "Never auto-executes on import"}</span>
        </div>
      </div>
      <div className="paper2exec-project-meta">
        <button type="button" className="secondary-action paper2exec-agent" data-live={!!activeAgent}
          aria-description={status}
          disabled={connectingMcp}
          title={vi ? "Bấm để tự động đăng ký MCP ngay" : "Click to auto-register MCP now"}
          onClick={() => void connectMcpDirectly()}>
          <span aria-hidden="true">{activeAgent ? "● " : "○ "}</span>{status}
        </button>
        {mcpConnectStatus && <span role="status">{mcpConnectStatus}</span>}
        {!activeAgent && lastAgent?.session_id && native && (
          <button type="button" className="secondary-action" disabled={reconnectingTop}
            title={lastAgent.agent_name} onClick={() => void reconnectTopSession()}>
            {reconnectingTop ? (vi ? "Đang kết nối lại…" : "Reconnecting…") : (vi ? "Kết nối lại" : "Reconnect")}
          </button>
        )}
        {opened && <>
          <button type="button" className="secondary-action" onClick={() =>
            window.dispatchEvent(new CustomEvent("dataforge:open-agent-cli", { detail: { projectId: id } }))
          }>{t("panel.agentCli")}</button>
          <button type="button" className="primary-action" disabled={!native || !opened.project}
            onClick={() => void quickExportSkill()}>{t("paper2exec.exportSkill")}</button>
          <button type="button" className="secondary-action" onClick={opened.onBack}>← {t("paper2exec.backToImport")}</button>
          <button type="button" className="secondary-action" onClick={opened.onRefresh}>{t("paper2exec.refreshBtn")}</button>
        </>}
        {quickExportStatus && <span role="status">{quickExportStatus}</span>}
      </div>
    </header>
  );
  return { header, hasAgentConnection };
}

type ResearchLabProps = {
  ready?: boolean;
  isDraggingFile?: boolean;
  pendingResearchDrop?: { nonce: number; payload: DroppedFileEventPayload } | null;
  onResearchDropHandled?: () => void;
};

type PickedResearchSource = ResearchSourceSelection & { nameOnly?: boolean };

export function ResearchLabPage({
  ready = false, isDraggingFile, pendingResearchDrop, onResearchDropHandled,
}: ResearchLabProps) {
  const { language, t } = useI18n();
  const vi = language === "vi";
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  const [generation, reopen] = useState(0);
  const [batchProjectId, setBatchProjectId] = useState("batch-study");
  const [sourceText, setSourceText] = useState("");
  const [pickedSources, setPickedSources] = useState<PickedResearchSource[]>([]);
  const [batchSubmitting, setBatchSubmitting] = useState(false);
  const [batchError, setBatchError] = useState<string | null>(null);
  const [activeBatch, setActiveBatch] = useState<ResearchBatch | null>(null);
  const [savedBatches, setSavedBatches] = useState<ResearchBatchSummary[]>([]);
  const [retryingItemId, setRetryingItemId] = useState<string | null>(null);
  const [compatPlan, setCompatPlan] = useState<ResearchCompatPlan | null>(null);
  const [compatVram, setCompatVram] = useState("");
  const [compatArch, setCompatArch] = useState("");
  const [compatBusy, setCompatBusy] = useState(false);
  const [compatError, setCompatError] = useState<string | null>(null);
  const [titleInput, setTitleInput] = useState("");
  const [socialText, setSocialText] = useState("");
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [savedProjects, setSavedProjects] = useState<ResearchProjectSummary[]>([]);

  const { header } = usePaperHeader(ready && !activeProjectId, { count: savedProjects.length });
  const [localDragOver, setLocalDragOver] = useState(false);
  const consumed = useRef<ResearchLabProps["pendingResearchDrop"]>(null);
  const selectionRequest = useRef(0);

  function appendPickedSources(items: PickedResearchSource[]) {
    if (items.length === 0) return;
    setActiveProjectId(null);
    setPickedSources((prev) => {
      const seen = new Set(prev.map((item) => item.path));
      return [...prev, ...items.filter((item) => {
        if (!item.path || seen.has(item.path)) return false;
        seen.add(item.path);
        return true;
      })];
    });
    setImportError(null);
    setBatchError(null);
  }

  async function chooseSources(mode: "files" | "folder" | "drop") {
    const request = ++selectionRequest.current;
    try {
      let selections: ResearchSourceSelection[] = [];
      if (mode === "drop") {
        try {
          selections = await desktopIpc.researchAcceptDroppedAll();
        } catch {
          selections = [];
        }
        if (!Array.isArray(selections) || selections.length === 0) {
          const single = await desktopIpc.researchAcceptDropped();
          if (single) selections = [single];
        }
      } else if (mode === "folder") {
        const folder = await desktopIpc.researchPickSource("folder");
        if (folder) selections = [folder];
      } else {
        selections = await desktopIpc.researchPickSources();
      }
      if (request !== selectionRequest.current) return;
      if (selections.length > 0) {
        appendPickedSources(selections);
      } else if (mode === "drop") {
        setImportError(t("paper2exec.selectionError"));
      }
    } catch {
      if (request === selectionRequest.current) setImportError(t("paper2exec.selectionError"));
    }
  }

  useEffect(() => {
    if (!ready || !pendingResearchDrop || consumed.current === pendingResearchDrop) return;
    consumed.current = pendingResearchDrop;
    setActiveProjectId(null);
    void chooseSources("drop").finally(() => onResearchDropHandled?.());
  }, [ready, pendingResearchDrop, onResearchDropHandled]);

  const textLines = sourceText
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  const validPicked = pickedSources.filter((item) => !item.nameOnly);
  const hasNameOnly = pickedSources.some((item) => item.nameOnly);
  const resolvedSources = (() => {
    const seen = new Set<string>();
    const out: string[] = [];
    for (const item of validPicked) {
      if (!seen.has(item.path)) {
        seen.add(item.path);
        out.push(item.path);
      }
    }
    for (const line of textLines) {
      if (!seen.has(line)) {
        seen.add(line);
        out.push(line);
      }
    }
    return out;
  })();
  const totalCount = resolvedSources.length;
  const detectedMode: "empty" | "single" | "batch" = totalCount >= 2 ? "batch" : totalCount === 1 ? "single" : "empty";
  const singleSource = detectedMode === "single" ? resolvedSources[0] : "";
  const singlePickedMatch = detectedMode === "single"
    ? validPicked.find((item) => item.path === singleSource)
    : undefined;
  const detectedSourceType = detectedMode === "batch"
    ? "batch"
    : singleSource
      ? classifyClientSourceType(singleSource, singlePickedMatch)
      : "web_url";
  const showSocialFallback = detectedMode === "single" && isSocialSourceType(detectedSourceType);

  async function refreshBatches() {
    if (!ready) return;
    try {
      const res = await desktopIpc.researchMap("default", { action: "batch_list" });
      setSavedBatches(res.batches ?? []);
    } catch {
      /* Batch listing is optional for legacy single-paper workspaces. */
    }
  }

  useEffect(() => {
    if (!ready || activeProjectId) return;
    void refreshBatches();
  }, [ready, activeProjectId]);

  async function handleBatchSubmit() {
    const pid = batchProjectId.trim() || "batch-study";
    if (resolvedSources.length === 0) return;
    setBatchSubmitting(true);
    setBatchError(null);
    setImportError(null);
    try {
      const result = await desktopIpc.researchMap(pid, {
        action: "batch_ingest",
        payload: { sources: resolvedSources },
      });
      setActiveBatch(result);
      setPickedSources([]);
      setSourceText("");
      await refreshBatches();
      await loadCompatPlan(result.project_id);
    } catch (err) {
      setBatchError(err instanceof Error ? err.message : t("paper2exec.batchError"));
    } finally {
      setBatchSubmitting(false);
    }
  }

  async function loadCompatPlan(pid: string) {
    setCompatError(null);
    try {
      const plan = await desktopIpc.researchMap(pid, { action: "compat_get" });
      setCompatPlan(plan);
      setCompatVram(plan.constraints.vram_budget_gb != null ? String(plan.constraints.vram_budget_gb) : "");
      setCompatArch((plan.constraints.target_architecture_components ?? []).join(", "));
    } catch {
      setCompatPlan(null);
    }
  }

  async function handleCompatRerun(event: React.FormEvent) {
    event.preventDefault();
    if (!activeBatch || !compatPlan) return;
    setCompatBusy(true);
    setCompatError(null);
    try {
      const parsedVram = compatVram.trim() === "" ? null : Number(compatVram.trim());
      if (parsedVram !== null && (!Number.isFinite(parsedVram) || parsedVram < 0)) {
        setCompatError(t("paper2exec.compatError"));
        return;
      }
      const archList = compatArch
        .split(",")
        .map((part) => part.trim())
        .filter(Boolean);
      const updated = await desktopIpc.researchMap(activeBatch.project_id, {
        action: "compat_constraints",
        expected_revision: compatPlan.revision,
        payload: {
          ...compatPlan.constraints,
          vram_budget_gb: parsedVram,
          target_architecture_components: archList,
        },
      });
      setCompatPlan(updated);
    } catch (err) {
      setCompatError(err instanceof Error ? err.message : t("paper2exec.compatError"));
    } finally {
      setCompatBusy(false);
    }
  }

  async function handleBatchOpen(pid: string) {
    setBatchError(null);
    try {
      const loaded = await desktopIpc.researchMap(pid, { action: "batch_get" });
      setActiveBatch(loaded);
      setBatchProjectId(pid);
      await loadCompatPlan(pid);
    } catch (err) {
      setBatchError(err instanceof Error ? err.message : t("paper2exec.batchError"));
    }
  }

  async function handleBatchRetry(itemId: string) {
    if (!activeBatch) return;
    setRetryingItemId(itemId);
    setBatchError(null);
    try {
      const updated = await desktopIpc.researchMap(activeBatch.project_id, {
        action: "batch_retry",
        item_id: itemId,
        expected_revision: activeBatch.revision,
      });
      setActiveBatch(updated);
      await refreshBatches();
      await loadCompatPlan(activeBatch.project_id);
    } catch (err) {
      setBatchError(err instanceof Error ? err.message : t("paper2exec.batchError"));
    } finally {
      setRetryingItemId(null);
    }
  }

  useEffect(() => {
    if (!ready || activeProjectId) return;
    let live = true;
    const refresh = () => desktopIpc
      .researchMap("", { action: "list" })
      .then((res) => {
        if (live && Array.isArray(res?.projects)) {
          setSavedProjects(res.projects);
        }
      })
      .catch(() => {
        if (live) setSavedProjects([]);
      });
    void refresh();
    const dispose = subscribeResearchRefresh(refresh);
    return () => {
      live = false;
      dispose();
    };
  }, [ready, activeProjectId]);

  async function handleUnifiedSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (hasNameOnly || importing || batchSubmitting) return;
    if (detectedMode === "batch") {
      await handleBatchSubmit();
      return;
    }
    const trimmed = singleSource.trim();
    if (!trimmed) return;
    setImporting(true);
    setImportError(null);
    setBatchError(null);
    const id = slugifyProjectId(trimmed, titleInput);
    const title = titleInput.trim() || undefined;
    const text = showSocialFallback && socialText.trim() ? socialText.trim() : undefined;

    try {
      if (ready) {
        const created = await desktopIpc.researchMap(id, {
          action: "ingest",
          source: trimmed,
          ...(title ? { title } : {}),
          ...(text ? { text } : {}),
        });
        sessionDrafts.set(id, created);
      } else {
        const isUrl = /^https?:\/\//i.test(trimmed);
        const draft: ResearchProject = {
          id,
          revision: 1,
          runs: [],
          map: {
            title: title || trimmed,
            executable: false,
            draft_status: "needs_review",
            findings: {
              source_type: detectedSourceType,
              requires_agent_compile: true,
              has_code: detectedSourceType === "github" || detectedSourceType === "local_repo",
              missing_code: detectedSourceType !== "github" && detectedSourceType !== "local_repo",
              security_flags: [],
              unmatched_claims: [],
              ...(showSocialFallback && !text
                ? { social_content_hint: t("paper2exec.socialHint") }
                : {}),
            },
            sources: isUrl
              ? [{ title: title || trimmed, url: trimmed, section: "", equation: "", code_ref: "", notes: text || "" }]
              : [],
          },
          branches: {
            main: {
              id: "main",
              name: title || trimmed,
              parent_branch_id: null,
              parameters: {},
            },
          },
        };
        sessionDrafts.set(id, draft);
      }
      setActiveProjectId(id);
      setPickedSources([]);
      setSourceText("");
      setTitleInput("");
      setSocialText("");
      reopen((g) => g + 1);
    } catch (err) {
      setImportError(err instanceof Error ? err.message : vi ? "Không thể nhập nguồn này." : "Failed to import source.");
    } finally {
      setImporting(false);
    }
  }

  return (
    <div className="research-lab">
      {!activeProjectId ? (
        <>
          {header}
          <section className="paper2exec-card" data-testid="paper2exec-unified-import" aria-labelledby="paper2exec-import-title">
            <div className="paper2exec-project-meta" style={{ justifyContent: "space-between", alignItems: "baseline" }}>
              <h3 id="paper2exec-import-title">{vi ? "Nạp bài báo đa nguồn" : "Multi-source paper import"} (PDF / arXiv / GitHub)</h3>
              <span className="paper2exec-sources">{t("paper2exec.supportedSources")}</span>
            </div>

            <div
              className={`paper2exec-dropzone${isDraggingFile || localDragOver ? " is-dragging" : ""}`}
              onDragOver={(event) => {
                event.preventDefault();
                setLocalDragOver(true);
              }}
              onDragLeave={() => setLocalDragOver(false)}
              onDrop={(event) => {
                event.preventDefault();
                setLocalDragOver(false);
                const files = Array.from(event.dataTransfer.files) as Array<File & { path?: string }>;
                if (files.length === 0 || "__TAURI_INTERNALS__" in window) return;
                selectionRequest.current++;
                const mapped: PickedResearchSource[] = files.map((file) => {
                  const dot = file.name.lastIndexOf(".");
                  return {
                    path: file.path || file.name,
                    displayName: file.name,
                    suffix: dot >= 0 ? file.name.slice(dot).toLowerCase() : "",
                    isDir: false,
                    nameOnly: !file.path,
                  };
                });
                appendPickedSources(mapped);
              }}
            >
              {t("paper2exec.dropHint")}
            </div>

            <div className="paper2exec-tabs" style={{ marginTop: "0.6rem" }}>
              <button
                type="button"
                data-testid="paper2exec-pick-files"
                className="secondary-action"
                disabled={!ready || importing || batchSubmitting}
                onClick={() => void chooseSources("files")}
              >
                {t("paper2exec.pickFiles")}
              </button>
              <button
                type="button"
                data-testid="paper2exec-pick-folder"
                className="secondary-action"
                disabled={!ready || importing || batchSubmitting}
                onClick={() => void chooseSources("folder")}
              >
                {t("paper2exec.pickFolder")}
              </button>
              {pickedSources.length > 0 && (
                <span className="paper2exec-status-pill" role="status">
                  {pickedSources.length} {vi ? "tệp / thư mục" : "item(s)"}
                </span>
              )}
            </div>

            {pickedSources.length > 0 && (
              <ul className="paper2exec-project-list" data-testid="paper2exec-picked-list">
                {pickedSources.map((item) => (
                  <li key={item.path}>
                    <div style={{ minWidth: 0, overflowWrap: "anywhere" }}>
                      <span aria-hidden="true">{item.isDir ? "📁 " : "📄 "}</span>
                      <code>{item.displayName}</code>
                      {item.nameOnly && <small>{t("paper2exec.nameOnly")}</small>}
                    </div>
                    <button
                      type="button"
                      className="secondary-action"
                      aria-label={vi ? `Gỡ ${item.displayName}` : `Remove ${item.displayName}`}
                      onClick={() => setPickedSources((prev) => prev.filter((entry) => entry.path !== item.path))}
                    >
                      ×
                    </button>
                  </li>
                ))}
              </ul>
            )}

            <form className="paper2exec-form" onSubmit={(e) => void handleUnifiedSubmit(e)}>
              <label>
                <span>{t("paper2exec.unifiedInputLabel")}</span>
                <textarea
                  rows={3}
                  data-testid="paper2exec-source-input"
                  value={sourceText}
                  onChange={(e) => {
                    selectionRequest.current++;
                    setSourceText(e.target.value);
                    setImportError(null);
                    setBatchError(null);
                  }}
                  placeholder={t("paper2exec.unifiedInputPlaceholder")}
                  disabled={importing || batchSubmitting}
                />
              </label>

              {detectedMode === "single" && (
                <label>
                  <span>{t("paper2exec.titleLabel")}</span>
                  <input
                    type="text"
                    value={titleInput}
                    onChange={(e) => setTitleInput(e.target.value)}
                    placeholder={t("paper2exec.titlePlaceholder")}
                    disabled={importing}
                  />
                </label>
              )}

              {showSocialFallback && (
                <>
                  <label>
                    <span>{t("paper2exec.socialTextLabel")}</span>
                    <textarea
                      rows={4}
                      value={socialText}
                      onChange={(e) => setSocialText(e.target.value)}
                      placeholder={t("paper2exec.socialTextPlaceholder")}
                      disabled={importing}
                    />
                  </label>
                  <small className="paper2exec-hint">{t("paper2exec.socialHint")}</small>
                </>
              )}

              {detectedMode === "batch" && (
                <>
                  <label>
                    <span>{t("paper2exec.batchProjectLabel")}</span>
                    <input
                      type="text"
                      data-testid="paper2exec-batch-project-id"
                      value={batchProjectId}
                      onChange={(e) => setBatchProjectId(e.target.value)}
                      disabled={batchSubmitting}
                    />
                  </label>
                  <small className="paper2exec-hint">{t("paper2exec.batchOfflineNote")}</small>
                </>
              )}

              {(importError || batchError) && (
                <p role="alert" className="paper2exec-error">
                  {importError || batchError}
                </p>
              )}

              <div className="research-controls">
                <button
                  type="submit"
                  data-testid="paper2exec-import-submit"
                  className="primary-action"
                  disabled={
                    totalCount === 0 ||
                    importing ||
                    batchSubmitting ||
                    hasNameOnly ||
                    (detectedMode === "batch" && !ready)
                  }
                >
                  {importing
                    ? t("paper2exec.importing")
                    : batchSubmitting
                      ? t("paper2exec.batchSubmitting")
                      : detectedMode === "batch"
                        ? t("paper2exec.importBatchCount", { count: totalCount })
                        : t("paper2exec.importBtn")}
                </button>
                {detectedMode !== "empty" && (
                  <span className="paper2exec-status-pill" data-testid="paper2exec-detected-mode" role="status">
                    {detectedMode === "batch"
                      ? t("paper2exec.detectedBatch", { count: totalCount })
                      : t("paper2exec.detectedSingle", { type: detectedSourceType })}
                  </span>
                )}
              </div>
            </form>
          </section>

          {(activeBatch || savedBatches.length > 0) && (
            <section className="paper2exec-card" data-testid="paper2exec-batch-list" aria-labelledby="paper2exec-batch-heading">
              <h3 id="paper2exec-batch-heading">{t("paper2exec.batchTitle")}</h3>
              {savedBatches.length > 0 && (
                <div className="paper2exec-tabs">
                  {savedBatches.map((b) => (
                    <button
                      key={b.project_id}
                      type="button"
                      className={`secondary-action${activeBatch?.project_id === b.project_id ? " is-active" : ""}`}
                      onClick={() => void handleBatchOpen(b.project_id)}
                    >
                      {b.project_id} ({b.summary.total})
                    </button>
                  ))}
                </div>
              )}
              {activeBatch ? (
                <>
                  <p className="paper2exec-sub">
                    {t("paper2exec.batchSummary", {
                      total: activeBatch.summary.total,
                      ingested: activeBatch.summary.ingested,
                      pending: activeBatch.summary.pending_fetch,
                      dup: activeBatch.summary.duplicate,
                      failed: activeBatch.summary.failed + activeBatch.summary.corrupt + activeBatch.summary.unreadable,
                    })}
                  </p>
                  {activeBatch.items.length === 0 ? (
                    <p className="paper2exec-sub">{t("paper2exec.batchEmpty")}</p>
                  ) : (
                    <ul className="paper2exec-project-list">
                      {activeBatch.items.map((item) => (
                        <li key={item.item_id} data-testid={`batch-item-${item.item_id}`}>
                          <div style={{ minWidth: 0, overflowWrap: "anywhere" }}>
                            <strong>{item.display_name}</strong>{" "}
                            <code>v{item.version}</code>{" "}
                            {item.content_sha256 && <code>{item.content_sha256.slice(0, 10)}</code>}
                            <div><small>{item.source_kind} · {item.source_ref}</small></div>
                            {item.group_status === "needs_review" && (
                              <div><small><strong>{t("paper2exec.batchNeedsReview")}</strong>{item.group_note ? ` — ${item.group_note}` : ""}</small></div>
                            )}
                            {item.attachments.length > 0 && (
                              <div><small>📎 {item.attachments.map((a) => `${a.kind}:${a.ref}`).join(", ")}</small></div>
                            )}
                            {item.error && <div role="alert"><small>{item.error}</small></div>}
                            {item.warnings.length > 0 && item.warnings[0] !== item.error && (
                              <div><small>{item.warnings[0]}</small></div>
                            )}
                          </div>
                          <span
                            className="paper2exec-status-pill"
                            data-state={item.status === "ingested" ? "VERIFIED" : item.status === "duplicate" || item.status === "pending_fetch" ? "SPEC_LOCKED" : "STALE_OR_FAILED"}
                          >
                            {item.status}
                          </span>
                          {(item.status === "failed" || item.status === "corrupt" || item.status === "unreadable") && (
                            <button
                              type="button"
                              className="secondary-action"
                              data-testid={`batch-retry-${item.item_id}`}
                              disabled={retryingItemId === item.item_id}
                              onClick={() => void handleBatchRetry(item.item_id)}
                            >
                              {t("paper2exec.batchRetry")}
                            </button>
                          )}
                        </li>
                      ))}
                    </ul>
                  )}
                </>
              ) : (
                <p className="paper2exec-sub">{t("paper2exec.batchEmpty")}</p>
              )}
              {activeBatch && (
                <div data-testid="paper2exec-compat-section" style={{ marginTop: "1rem", borderTop: "1px solid var(--border, #d8dee6)", paddingTop: "0.75rem" }}>
                  <h4>{t("paper2exec.compatTitle")}</h4>
                  {compatPlan ? (
                    <>
                      <p className="paper2exec-sub" data-testid="paper2exec-compat-summary">
                        {t("paper2exec.compatSummary", {
                          methods: compatPlan.summary.total_methods ?? compatPlan.methods.length,
                          evaluated: compatPlan.summary.evaluated_groups ?? compatPlan.groups.length,
                          skipped: compatPlan.summary.not_evaluated_groups ?? compatPlan.not_evaluated_groups.length,
                          conflicts: (compatPlan.summary.incompatible ?? 0) + (compatPlan.summary.resource_exceeded ?? 0) + (compatPlan.summary.not_applicable ?? 0) + (compatPlan.summary.duplicate_method ?? 0),
                          uncertain: compatPlan.summary.uncertain ?? 0,
                          stale: compatPlan.summary.stale ?? 0,
                        })}
                      </p>
                      <form className="paper2exec-form" onSubmit={(e) => void handleCompatRerun(e)} style={{ marginBottom: "0.75rem" }}>
                        <label>
                          <span>{t("paper2exec.compatVramLabel")}</span>
                          <input
                            type="text"
                            data-testid="paper2exec-compat-vram"
                            value={compatVram}
                            onChange={(e) => setCompatVram(e.target.value)}
                            placeholder="16"
                            disabled={compatBusy}
                          />
                        </label>
                        <label>
                          <span>{t("paper2exec.compatArchLabel")}</span>
                          <input
                            type="text"
                            data-testid="paper2exec-compat-arch"
                            value={compatArch}
                            onChange={(e) => setCompatArch(e.target.value)}
                            placeholder="attention, embeddings, lora"
                            disabled={compatBusy}
                          />
                        </label>
                        {compatError && <p role="alert" className="paper2exec-error">{compatError}</p>}
                        <div className="research-controls">
                          <button type="submit" className="secondary-action" data-testid="paper2exec-compat-rerun" disabled={compatBusy}>
                            {t("paper2exec.compatRerun")}
                          </button>
                        </div>
                      </form>
                      <ul className="paper2exec-project-list">
                        {compatPlan.groups.map((group) => (
                          <li key={group.group_id} data-testid={`compat-group-${group.group_id}`}>
                            <div style={{ minWidth: 0, overflowWrap: "anywhere" }}>
                              <strong>{group.methods.join(" + ")}</strong>{" "}
                              <code>vram:{group.resources.vram_gb}GB</code>
                              {group.recommended_order.length > 1 && (
                                <div><small>{t("paper2exec.compatOrder")}: {group.recommended_order.join(" → ")}</small></div>
                              )}
                              {group.minimal_failing_subset.length > 0 && (
                                <div><small><strong>{t("paper2exec.compatMinFail")}:</strong> {group.minimal_failing_subset.join(", ")}</small></div>
                              )}
                              {group.stale && (
                                <div><small><strong>{t("paper2exec.compatStaleNote")}</strong></small></div>
                              )}
                              {group.reasons.map((r, idx) => (
                                <div key={`${group.group_id}-r-${idx}`}><small>{r.message}</small></div>
                              ))}
                              {group.uncertain_notes.map((u, idx) => (
                                <div key={`${group.group_id}-u-${idx}`}><small>{u.message}</small></div>
                              ))}
                            </div>
                            <span
                              className="paper2exec-status-pill"
                              data-state={
                                group.verdict === "compatible" || group.verdict === "compatible_sequential"
                                  ? "VERIFIED"
                                  : group.verdict === "uncertain"
                                    ? "SPEC_LOCKED"
                                    : "STALE_OR_FAILED"
                              }
                            >
                              {group.verdict}
                            </span>
                          </li>
                        ))}
                      </ul>
                      {compatPlan.not_evaluated_groups.length > 0 && (
                        <p className="paper2exec-sub" data-testid="compat-skipped-note">
                          {t("paper2exec.compatSkipped", { count: compatPlan.not_evaluated_groups.length })}
                        </p>
                      )}
                    </>
                  ) : (
                    <p className="paper2exec-sub">{t("paper2exec.compatEmpty")}</p>
                  )}
                </div>
              )}
            </section>
          )}

          <div className="paper2exec-tui-grid">
            <div className="paper2exec-phase-panels">
              <section className="paper2exec-card" aria-labelledby="paper2exec-saved-title">
                <h3 id="paper2exec-saved-title">{vi ? "Dự án Paper2Exec đã lưu" : "Saved Paper2Exec projects"}</h3>
                {!savedProjects.length && <p className="paper2exec-sub">{vi ? "Chưa có dự án. Nạp bài báo ở trên để bắt đầu." : "No projects yet. Import a paper above to get started."}</p>}
                {!!savedProjects.length && <ul className="paper2exec-project-list">
                  {savedProjects.map((item) => (
                    <li key={item.id}>
                      <div>
                        <strong>{item.title}</strong>
                        <code>{item.id}</code>
                      </div>
                      {item.source_type && <span className="paper2exec-pill">{item.source_type}</span>}
                      <span className="paper2exec-status-pill" data-state={item.draft_status === "verified" ? "VERIFIED" : "UNVERIFIED"}>
                        {item.draft_status === "verified" ? "VERIFIED" : item.executable ? "EXECUTABLE" : "NEEDS_REVIEW"}
                      </span>
                      <button
                        type="button"
                        className="secondary-action"
                        onClick={() => {
                          setActiveProjectId(item.id);
                          reopen((g) => g + 1);
                        }}
                      >
                        {t("paper2exec.openExisting")}
                      </button>
                    </li>
                  ))}
                </ul>}
              </section>
            </div>
            <LandingSidebar />
          </div>
        </>
      ) : (
        <Experiment
          key={JSON.stringify([ready, activeProjectId, generation])}
          ready={ready}
          id={activeProjectId}
          onBack={() => setActiveProjectId(null)}
          onRefresh={() => reopen(g => g + 1)}
        />
      )}
    </div>
  );
}

function Experiment({ ready, id, onBack, onRefresh }: { ready: boolean; id: string; onBack: () => void; onRefresh: () => void }) {
  const { language, t } = useI18n();
  const vi = language === "vi";
  useEffect(() => {
    const publish = (projectId: string | null) => {
      window.dispatchEvent(new CustomEvent("dataforge:active-research-project", { detail: { projectId } }));
    };
    publish(id);
    return () => publish(null);
  }, [id]);
  const cached = sessionDrafts.get(id) ?? null;
  const [project, setProject] = useState<ResearchProject | null>(cached);
  const [native, setNative] = useState(ready);
  const [busy, setBusy] = useState(ready && !cached);
  const [error, setError] = useState(false);
  const [parent, setParent] = useState("main");
  const [active, setActive] = useState("main");
  const [compare, setCompare] = useState("main");
  const [rule, setRule] = useState<ResearchRule>("complementarity");
  const [name, setName] = useState("");
  const [artifactStates, setArtifactStates] = useState<string[]>([]);
  const { header, hasAgentConnection } = usePaperHeader(native, {
    id, project, onBack, onRefresh,
  });

  useEffect(() => {
    if (!ready) return;
    let live = true;
    setBusy(true);
    setError(false);
    desktopIpc
      .researchMap(id, { action: "inspect" })
      .then((p) => {
        if (!live) return;
        if ("missing" in p) {
          if (!cached) setError(true);
          return;
        }
        const initial = p.branches?.main ? "main" : Object.keys(p.branches ?? {})[0];
        if (!p.map || !initial) throw new Error("Invalid research project");
        setProject(p);
        setNative(true);
        setParent(initial);
        setActive(initial);
        setCompare(initial);
        setRule(p.branches[initial].parameters.rule ?? "complementarity");
      })
      .catch(() => {
        if (live && !cached) setError(true);
      })
      .finally(() => {
        if (live) setBusy(false);
      });
    return () => {
      live = false;
    };
  }, [id, ready]);

  useEffect(() => {
    if (!native || busy || !project) return;
    let live = true;
    let seq = 0;
    const dispose = subscribeResearchRefresh(async () => {
      const ticket = ++seq;
      try {
        const next = await desktopIpc.researchMap(id, { action: "inspect" });
        if (!live || ticket !== seq || "missing" in next || !next.map || !next.branches) return;
        if (next.revision < project.revision) return;
        const initial = next.branches.main ? "main" : Object.keys(next.branches)[0];
        if (!initial) return;
        if (!next.branches[active]) setActive(initial);
        if (!next.branches[compare]) setCompare(initial);
        if (!next.branches[parent]) setParent(initial);
        setProject(next);
      } catch { /* A transient disconnect should preserve the current experiment. */ }
    });
    return () => { live = false; dispose(); };
  }, [native, busy, id, project, active, compare, parent]);

  if (busy && !project) return <>{header}<p role="status">{vi ? "Đang tải…" : "Loading…"}</p></>;
  if (error || !project) {
    return (
      <>{header}<p role="alert">
        {vi
          ? "Kiểm tra mã dự án rồi làm mới để tải phiên bản mới nhất."
          : "Check the project ID and refresh to load the latest revision."}
      </p></>
    );
  }

  const { branches, runs, map } = project;
  const spec = project.simulation_spec ?? map.simulation_spec;
  const findings = map.findings;
  const sourceType = findings?.source_type;
  const draft = "draft_status" in map && map.draft_status === "needs_review";
  function cancel(next = parent) {
    setName("");
    setParent(next);
    setRule(branches[next]?.parameters.rule ?? "complementarity");
  }
  function reset() {
    const initial = branches.main ? "main" : Object.keys(branches)[0];
    setActive(initial);
    setCompare(initial);
    cancel(initial);
  }
  async function save(action: "branch" | "run") {
    if (!project) return;
    setBusy(true);
    try {
      let p = project;
      const revision = p.revision;
      if (action === "branch") {
        let serial = revision + 1;
        while (Object.hasOwn(branches, "branch-" + serial)) serial++;
        const key = "branch-" + serial;
        const label = name.trim() || rule;
        p = native
          ? await desktopIpc.researchMap(id, { action, parent, id: key, name: label, rule, revision })
          : {
              ...p,
              revision: revision + 1,
              branches: {
                ...branches,
                [key]: { id: key, parent_branch_id: parent, name: label, parameters: { rule } },
              },
            };
        setActive(key);
        setCompare(parent);
        cancel();
      } else {
        const result = native
          ? await desktopIpc.researchMap(id, { action, branch: active, key: crypto.randomUUID(), revision })
          : {
              revision: revision + 1,
              run: { branch_id: active, stale: false, result: simulate(branches[active].parameters.rule!) },
            };
        p = { ...p, revision: result.revision, runs: [...runs, result.run] };
      }
      sessionDrafts.set(id, p);
      setProject(p);
    } catch {
      setError(true);
    } finally {
      setBusy(false);
    }
  }

  const base = branches[active]?.parent_branch_id ?? active;
  const options = Object.values(branches).map((b) => (
    <option value={b.id} key={b.id}>
      {b.id === "main" ? "main" : b.name + " · " + b.id}
    </option>
  ));
  function panel(key: string, label: string, change: (v: string) => void) {
    const branch = branches[key];
    return (
      <section>
        <label>
          {label}
          <select value={key} onChange={(e) => change(e.target.value)}>
            {options}
          </select>
        </label>
        <h3>{branch.parameters.rule}</h3>
        {branch.parent_branch_id && (
          <p>
            {branch.parent_branch_id} → {key}
          </p>
        )}
        <Outcome run={runs.filter((r) => r.branch_id === key).at(-1)} />
      </section>
    );
  }
  const isV2 = project.map.schema_version === "2.0";
  const claimRefs = project.map.fidelity_refs ?? [];
  const realClaims = claimRefs.filter(c => !(c.claim_id === "review" && c.ui_state === "UNVERIFIED"));
  const hasCompiledArtifact = artifactStates.length > 0;
  const hasVerifiedArtifact = artifactStates.includes("verified");
  const hasPendingArtifact = artifactStates.some(s => s === "awaiting_approval" || s === "approved");

  const stepperSteps = [
    {
      label: vi ? "1. Kết nối Agent" : "1. Connect Agent",
      state: hasAgentConnection || realClaims.length > 0 || hasCompiledArtifact ? "done" : "active",
    },
    {
      label: vi ? "2. Xem nhận định & công thức" : "2. Review claims & math",
      state: hasVerifiedArtifact || hasPendingArtifact
        ? "done"
        : realClaims.length > 0
          ? "active"
          : "pending",
    },
    {
      label: vi ? "3. Phê duyệt & Chạy Sandbox" : "3. Approve & Sandbox",
      state: hasVerifiedArtifact
        ? "done"
        : hasPendingArtifact
          ? "active"
          : "pending",
    },
    {
      label: vi ? "4. Model Studio (tùy chọn)" : "4. Model Studio (optional)",
      state: hasVerifiedArtifact ? "active" : "pending",
    },
  ];

  const nextActionHint = hasVerifiedArtifact
    ? (vi
      ? "Đã xác minh trong sandbox. Bạn có thể xuất Paper2Skill hoặc tiếp tục với Model Studio."
      : "Verified in the sandbox. Export Paper2Skill or continue to Model Studio.")
    : hasPendingArtifact
      ? (vi
        ? "Đã có bản biên dịch chờ duyệt ở mục Phase 3 bên dưới. Hãy kiểm tra nhận định rồi bấm Phê duyệt & Chạy trong Sandbox."
        : "A compiled bundle is ready in Phase 3 below. Review claims, then approve & run in Sandbox.")
      : realClaims.length > 0
        ? (vi
          ? "Mở các thẻ nhận định bên dưới để xem công thức và xử lý sai lệch giữa bài báo và mã nguồn."
          : "Open the claim cards below to review formulas and resolve paper-vs-code discrepancies.")
        : null;

  return (
    <>
      {header}
      {native && project && <ResearchTools key={id} project={id} />}
      <div className="paper2exec-project-meta">
        <small role="status">
          {busy
            ? vi
              ? "Đang tải…"
              : "Working…"
            : native
              ? (vi ? "Không gian" : "Workspace") + " · " + id
              : vi
                ? "Bản thử · chỉ lưu trong phiên"
                : "Demo · saved for this session"}
        </small>
        {sourceType && (
          <span className="paper2exec-sources">{t("paper2exec.sourceTypeBadge", { type: sourceType })}</span>
        )}
        {isV2 && (
          <ol className="paper2exec-stepper" aria-label={vi ? "Quy trình Paper2Exec" : "Paper2Exec workflow"}>
            {stepperSteps.map(step => (
              <li key={step.label} data-step-state={step.state}>
                {step.label}
              </li>
            ))}
          </ol>
        )}
        {isV2 && nextActionHint && <p className="paper2exec-next-hint">{nextActionHint}</p>}
      </div>

      {spec && <ExperimentRenderer key={project.revision} spec={spec} onSimulate={native
        ? params => desktopIpc.researchMap(id, { action: "simulate", algorithm_id: spec.algorithm_id, params })
        : undefined} />}
      {spec ? null : !map.executable ? (
        hasAgentConnection || hasCompiledArtifact ? null : <p>{t("research.paper")}</p>
      ) : (
        <fieldset disabled={busy}>
          <legend>{vi ? "Tạo nhánh thử nghiệm" : "Branch experiment"}</legend>
          <div className="research-controls">
            <label>
              {vi ? "Nhánh cha" : "Parent branch"}
              <select value={parent} onChange={(e) => cancel(e.target.value)}>
                {options}
              </select>
            </label>
            <label>
              {vi ? "Quy tắc chọn" : "Mate-selection rule"}
              <select value={rule} onChange={(e) => setRule(e.target.value as ResearchRule)}>
                {rules.map((r) => (
                  <option key={r}>{r}</option>
                ))}
              </select>
            </label>
            <label>
              {vi ? "Tên nhánh" : "Branch name"}
              <input placeholder={rule} value={name} onChange={(e) => setName(e.target.value)} />
            </label>
            <button className="secondary-action" type="button" onClick={() => save("branch")}>
              {vi ? "Tạo nhánh" : "Create branch"}
            </button>
            <button className="secondary-action" type="button" onClick={() => cancel()}>
              {vi ? "Hủy" : "Cancel"}
            </button>
          </div>
          <p>
            {vi ? "Nhánh mới" : "Draft"} ·{" "}
            <code>
              {branches[parent].parameters.rule} → {rule}
            </code>
          </p>
          <p>
            {vi ? "Xem trước" : "Preview"} · {base} → {active} ·{" "}
            <code>
              {branches[base].parameters.rule} → {branches[active].parameters.rule}
            </code>
          </p>
          <div className="research-controls">
            <button className="primary-action" type="button" onClick={() => save("run")}>
              {vi ? "Chạy" : "Run"} · {active}
            </button>
            <button className="secondary-action" type="button" onClick={reset}>
              {vi ? "Đặt lại" : "Reset"}
            </button>
            <small>CPU · {t("research.result")}</small>
          </div>
          <h3>
            {vi ? "So sánh" : "Compare"} · {branches[active].parameters.rule} →{" "}
            {branches[compare].parameters.rule}
          </h3>
          <div className="research-pair">
            {panel(active, vi ? "Nhánh đang chọn" : "Active branch", setActive)}
            {panel(compare, vi ? "So sánh với" : "Compare to", setCompare)}
          </div>
        </fieldset>
      )}
      <VerificationAndEvalPanels
        project={project}
        native={native}
        onArtifactsChange={setArtifactStates}
      >
        <details className="paper2exec-card" open={!map.executable && !spec && !isV2}>
          <summary>{vi ? "Trích dẫn & bằng chứng nguồn" : "Citations & source evidence"}</summary>
          <strong>{map.sources[0]?.title ?? map.title}</strong>
          {map.sources.length === 0 ? (
            <p>{t("paper2exec.noCitations")}</p>
          ) : (
            map.sources.map((s) => (
              <p key={s.url}>
                {/^https?:\/\//i.test(s.url) ? (
                  <a href={s.url} target="_blank" rel="noreferrer">
                    {s.section ? `§${s.section} ${s.equation}` : s.url}
                  </a>
                ) : (
                  s.title
                )}{" "}
                {s.notes} <code>{s.code_ref}</code>
              </p>
            ))
          )}
          {findings?.pdf_extraction_status && (
            <p>{t("paper2exec.pdfStatus")}: {findings.pdf_extraction_status}
              {findings.extractor && ` · ${findings.extractor}`}</p>
          )}
          {findings?.math_fidelity && <p>{t("paper2exec.mathFidelity")}: {findings.math_fidelity}</p>}
          {findings?.text_extracted === false && (
            <p role="alert"><strong>{t("paper2exec.textNotExtracted")}</strong></p>
          )}
          {findings?.multi_paper_detected && (
            <p role="alert"><strong>{t("paper2exec.multiPaperWarning")}</strong></p>
          )}
          {findings?.ingest_warnings && findings.ingest_warnings.length > 0 && (
            <div className="paper2exec-verify-feedback" data-ok="false" role="alert">
              <p><strong>{t("paper2exec.ingestWarnings")}</strong></p>
              <ul>
                {findings.ingest_warnings.map((warning, idx) => (
                  <li key={`${idx}-${warning}`}>{warning}</li>
                ))}
              </ul>
            </div>
          )}
          {findings?.skipped_files && findings.skipped_files.length > 0 && (
            <div>
              <p><strong>{t("paper2exec.skippedFiles")}:</strong></p>
              <ul>
                {findings.skipped_files.map((item) => (
                  <li key={`${item.path}-${item.reason}`}>
                    <code>{item.path}</code> — {item.reason}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {findings?.unreadable_files && findings.unreadable_files.length > 0 && (
            <div>
              <p><strong>{t("paper2exec.unreadableFiles")}:</strong></p>
              <ul>
                {findings.unreadable_files.map((item) => (
                  <li key={`${item.path}-${item.reason}`}>
                    <code>{item.path}</code> — {item.reason}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {findings?.extraction_hint && <p>{findings.extraction_hint}</p>}
          {findings?.raw_source_sha256 && (
            <p>{t("paper2exec.sourceHash")}: <code>{findings.raw_source_sha256.slice(0, 12)}…</code></p>
          )}
          {draft && <p>{t("paper2exec.draftNeedsAgent")}</p>}
          {findings?.security_flags && findings.security_flags.length > 0 && (
            <p role="alert">
              <strong>{t("paper2exec.securityFlags")}:</strong> {findings.security_flags.join(", ")}
            </p>
          )}
          {findings?.unmatched_claims && findings.unmatched_claims.length > 0 && (
            <p>
              <strong>{t("paper2exec.unmatchedClaims")}:</strong> {findings.unmatched_claims.join(", ")}
            </p>
          )}
        </details>

      </VerificationAndEvalPanels>
    </>
  );
}

type CompileArtifactSummary = {
  artifact_id: string;
  state: string;
  reason_code?: string;
  bundle_sha256?: string;
  verification_receipt_id?: string | null;
};

type VerifyRunResponse = {
  verified?: boolean;
  approval_mode?: string;
  reason_code?: string;
  stdout_sha256?: string;
  receipt?: { id?: string; verdict?: string; stdout_sha256?: string; checks?: Array<{ kind?: string; status?: string }> } | null;
  parsed_output?: { checks?: Record<string, string>; metrics?: Record<string, unknown> } | null;
  test_summary?: { tests_run?: number; passed?: number; failures?: number; errors?: number } | null;
  promoted_claims?: string[];
};

type AutonomyPolicyState = {
  mode: "manual" | "sandbox_auto";
  active: boolean;
  max_timeout_s?: number;
  granted_by?: string | null;
  reason_code?: string;
};

function explainVerifyReason(reasonCode: string | undefined, vi: boolean): string {
  switch (reasonCode) {
    case "verification_checks_failed":
      return vi
        ? "Sandbox đã chạy offline nhưng thiếu hoặc không đạt mục kiểm tra bắt buộc (required_checks). Kiểm tra mã nguồn hoặc yêu cầu Agent biên dịch lại."
        : "Sandbox ran offline, but required_checks were missing or failed. Inspect the bundle or ask the Agent to recompile.";
    case "sandbox_launch_failed":
      return vi
        ? "Không khởi chạy được môi trường sandbox cô lập."
        : "Failed to launch the isolated sandbox.";
    default:
      return reasonCode || (vi ? "Kiểm chứng thất bại." : "Verification failed.");
  }
}

function StudioLink() {
  const vi = useI18n().language === "vi";
  return <button type="button" className="secondary-action paper2exec-studio"
    onClick={() => { window.location.hash = "#/studio"; }}>
    {vi ? "Mở trong Model Studio →" : "Open in Model Studio →"}
  </button>;
}

function LandingSidebar() {
  const vi = useI18n().language === "vi";
  return (
    <div className="paper2exec-phase-panels">
      <section className="paper2exec-card">
        <h3>PHASE 4 · {vi ? "Cầu nối Model Studio" : "Model Studio bridge"}</h3>
        <p className="paper2exec-sub">{vi
          ? "Chuyển các bài báo cần huấn luyện hoặc đo hiệu năng trên GPU thật sang Model Studio."
          : "Use Model Studio to train or benchmark on a real GPU."}</p>
        <StudioLink />
      </section>
    </div>
  );
}

function VerificationAndEvalPanels({
  children,
  project,
  native,
  onArtifactsChange,
}: {
  project: ResearchProject;
  native: boolean;
  children: React.ReactNode;
  onArtifactsChange?: (states: string[]) => void;
}) {
  const { language } = useI18n();
  const vi = language === "vi";
  const [artifacts, setArtifacts] = useState<CompileArtifactSummary[]>([]);
  const [negResults, setNegResults] = useState<Array<{ id: string; summary: string; reason_code: string }>>([]);
  const [p3Open, setP3Open] = useState(true);
  const [p4Open, setP4Open] = useState(true);
  const [smokePassed, setSmokePassed] = useState(false);
  const [target, setTarget] = useState<"local_mps" | "local_ssh" | "colab" | "kaggle">("local_mps");
  const [handoffStatus, setHandoffStatus] = useState("");

  const [approvalStatus, setApprovalStatus] = useState("");
  const [verifyDetail, setVerifyDetail] = useState<VerifyRunResponse | null>(null);
  const [workingArtifact, setWorkingArtifact] = useState<string | null>(null);
  const [autonomy, setAutonomy] = useState<AutonomyPolicyState>({ mode: "manual", active: false });
  const [autonomyBusy, setAutonomyBusy] = useState(false);

  async function refreshArtifacts(isLive = () => true) {
    if (!native) return;
    try {
      const res = await desktopIpc.researchMap(project.id, { action: "compile_get" });
      const data = res as unknown as { artifacts?: CompileArtifactSummary[] };
      if (isLive() && Array.isArray(data.artifacts)) {
        setArtifacts(data.artifacts);
        onArtifactsChange?.(data.artifacts.map(a => a.state));
      }
    } catch {
      // Keep previous list on transient read error
    }
  }

  useEffect(() => {
    if (!native || !p3Open) return;
    let live = true;
    void refreshArtifacts(() => live);
    return () => { live = false; };
  }, [native, p3Open, project.id, project.map]);

  useEffect(() => {
    if (!native || !p4Open) return;
    let live = true;
    desktopIpc.researchMap(project.id, { action: "negative_result_list" })
      .then((res) => {
        const data = res as unknown as { negative_results?: Array<{ id: string; summary: string; reason_code: string }> };
        if (live && Array.isArray(data.negative_results)) setNegResults(data.negative_results);
      })
      .catch(() => undefined);
    return () => { live = false; };
  }, [native, p4Open, project.id, project.map]);

  useEffect(() => {
    if (!native) return;
    let live = true;
    desktopIpc.researchMap(project.id, { action: "autonomy_get" })
      .then((res) => {
        if (!live) return;
        const mode = res?.mode === "sandbox_auto" ? "sandbox_auto" : "manual";
        setAutonomy({
          mode,
          active: res?.active === true && mode === "sandbox_auto",
          max_timeout_s: res?.max_timeout_s,
          granted_by: res?.granted_by ?? null,
          reason_code: res?.reason_code,
        });
      })
      .catch(() => {
        if (live) setAutonomy({ mode: "manual", active: false });
      });
    return () => { live = false; };
  }, [native, project.id]);

  async function toggleAutonomy(next: boolean) {
    if (!native || autonomyBusy) return;
    setAutonomyBusy(true);
    try {
      const res = await desktopIpc.researchMap(project.id, {
        action: "autonomy_set",
        mode: next ? "sandbox_auto" : "manual",
        actor: "desktop-user",
      });
      const mode = res?.mode === "sandbox_auto" ? "sandbox_auto" : "manual";
      setAutonomy({
        mode,
        active: mode === "sandbox_auto" && res?.active !== false,
        max_timeout_s: res?.max_timeout_s,
        granted_by: res?.granted_by ?? null,
        reason_code: res?.reason_code,
      });
    } catch {
      setApprovalStatus(
        vi ? "Không thể cập nhật chính sách tự động duyệt" : "Could not update autonomy policy",
      );
    } finally {
      setAutonomyBusy(false);
    }
  }

  async function runVerify(artifactId: string) {
    const res = await desktopIpc.researchMap(project.id, {
      action: "verify_run",
      artifact_id: artifactId,
    }) as unknown as VerifyRunResponse;
    setVerifyDetail(res);
    setApprovalStatus(
      res.verified
        ? (vi ? "Đã xác minh trong sandbox" : "Verified in sandbox")
        : explainVerifyReason(res.reason_code, vi),
    );
  }

  async function approveAndRun(artifact: CompileArtifactSummary) {
    if (!artifact.bundle_sha256) return;
    setWorkingArtifact(artifact.artifact_id);
    setVerifyDetail(null);
    setApprovalStatus(vi ? "Đang phê duyệt…" : "Approving…");
    try {
      await desktopIpc.researchMap(project.id, {
        action: "approve_bundle",
        artifact_id: artifact.artifact_id,
        bundle_sha256: artifact.bundle_sha256,
        actor: "desktop-user",
      });
      await runVerify(artifact.artifact_id);
    } catch {
      setApprovalStatus(vi ? "Không thể phê duyệt/chạy" : "Approval or run failed");
    } finally {
      await refreshArtifacts();
      setWorkingArtifact(null);
    }
  }

  async function verifyOnly(artifact: CompileArtifactSummary) {
    setWorkingArtifact(artifact.artifact_id);
    setVerifyDetail(null);
    setApprovalStatus(vi ? "Đang chạy trong sandbox…" : "Running in sandbox…");
    try {
      await runVerify(artifact.artifact_id);
    } catch {
      setApprovalStatus(vi ? "Không thể chạy sandbox" : "Sandbox run failed");
    } finally {
      await refreshArtifacts();
      setWorkingArtifact(null);
    }
  }

  async function sendToStudio() {
    setHandoffStatus("");
    try {
      const branch = project.branches.main ? "main" : Object.keys(project.branches)[0] ?? "main";
      await desktopIpc.researchMap(project.id, {
        action: "studio_handoff",
        branch,
        target,
        smoke_report: { all_passed: smokePassed },
      });
      setHandoffStatus(vi ? `Đã tạo gói chuyển sang ${target}` : `Handoff spec created for ${target}`);
    } catch {
      setHandoffStatus(vi ? "Chặn: cần vượt qua 4 smoke-check trước" : "Blocked: 4 smoke checks must pass first");
    }
  }

  const verifyChecks = verifyDetail?.receipt?.checks
    ?? (verifyDetail?.parsed_output?.checks
      ? Object.entries(verifyDetail.parsed_output.checks).map(([kind, status]) => ({ kind, status }))
      : []);

  return (
    <div className="paper2exec-tui-grid">
      <div className="paper2exec-phase-panels">
        <section className="paper2exec-card">
          <h3>{vi ? "Chi tiết nhận định (Claims & Decision Units)" : "Claims & decision units"}</h3>
          <ClaimDetails project={project} native={native} />
        </section>
        <details className="paper2exec-card" open={p3Open} onToggle={(e) => setP3Open(e.currentTarget.open)}>
          <summary>{vi ? "Phê duyệt nguyên tử & OS Sandbox (Phase 3)" : "Atomic Approval & Sandbox (Phase 3)"}</summary>
          {native && (
            <div className="paper2exec-project-meta">
              <label className="paper2exec-checkbox">
                <input
                  type="checkbox"
                  checked={Boolean(autonomy.active && autonomy.mode === "sandbox_auto")}
                  disabled={autonomyBusy}
                  onChange={(e) => void toggleAutonomy(e.target.checked)}
                />
                <span>
                  {vi
                    ? "Tự động duyệt & chạy Sandbox cho Agent (Offline)"
                    : "Agent auto-approve & Sandbox verify (Offline)"}
                </span>
              </label>
              <span
                className="paper2exec-status-pill"
                data-live={Boolean(autonomy.active && autonomy.mode === "sandbox_auto")}
              >
                {autonomy.active && autonomy.mode === "sandbox_auto"
                  ? "Sandbox Auto · Offline"
                  : vi
                    ? "Duyệt thủ công"
                    : "Manual approval"}
              </span>
            </div>
          )}
          <p className="paper2exec-sub">
            {vi
              ? "Mã nguồn do Agent biên dịch phải được bạn ký duyệt 1 lần trước khi chạy offline trong Sandbox cô lập (không có mạng)."
              : "Agent-compiled code requires your single approval signature before running strictly offline in the isolated Sandbox."}
          </p>
          {artifacts.length === 0 ? (
            <p className="paper2exec-sub">{vi ? "Chưa có gói biên dịch chờ duyệt." : "No compiled bundle awaiting approval."}</p>
          ) : artifacts.map((art) => (
            <div key={art.artifact_id} className="paper2exec-artifact-row">
              <div className="paper2exec-project-meta">
                <div>
                  <strong>Bundle · <code>{art.artifact_id}</code></strong>
                  <div className="paper2exec-bundle">
                    allow_network=False
                    {art.bundle_sha256 && <span title={art.bundle_sha256}> · digest {art.bundle_sha256.slice(0, 12)}…</span>}
                    {vi ? " · trạng thái " : " · status "}
                    <span
                      className="paper2exec-status-pill"
                      data-state={
                        art.state === "verified"
                          ? "VERIFIED"
                          : art.state === "stale_or_failed"
                            ? "STALE_OR_FAILED"
                            : art.state === "approved"
                              ? "SPEC_LOCKED"
                              : "UNVERIFIED"
                      }
                    >
                      {art.state}
                    </span>
                  </div>
                </div>
                {art.verification_receipt_id && <span className="paper2exec-badge-good">Receipt: {art.verification_receipt_id}</span>}
                {art.state === "awaiting_approval" && art.bundle_sha256 && (
                  <button
                    type="button"
                    className="primary-action"
                    disabled={workingArtifact === art.artifact_id}
                    onClick={() => void approveAndRun(art)}
                  >
                    {vi ? "Phê duyệt & Chạy trong Sandbox" : "Approve & Run in Sandbox"}
                  </button>
                )}
                {art.state === "approved" && (
                  <button
                    type="button"
                    className="primary-action"
                    disabled={workingArtifact === art.artifact_id}
                    onClick={() => void verifyOnly(art)}
                  >
                    {vi ? "Chạy lại trong Sandbox" : "Run in Sandbox"}
                  </button>
                )}
              </div>
            </div>
          ))}
          {approvalStatus && (
            <div className="paper2exec-verify-feedback" data-ok={verifyDetail?.verified === true} role="status">
              <p>{approvalStatus}</p>
              {verifyChecks.length > 0 && (
                <div className="paper2exec-project-meta">
                  {verifyChecks.map((chk, idx) => (
                    <span
                      key={`${chk.kind ?? idx}`}
                      className={chk.status === "passed" ? "paper2exec-badge-good" : "paper2exec-badge-warn"}
                    >
                      {chk.kind}: {chk.status}
                    </span>
                  ))}
                </div>
              )}
              {verifyDetail?.test_summary && (verifyDetail.test_summary.tests_run ?? 0) > 0 && (
                <div className="paper2exec-project-meta">
                  <span
                    className={
                      (verifyDetail.test_summary.failures ?? 0) === 0
                      && (verifyDetail.test_summary.errors ?? 0) === 0
                        ? "paper2exec-badge-good"
                        : "paper2exec-badge-warn"
                    }
                  >
                    tests: {verifyDetail.test_summary.passed ?? 0}/{verifyDetail.test_summary.tests_run} passed
                  </span>
                </div>
              )}
              {verifyDetail?.stdout_sha256 && (
                <small>SHA-256 stdout: <code>{verifyDetail.stdout_sha256.slice(0, 16)}…</code></small>
              )}
            </div>
          )}
        </details>

        {children}
      </div>
      <div className="paper2exec-phase-panels">
        <details className="paper2exec-card" open={p4Open} onToggle={(e) => setP4Open(e.currentTarget.open)}>
          <summary>{vi ? "Giả thuyết, Kết quả âm & Model Studio (Phase 4)" : "Hypotheses, Negative Results & Studio (Phase 4)"}</summary>
          <p className="paper2exec-sub">
            {vi
              ? "Chỉ cần Phase 4 khi huấn luyện, tinh chỉnh hoặc đo hiệu năng trên GPU thật trong Model Studio. Bài thuần thuật toán có thể dừng sau Phase 3 và xuất Paper2Skill."
              : "Only GPU training, fine-tuning or benchmarking in Model Studio needs Phase 4. Algorithm-only papers can finish at Phase 3 and export Paper2Skill."}
          </p>
          <div className="paper2exec-project-meta">
            <span className="paper2exec-status-pill">{vi ? "Chế độ tính điểm rõ ràng: Macro / Micro" : "Explicit Weighting: Macro / Micro"}</span>
            <label className="paper2exec-checkbox">
              <input type="checkbox" checked={smokePassed} onChange={(e) => setSmokePassed(e.target.checked)} />
              <span>{vi ? "4 smoke-check đã đạt" : "4 pre-GPU smoke checks passed"}</span>
            </label>
          </div>
          <div className="research-controls">
            <select aria-label="Target GPU" value={target} onChange={(e) => setTarget(e.target.value as typeof target)}>
              <option value="local_mps">local_mps</option>
              <option value="local_ssh">local_ssh</option>
              <option value="colab">colab</option>
              <option value="kaggle">kaggle</option>
            </select>
            <button type="button" className="secondary-action" disabled={!native || !smokePassed} onClick={() => void sendToStudio()}>
              {vi ? "Gửi sang Model Studio / Cloud GPU" : "Send to Model Studio / Cloud GPU"}
            </button>
            {handoffStatus && <span role="status">{handoffStatus}</span>}
          </div>
          <StudioLink />
          <h4>{vi ? "Sổ kết quả âm (Negative Results)" : "Negative Results Ledger"}</h4>
          {negResults.length === 0 ? (
            <p className="paper2exec-sub">{vi ? "Chưa ghi nhận kết quả âm hoặc bị loại." : "No negative or dominated results logged yet."}</p>
          ) : (
            <ul>{negResults.map((nr) => <li key={nr.id}><strong>{nr.reason_code}</strong> · {nr.summary}</li>)}</ul>
          )}
        </details>
      </div>
    </div>
  );
}

type MathAnchorItem = {
  id?: string;
  kind?: string;
  raw_tex?: string;
  normalized_text?: string;
  math_fidelity?: string;
  evidence_ids?: string[];
  unparsed_manual?: boolean;
  reason?: string;
};

type HyperparamItem = {
  name?: string;
  value?: unknown;
  provenance?: string;
  notes?: string;
  material?: boolean;
  source_evidence_ids?: string[];
};

type AssumptionItem = {
  id?: string;
  statement?: string;
  status?: string;
  notes?: string;
  evidence_ids?: string[];
};

function unwrapEntries(value: unknown): unknown[] {
  if (Array.isArray(value)) return value;
  if (value && typeof value === "object" && "entries" in value) {
    const inner = (value as { entries?: unknown }).entries;
    if (Array.isArray(inner)) return inner;
  }
  return [];
}

function ProvenanceBadge({ value }: { value: string }) {
  if (value === "inferred_default" || value === "missing_unreported" || value === "agent_inferred" || value === "violated") {
    return <mark>{value}</mark>;
  }
  if (value === "paper_explicit" || value === "repo_verified" || value === "supported") {
    return <span className="paper2exec-badge-good">{value}</span>;
  }
  return <span className="paper2exec-sources">{value}</span>;
}

function MathAnchorsView({ anchors, vi }: { anchors: unknown; vi: boolean }) {
  const list = unwrapEntries(anchors) as MathAnchorItem[];
  if (!list.length) {
    return <p className="paper2exec-empty-note">{vi ? "Chưa trích xuất công thức toán học nào." : "No math anchors extracted yet."}</p>;
  }
  return (
    <div className="paper2exec-math-list">
      {list.map((a, idx) => (
        <article key={a.id ?? idx} className="paper2exec-math-card">
          <div className="paper2exec-math-meta">
            <strong>{a.id || `#${idx + 1}`}</strong>
            {a.kind && <span className="paper2exec-sources">{a.kind}</span>}
            {a.math_fidelity && <span className="paper2exec-sources">{a.math_fidelity}</span>}
            {a.evidence_ids?.map(eid => (
              <span key={eid} className="paper2exec-evidence-pill">{eid}</span>
            ))}
            {a.unparsed_manual && (
              <mark>{vi ? "cần kiểm tra thủ công" : "manual check"}</mark>
            )}
          </div>
          <div className="paper2exec-math-box">
            <MathFormula tex={a.raw_tex} fallback={a.normalized_text} />
          </div>
          {a.reason && <p className="paper2exec-sub">{a.reason}</p>}
          {a.raw_tex && (
            <details className="paper2exec-raw-tex">
              <summary>{vi ? "Xem LaTeX gốc" : "Raw LaTeX"}</summary>
              <code>{a.raw_tex}</code>
            </details>
          )}
        </article>
      ))}
    </div>
  );
}

function HyperparamsView({ value, vi }: { value: unknown; vi: boolean }) {
  const list = unwrapEntries(value);
  if (!list.length) {
    return <p className="paper2exec-empty-note">{vi ? "Chưa có siêu tham số nào." : "No hyperparameters recorded."}</p>;
  }
  const hasObjects = list.some(item => item && typeof item === "object");
  if (!hasObjects) {
    return (
      <div className="paper2exec-project-meta">
        {list.map((item, idx) => <ProvenanceBadge key={idx} value={String(item)} />)}
      </div>
    );
  }
  return (
    <table className="paper2exec-clean-table">
      <thead>
        <tr>
          <th>{vi ? "Tham số" : "Parameter"}</th>
          <th>{vi ? "Giá trị" : "Value"}</th>
          <th>{vi ? "Nguồn gốc" : "Provenance"}</th>
          <th>{vi ? "Ghi chú" : "Notes"}</th>
        </tr>
      </thead>
      <tbody>
        {(list as HyperparamItem[]).map((hp, idx) => (
          <tr key={hp.name ?? idx}>
            <td><strong>{hp.name ?? "—"}</strong></td>
            <td><code>{hp.value == null ? "—" : String(hp.value)}</code></td>
            <td>{hp.provenance ? <ProvenanceBadge value={hp.provenance} /> : "—"}</td>
            <td>
              {hp.notes || "—"}
              {hp.source_evidence_ids?.length ? (
                <div className="paper2exec-inline-pills">
                  {hp.source_evidence_ids.map(eid => <span key={eid} className="paper2exec-evidence-pill">{eid}</span>)}
                </div>
              ) : null}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function AssumptionsView({ value, vi }: { value: unknown; vi: boolean }) {
  const list = unwrapEntries(value) as AssumptionItem[];
  if (!list.length) {
    return <p className="paper2exec-empty-note">{vi ? "Chưa ghi nhận giả định nào." : "No assumptions recorded."}</p>;
  }
  return (
    <ul className="paper2exec-clean-list">
      {list.map((item, idx) => (
        <li key={item.id ?? idx}>
          <div className="paper2exec-project-meta">
            <span>{item.statement || item.id || "—"}</span>
            {item.status && <ProvenanceBadge value={item.status} />}
          </div>
          {item.notes && <small>{item.notes}</small>}
        </li>
      ))}
    </ul>
  );
}

function MetricContractView({ value, vi }: { value: unknown; vi: boolean }) {
  if (!value || typeof value !== "object") {
    return <p className="paper2exec-empty-note">{vi ? "Chưa thiết lập hợp đồng đo lường." : "No metric contract defined."}</p>;
  }
  const m = value as Record<string, unknown>;
  const items = [
    [vi ? "Thước đo" : "Metric", m.metric_name],
    [vi ? "Tổng hợp" : "Aggregation", m.aggregation_mode],
    [vi ? "Mẫu số" : "Denominator", m.denominator],
    [vi ? "Đơn vị" : "Unit", m.unit],
    [vi ? "Phiên bản scorer" : "Scorer", m.scorer_version],
  ].filter(([, v]) => v != null && String(v).trim() !== "");
  if (!items.length) {
    return <p className="paper2exec-empty-note">{vi ? "Chưa thiết lập hợp đồng đo lường." : "No metric contract defined."}</p>;
  }
  return (
    <div className="paper2exec-project-meta">
      {items.map(([k, v]) => (
        <span key={String(k)} className="paper2exec-sources">{String(k)}: <strong>{String(v)}</strong></span>
      ))}
    </div>
  );
}

function ClaimDrawer({ claim, projectId, native, edit, refresh, isStub }: {
  claim: ClaimFidelitySummary; projectId: string; native: boolean;
  edit: (target: string) => void; refresh: () => void; isStub?: boolean;
}) {
  const { t, language } = useI18n();
  const vi = language === "vi";
  const [open, setOpen] = useState(false);
  const [record, setRecord] = useState<ClaimRecord>();
  const [failed, setFailed] = useState(false);
  const [pending, setPending] = useState(false);
  const [version, reload] = useState(0);
  const [rationale, setRationale] = useState<Record<string,string>>({});
  const claim_id = claim.claim_id;
  useEffect(() => {
    if (!open || !native) return;
    let live = true;
    setFailed(false);
    setRecord(undefined);
    desktopIpc.researchMap(projectId, { action: "fidelity_get", claim_id }).then(res => {
      if (live && res.record?.claim_id === claim_id) setRecord(res.record);
      else if (live) setFailed(true);
    }).catch(() => { if (live) setFailed(true); });
    return () => { live = false; };
  }, [projectId, claim_id, claim.sha256, open, native, version]);

  async function resolve(discrepancy_id: string, resolution: "paper_literal" | "repo_canonical") {
    setPending(true);
    try {
      await desktopIpc.researchMap(projectId, { action: "discrepancy_resolve", claim_id,
        discrepancy_id, resolution, rationale: rationale[discrepancy_id]?.trim() || undefined });
      setRationale(prev => ({ ...prev, [discrepancy_id]: "" }));
      reload(v => v + 1);
      refresh();
    } catch { setFailed(true); }
    finally { setPending(false); }
  }
  const sections: Array<{ key: string; title: string; content: React.ReactNode }> = record ? [
    {
      key: "MathAnchor",
      title: vi ? "Công thức & Mốc toán học (MathAnchor)" : "MathAnchor",
      content: <MathAnchorsView anchors={record.math_anchors} vi={vi} />,
    },
    {
      key: "SymbolBinding",
      title: vi ? "Liên kết ký hiệu – mã nguồn (SymbolBinding)" : "SymbolBinding",
      content: record.symbol_bindings?.length
        ? <SymbolTable bindings={record.symbol_bindings} />
        : <p className="paper2exec-empty-note">{vi ? "Chưa liên kết ký hiệu với mã nguồn." : "No symbol bindings recorded yet."}</p>,
    },
    {
      key: "HyperparameterMatrix",
      title: vi ? "Ma trận siêu tham số (HyperparameterMatrix)" : "HyperparameterMatrix",
      content: <HyperparamsView value={record.hyperparameters} vi={vi} />,
    },
    {
      key: "AssumptionLedger",
      title: vi ? "Sổ giả định (AssumptionLedger)" : "AssumptionLedger",
      content: <AssumptionsView value={record.assumptions} vi={vi} />,
    },
    {
      key: "MetricContract",
      title: vi ? "Hợp đồng đo lường (MetricContract)" : "MetricContract",
      content: <MetricContractView value={record.metric_contract} vi={vi} />,
    },
  ] : [];

  return <details className="research-claim" onToggle={e => setOpen(e.currentTarget.open)}>
    <summary><span>{t("paper2exec.details")} · {claim_id}
      {isStub && <span className="paper2exec-stub-note"> ({vi ? "mục mặc định ban đầu" : "default stub"})</span>}{" "}
      <code>{claim.reason_code}</code></span>
      <span className="paper2exec-status-pill" data-state={claim.ui_state}>{claim.ui_state}</span>
    </summary>
    {failed && <p role="alert">{vi ? "Không thể cập nhật nhận định" : "Could not refresh claim"}</p>}
    {record && <>
      {sections.map(sec => <section key={sec.key} className="paper2exec-subcard">
        <div className="paper2exec-card-head"><strong>{sec.title}</strong>
          <button type="button" className="secondary-action" onClick={() => edit(claim_id + " · " + sec.key)}>
            {vi ? "Đề xuất sửa" : "Suggest edit"}</button></div>
        {sec.content}
      </section>)}
      <section className="paper2exec-subcard">
        <div className="paper2exec-card-head">
          <strong>DiscrepancyLedger</strong>
          <span className="paper2exec-sub">{vi ? "Sai lệch giữa Bài báo và Mã nguồn" : "Paper vs. code discrepancies"}</span>
        </div>
        {!record.discrepancies?.entries?.length ? (
          <p className="paper2exec-empty-note">
            {vi ? "Không phát hiện sai lệch giữa bài báo và mã nguồn." : "No discrepancies recorded."}
          </p>
        ) : record.discrepancies.entries.map(d => <fieldset key={d.id} className="paper2exec-disc-card" disabled={pending}>
          <legend>{d.topic} · <ProvenanceBadge value={d.resolution} /></legend>
          <div className="paper2exec-disc-grid">
            <div><small>{vi ? "Bài báo ghi" : "Paper"}</small><p>{d.paper_claim}</p></div>
            <div><small>{vi ? "Mã nguồn / chuẩn hóa" : "Repo / canonical"}</small><p>{d.repo_behavior}</p></div>
          </div>
          {d.resolution === "unresolved" && <>
            <label>{vi ? "Lý do (tùy chọn)" : "Rationale (optional)"}
              <input value={rationale[d.id] ?? ""} onChange={e => setRationale({ ...rationale, [d.id]: e.target.value })} /></label>
            <small className="paper2exec-hint">
              {vi ? "Chọn theo nguyên văn bài báo (paper_literal) hoặc theo hành vi mã nguồn chuẩn (repo_canonical):" : "Choose literal paper wording or canonical repo behavior:"}
            </small>
            <div className="research-controls">{(["paper_literal", "repo_canonical"] as const).map(choice =>
              <button key={choice} type="button" className="secondary-action" onClick={() => void resolve(d.id, choice)}>{choice}</button>)}</div>
          </>}
        </fieldset>)}
      </section>
    </>}
  </details>;
}

function ClaimDetails({ project, native }: { project: ResearchProject; native: boolean }) {
  const { t, language } = useI18n();
  const vi = language === "vi";
  const [refs, setRefs] = useState<ClaimFidelitySummary[] | null>(null);
  const [version, refresh] = useState(0);
  const [target, setTarget] = useState("");
  const [note, setNote] = useState("");
  const [message, setMessage] = useState("");
  const drawer = useRef<HTMLDetailsElement>(null);
  const history = project.revision_log?.map(({ revision, payload }) => ({
    revision, target: payload.target, summary: payload.note ?? payload.summary ?? JSON.stringify(payload),
  })) ?? project.revision_history ?? project.map.revision_history ?? [];
  const hasRefs = Array.isArray(project.map.fidelity_refs);
  useEffect(() => {
    // Native inspect already verifies refs. Fetch again after a local resolution.
    setRefs(null);
    if (!native || !hasRefs || !version) return;
    let live = true;
    desktopIpc.researchMap(project.id, { action: "fidelity_get" }).then(res => {
      if (live) setRefs(res.fidelity_refs ?? []);
    }).catch(() => { if (live) setRefs([]); });
    return () => { live = false; };
  }, [project.id, project.revision, native, version, hasRefs]);

  async function copyProposal() {
    try {
      await navigator.clipboard.writeText(JSON.stringify({
        action: "revision_propose", project_id: project.id, expected_revision: editRevision ?? project.revision,
        payload: { target, note: note.trim() },
      }, null, 2));
      setMessage(t("paper2exec.copiedBtn"));
    } catch { setMessage(vi ? "Không thể sao chép" : "Copy failed"); }
  }
  const [saving, setSaving] = useState(false);
  const [editRevision, setEditRevision] = useState<number>();
  async function saveProposal() {
    setSaving(true);
    try {
      await desktopIpc.researchMap(project.id, {
        action: "revision_propose", expected_revision: editRevision ?? project.revision,
        payload: { target: target.trim(), note: note.trim() },
      });
      setNote("");
      setEditRevision(undefined);
      setMessage(vi ? "Đã lưu đề xuất" : "Proposal saved");
    } catch {
      setMessage(vi ? "Chưa lưu được. Hãy kiểm tra phiên bản dự án." : "Could not save. Check the project revision.");
    } finally { setSaving(false); }
  }
  const rawClaims = native && hasRefs ? refs ?? project.map.fidelity_refs ?? [] : [];
  const isStubClaim = (c: ClaimFidelitySummary) =>
    rawClaims.length > 1 && c.claim_id === "review" && c.ui_state === "UNVERIFIED" && c.reason_code === "unparsed_math_anchor";
  const claims = [...rawClaims].sort((a, b) => Number(isStubClaim(a)) - Number(isStubClaim(b)));
  return <div className="paper2exec-claim-list">
    {!claims.length && <div className="paper2exec-project-meta">
      <span className="paper2exec-status-pill" data-state="UNVERIFIED">UNVERIFIED</span>
      <code>{project.map.fidelity_refs?.length ? "fidelity_unavailable" : "unverified"}</code>
    </div>}
    {claims.map(claim => <ClaimDrawer key={claim.claim_id} claim={claim} projectId={project.id}
      native={native} isStub={isStubClaim(claim)} refresh={() => refresh(v => v + 1)} edit={point => {
        setTarget(point);
        setEditRevision(project.revision);
        setMessage("");
        setNote("");
        if (drawer.current) {
          drawer.current.open = true;
          drawer.current.scrollIntoView?.({ block: "nearest" });
        }
      }} />)}
    <details ref={drawer}>
      <summary>{t("paper2exec.history")} · r{project.revision}</summary>
      {history.length ? <ol>{history.map((entry,i) => <li key={i}>
        <button type="button" className="secondary-action" onClick={() => setTarget(entry.target ?? project.id)}>
          r{entry.revision} · {entry.target}</button> {entry.summary}
      </li>)}</ol> : <p>{vi ? "Chưa có lịch sử chỉnh sửa" : "No revision history available"}</p>}
      <label>{vi ? "Mục cần sửa" : "Edit target"}
        <input value={target} onChange={e => setTarget(e.target.value)} /></label>
      <label>{vi ? "Đề xuất cho agent" : "Proposed change for agent"}
        <textarea value={note} onChange={e => {
          if (!note) setEditRevision(project.revision);
          setNote(e.target.value);
        }} /></label>
      {native && <button className="primary-action" type="button" disabled={saving || !target.trim() || !note.trim()} onClick={() => void saveProposal()}>
        {vi ? "Lưu đề xuất" : "Save proposal"}</button>}{" "}
      <button className="secondary-action" type="button" disabled={!target.trim() || !note.trim()} onClick={() => void copyProposal()}>
        {t("paper2exec.proposal")}</button> <span role="status">{message}</span>
    </details>
  </div>;
}
