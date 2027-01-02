import { Fragment, useEffect, useState, useMemo } from "react";
import { desktopIpc, type StudioRun, type EvalSuiteResult } from "../desktopIpc";
import { formatRunDuration } from "./studioHelpers";
import { type StudioColabFallbackState, type StudioOverview } from "../desktopIpc";
import { useI18n } from "../i18n";
import { isActiveStudioStatus } from "../runStatus";
import { RunComparePanel, RunLiveTelemetryPanel } from "../ColabLiveView";
import { ColabCell, formatRunStatus } from "./NotebookWidgets";
import { getForkHistoryCopy } from "./forkHistoryCopy";
import {
  ForkHistoryDrawer,
  studioRunsToMilestones,
  type ForkHistoryDrawerProps,
  type ForkMilestone,
} from "./ForkHistoryDrawer";

function formatRunErrorSummary(rawError: string, vi: boolean): string {
  const clean = rawError.replace(/\s+/g, " ").trim();
  if (!clean) return "";
  if (/NO_RUNTIMES|resource_exhausted/i.test(clean)) {
    return vi
      ? "Colab hiện hết GPU khả dụng (NO_RUNTIMES) — thử lại sau hoặc đổi cấu hình GPU."
      : "Colab has no available GPU runtimes (NO_RUNTIMES) — retry later or switch GPU spec.";
  }
  if (/GGUF conversion require/i.test(clean)) {
    return vi
      ? "Xuất GGUF yêu cầu NVIDIA CUDA + Unsloth — hãy chọn MLX / HF Merged trên máy hoặc chạy trên Colab."
      : "GGUF conversion requires NVIDIA CUDA + Unsloth — use MLX / HF Merged locally or run on Colab.";
  }
  if (/GGUF export did not produce a \.gguf/i.test(clean)) {
    return vi
      ? "Xuất GGUF không tạo được tệp .gguf đầu ra — mở Chi tiết để kiểm tra log."
      : "GGUF export did not produce a .gguf artifact — open Details to inspect logs.";
  }
  const excMatch = clean.match(/([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception):\s*.+)$/);
  if (excMatch && /(?:Traceback|File\s+"|\.py",\s*line\s+\d+|py",\s*line\s+\d+)/i.test(clean)) {
    return excMatch[1].trim();
  }
  return clean
    .replace(/^Colab remote kernel error:\s*/i, "")
    .replace(/^Local compute script exited with code \d+:\s*/i, "")
    .trim();
}

function formatShortTimestamp(iso?: string | null): string {
  if (!iso) return "";
  const match = iso.match(/^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})/);
  return match ? `${match[1]} ${match[2]}` : iso;
}

function getStatusTone(status: string): "is-ok" | "is-err" | "is-run" | "is-neutral" {
  const norm = status.toLowerCase();
  if (norm === "completed" || norm === "done" || norm === "succeeded" || norm === "notebook_ready") {
    return "is-ok";
  }
  if (norm === "failed" || norm === "error" || norm === "cancelled" || norm === "interrupted") {
    return "is-err";
  }
  if (isActiveStudioStatus(status)) {
    return "is-run";
  }
  return "is-neutral";
}

function Evidence({
  run,
  fallback,
  activeFallbackSpec,
  localRunHint,
  hideTelemetryOutputs,
}: {
  run: StudioRun;
  fallback?: StudioColabFallbackState;
  activeFallbackSpec: string;
  localRunHint: string;
  hideTelemetryOutputs: boolean;
}) {
  const { t, language } = useI18n();
  const vi = language === "vi";
  const events = Array.isArray(run.events) ? run.events : [];
  const [results, setResults] = useState<EvalSuiteResult[] | null>();
  useEffect(() => {
    let active = true;
    desktopIpc.studioEvalResultsList({ runId: run.run_id }).then(({ results }) => {
      if (active) setResults(results.filter(result => result.run_id === run.run_id));
    }).catch(() => { if (active) setResults(null); });
    return () => { active = false; };
  }, [run.run_id, run.updated_at]);
  const config = run.config_summary ?? {};
  const optimizerSteps = [...events].reverse().find(event => typeof event.optimizer_steps === "number")?.optimizer_steps;
  const labels: Record<string, string> = {
    record_count: t("studio.historyRecords"), training_objective: t("studio.trainingObjective"),
    epochs: t("studio.epochs"), lora_r: t("studio.loraRank"), learning_rate: t("studio.learningRate"),
    train_loss: t("studio.trainLossLabel"),
  };
  return (
    <div className="studio-run-evidence">
      <div className="rh-evidence-head">
        <strong>{run.execution_mode} · {run.runtime_spec}</strong>
        <span className="rh-evidence-data">
          {t("studio.historyData")} <code>{String(config.manifest_artifact_id ||
            run.artifacts.sft_jsonl_path || config.dataset_digest || t("studio.historyUnknown"))}</code>
        </span>
      </div>
      <div className="studio-run-settings">
        {config.gpu_auto_shutdown === true && <span className="rh-setting-chip">{t("studio.gpuAutoShutdownBadge")}</span>}
        {typeof optimizerSteps === "number" && <span className="rh-setting-chip">{t("studio.optimizerSteps")}: {optimizerSteps}</span>}
        {["dataset_digest", "model_revision", "recipe_id", "training_objective", "record_count",
          "epochs", "learning_rate", "lora_r", "train_loss", "plan_digest", "source_run_id"].map(key =>
            ["string", "number"].includes(typeof config[key]) && (
              <div key={key} className="rh-setting-chip">
                <span>{labels[key] ?? key}</span>
                <code>{String(config[key])}</code>
              </div>
            ))}
      </div>
      {(run.artifacts.adapter_zip_path || run.artifacts.exported_model_path || run.artifacts.notebook_path || localRunHint || (typeof fallback?.requested_spec === "string" && activeFallbackSpec)) && (
        <div className="rh-evidence-paths">
          {typeof fallback?.requested_spec === "string" && activeFallbackSpec && (
            <div className="studio-path">
              <div>{t("studio.gpuFallbackRoute", { requested: fallback.requested_spec, active: activeFallbackSpec })}</div>
              {Array.isArray(fallback.attempted_specs) && fallback.attempted_specs.length > 0 && (
                <div>{t("studio.gpuFallbackAttempts", { specs: fallback.attempted_specs.join(" → ") })}</div>
              )}
              {typeof fallback.reason === "string" && fallback.reason && <div className="d5-subcopy">{fallback.reason}</div>}
              {typeof fallback.resumed_checkpoint === "string" && fallback.resumed_checkpoint && (
                <div>{t("studio.gpuFallbackResumed", { path: fallback.resumed_checkpoint })}</div>
              )}
            </div>
          )}
          {run.artifacts.adapter_zip_path && (
            <div className="studio-path">
              <span>{t("studio.adapterDownloaded")}:</span> <code>{run.artifacts.adapter_zip_path}</code>
            </div>
          )}
          {run.artifacts.exported_model_path && (
            <div className="studio-path">
              <span>{t("studio.exportArtifactPath")}:</span> <code>{run.artifacts.exported_model_path}</code>
            </div>
          )}
          {localRunHint && (
            <div className="studio-path">
              <span>{t("studio.localRunHint")}:</span> <code>{localRunHint}</code>
            </div>
          )}
          {run.artifacts.notebook_path && (
            <div className="studio-path">
              <span>Notebook:</span> <code>{run.artifacts.notebook_path}</code>
            </div>
          )}
        </div>
      )}
      {run.error && (
        <div className="rh-evidence-error">
          <strong>{vi ? "Chi tiết lỗi đầy đủ" : "Full error detail"}</strong>
          <pre className="rh-error-raw">{run.error}</pre>
        </div>
      )}
      {!hideTelemetryOutputs && !isActiveStudioStatus(run.status) && events.length > 0 && (
        <div className="rh-evidence-telemetry">
          <RunLiveTelemetryPanel run={run} />
        </div>
      )}
      <div className="rh-evidence-eval">
        <strong>{t("studio.historyEval")}</strong>
        {results === null ? <p role="alert">{t("common.error.action")}</p> :
          results === undefined ? <span> …</span> : results.length === 0 ? <p>{t("studio.historyUnknown")}</p> :
            results.map(r => <p key={r.eval_id}>{r.suite_name} · {r.overall_score} · {r.passed_count}/{r.sample_count} · <code>{r.eval_id}</code></p>)}
      </div>
    </div>
  );
}

interface RunHistoryCellProps {
  projectName?: string | null;
  hasActiveRun: boolean;
  manualRefresh: () => void;
  busy: boolean;
  collapsedCells: string[];
  toggleStudioCell: (id: string) => void;
  overview: StudioOverview | null;
  cancellingRunId: string | null;
  cancelActiveRun: (runId: string) => Promise<void>;
  hideTelemetryOutputs: boolean;
  milestones?: ForkMilestone[];
  onRevertAndFork?: ForkHistoryDrawerProps["onRevertAndFork"];
  onRequestServe?: ForkHistoryDrawerProps["onRequestServe"];
  onSetup?: (stage: "dataset_audit" | "train") => void;
}

export function RunHistoryCell({
  hasActiveRun, manualRefresh, busy, collapsedCells, toggleStudioCell, overview, cancellingRunId,
  cancelActiveRun, hideTelemetryOutputs, projectName, milestones, onRevertAndFork, onRequestServe, onSetup,
}: RunHistoryCellProps) {
  const { t, language } = useI18n();
  const vi = language === "vi";
  const [query, setQuery] = useState("");
  const [limit, setLimit] = useState(8);
  const [expanded, setExpanded] = useState("");
  const [archive, setArchive] = useState<StudioRun[]>([]);
  const [failed, setFailed] = useState(false);
  const [repairResults, setRepairResults] = useState<Record<string, Record<string, unknown>>>({});
  const [repairBusyId, setRepairBusyId] = useState<string>("");
  const [reattachBusyId, setReattachBusyId] = useState<string>("");

  async function runAutoRepair(run: StudioRun, errText: string) {
    setRepairBusyId(run.run_id);
    setExpanded(run.run_id);
    try {
      const res = await desktopIpc.labsInvoke("auto_repair", "diagnose", {
        run_id: run.run_id,
        kind: run.kind,
        error: errText || run.error || "",
      });
      setRepairResults(prev => ({ ...prev, [run.run_id]: res }));
    } catch (e) {
      setRepairResults(prev => ({ ...prev, [run.run_id]: { ok: false, error: e instanceof Error ? e.message : String(e) } }));
    } finally {
      setRepairBusyId("");
    }
  }

  async function reattachKaggle(runId: string) {
    setReattachBusyId(runId);
    try {
      await desktopIpc.studioKaggleReattachRun(runId);
      manualRefresh();
    } finally {
      setReattachBusyId("");
    }
  }
  const recent = overview!.runs;
  const more = overview!.counts.runs > recent.length;
  useEffect(() => {
    if (!more) return;
    let active = true;
    setFailed(false);
    desktopIpc.studioRunsList().then(({ runs }) => {
      if (active) setArchive(runs);
    }).catch(() => { if (active) setFailed(true); });
    return () => { active = false; };
  }, [more, recent]);
  const runs = useMemo(() => {
    const ids = new Set(recent.map(run => run.run_id));
    return more ? [...recent, ...archive.filter(run => !ids.has(run.run_id))] : recent;
  }, [recent, more, archive]);
  const matches = runs.filter(run => [run.run_id, run.kind, run.base_model, run.created_at,
    run.config_summary?.manifest_artifact_id, run.artifacts.sft_jsonl_path]
    .join(" ").toLowerCase().includes(query.trim().toLowerCase()));
  const searchLabel = `${projectName ? `${projectName} · ` : ""}${t("studio.historySearch")}`;
  return (
    <ColabCell className="ft-tui-section"
      index={3}
      status={hasActiveRun ? "active" : "done"}
      ariaLabelledBy="studio-runs-title"
      onRun={manualRefresh}
      running={hasActiveRun}
      runDisabled={busy}
      runLabel={`${t("studio.cellRun")}: ${t("studio.recentRuns")}`}
      stopLabel={t("studio.refreshRuns")}
      collapsed={collapsedCells.includes("runs")}
      onToggleCollapse={() => toggleStudioCell("runs")}
      collapseLabel={t("studio.cellCollapse")}
      expandLabel={t("studio.cellExpand")}
      collapsedTitle={t("studio.recentRuns")}
    >
      <div className="card-head rh-header-bar">
        <div className="rh-title-group">
          <h2 className="ft-tui-legend" id="studio-runs-title">{t("studio.recentRuns")}</h2>
          <span className="d5-badge">{matches.length}/{runs.length}</span>
          {hasActiveRun && <span className="d5-badge is-active">{t("studio.activeRunPolling")}</span>}
        </div>
        <div className="welcome-actions-row rh-toolbar-right">
          <input
            type="search"
            className="rh-search-input"
            aria-label={searchLabel}
            placeholder={searchLabel}
            value={query}
            onChange={event => {
              setQuery(event.currentTarget.value);
              setLimit(8);
            }}
          />
          <ProjectFork {...{projectName, runs, milestones, onRevertAndFork, onRequestServe, hasActiveRun, busy, manualRefresh, onSetup}} />
          <button
            type="button"
            className="secondary-action"
            disabled={busy}
            onClick={manualRefresh}
          >
            {t("studio.refreshRuns")}
          </button>
        </div>
      </div>
      {failed && more && <p role="alert">{t("common.error.action")}</p>}
      <div className="rh-table-wrap">
        <table className="df-table rh-table">
          <thead>
            <tr>
              <th>Run ID</th>
              <th>{vi ? "Loại" : "Type"}</th>
              <th>Model</th>
              <th>{vi ? "Loss cuối" : "Final loss"}</th>
              <th className="rh-th-actions">{vi ? "Thao tác" : "Actions"}</th>
            </tr>
          </thead>
          <tbody>
            {matches.slice(0, limit).map((run) => {
              const events = Array.isArray(run.events) ? run.events : [];
              const latestEvents = [...events].reverse();
              const liveLossEv = latestEvents
                .find((ev) => ev.stage === "train_step" && typeof ev.loss === "number");
              const trainLoss = run.config_summary?.train_loss ?? liveLossEv?.loss;
              const fallbackSummary = run.config_summary?.colab_fallback;
              const fallbackEvent = fallbackSummary == null
                ? latestEvents.find((ev) => ev.colab_fallback || ev.stage === "colab_fallback")
                : undefined;
              const fallback = (fallbackSummary ?? fallbackEvent?.colab_fallback ?? fallbackEvent) as
                StudioColabFallbackState | undefined;
              const activeFallbackSpec = typeof fallback?.active_spec === "string" ? fallback.active_spec : "";
              const durationLabel = formatRunDuration(run.created_at, run.updated_at);
              const extractedVecId =
                run.kind === "steering_extract" && typeof run.config_summary?.vector_id === "string"
                  ? run.config_summary.vector_id
                  : "";
              const localRunHint =
                typeof run.config_summary?.local_run_hint === "string"
                  ? run.config_summary.local_run_hint
                  : "";
              const statusTone = getStatusTone(run.status);
              const errorSummary = run.error ? formatRunErrorSummary(run.error, vi) : "";
              const isExpanded = expanded === run.run_id;
              const isActive = isActiveStudioStatus(run.status);
              const canOpenAdapterEval = Boolean(
                run.artifacts.adapter_zip_path &&
                run.kind === "finetune" &&
                !run.unavailable_artifacts?.includes("adapter_zip_path"),
              );
              const showDetailRow = isExpanded || Boolean(run.unavailable_artifacts?.length) || (!hideTelemetryOutputs && isActive);
              return (
                <Fragment key={run.run_id}>
                  <tr className="studio-run-item rh-tr">
                    <td className="rh-td-id">
                      <code className="rh-run-id" title={run.run_id}>{run.run_id}</code>
                    </td>
                    <td className="rh-td-kind">
                      <div className="rh-kind-group">
                        <span className="rh-kind-pill">{run.kind}</span>
                        <span
                          className={`rh-status-pill ${statusTone}`}
                          title={errorSummary || formatRunStatus(run.status, t)}
                        >
                          {formatRunStatus(run.status, t)}
                        </span>
                      </div>
                    </td>
                    <td className="rh-td-model">
                      <div className="rh-model-name" title={run.base_model || undefined}>
                        {run.base_model || t("studio.historyUnknown")}
                      </div>
                      <div className="rh-run-sub" title={run.created_at}>
                        {formatShortTimestamp(run.created_at)}
                        {durationLabel ? ` · ${durationLabel}` : ""}
                      </div>
                    </td>
                    <td className="rh-td-loss">
                      {trainLoss !== undefined && trainLoss !== null ? (
                        <code className="rh-loss-val">{String(trainLoss)}</code>
                      ) : (
                        <span className="rh-loss-empty">—</span>
                      )}
                    </td>
                    <td className="rh-td-actions">
                      <div className="rh-col-actions">
                        {canOpenAdapterEval && (
                          <a className="secondary-action rh-btn" href={`#/eval?run=${encodeURIComponent(run.run_id)}`}>
                            {t("studio.testAdapterInEval")}
                          </a>
                        )}
                        {extractedVecId && (
                          <a className="secondary-action rh-btn" href={`#/eval?vector=${encodeURIComponent(extractedVecId)}`}>
                            {t("studio.openVectorInEval")}
                          </a>
                        )}
                        {isActive && (
                          <button
                            type="button"
                            className="secondary-action studio-cancel-btn rh-btn"
                            disabled={cancellingRunId === run.run_id}
                            onClick={() => void cancelActiveRun(run.run_id)}
                          >
                            {cancellingRunId === run.run_id ? t("studio.cancellingRun") : t("studio.cancelRun")}
                          </button>
                        )}
                        {statusTone === "is-err" && (
                          <button
                            type="button"
                            className="secondary-action rh-btn"
                            disabled={repairBusyId === run.run_id}
                            onClick={() => void runAutoRepair(run, errorSummary)}
                          >
                            {repairBusyId === run.run_id ? (vi ? "Đang chẩn đoán…" : "Diagnosing…") : (vi ? "Tự sửa" : "Auto-Repair")}
                          </button>
                        )}
                        {run.execution_mode === "kaggle_api" && (
                          <button
                            type="button"
                            className="secondary-action rh-btn"
                            disabled={reattachBusyId === run.run_id}
                            onClick={() => void reattachKaggle(run.run_id)}
                          >
                            {reattachBusyId === run.run_id ? (vi ? "Đang nối…" : "Reattaching…") : (vi ? "Nối Kaggle" : "Reattach Kaggle")}
                          </button>
                        )}
                        <button
                          type="button"
                          className="secondary-action studio-run-toggle rh-btn"
                          aria-expanded={isExpanded}
                          onClick={() => setExpanded(isExpanded ? "" : run.run_id)}
                        >
                          {t("studio.historyDetails")}
                        </button>
                      </div>
                    </td>
                  </tr>
                  {showDetailRow && (
                    <tr key={`${run.run_id}-detail`} className="rh-detail-row">
                      <td colSpan={5}>
                        {run.unavailable_artifacts?.map(key => (
                          <div className="action-error rh-inline-alert" key={key}>
                            {t("studio.historyMissing")} · {key}
                          </div>
                        ))}
                        {repairResults[run.run_id] && (
                          <div className="rh-inline-alert" style={{ marginBottom: 8 }}>
                            <strong>{vi ? "Chẩn đoán Auto-Repair (Labs + MCP)" : "Auto-Repair Diagnostic (Labs + MCP)"}</strong>
                            <pre style={{ marginTop: 6, maxHeight: 160, overflow: "auto", fontSize: 11 }}>
                              {JSON.stringify(repairResults[run.run_id], null, 2)}
                            </pre>
                          </div>
                        )}
                        {isExpanded && (
                          <Evidence
                            run={run}
                            fallback={fallback}
                            activeFallbackSpec={activeFallbackSpec}
                            localRunHint={localRunHint}
                            hideTelemetryOutputs={hideTelemetryOutputs}
                          />
                        )}
                        {!hideTelemetryOutputs && isActive && (
                          <RunLiveTelemetryPanel run={run} />
                        )}
                      </td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="rh-footer-actions">
        {matches.length > limit && (
          <button
            type="button"
            className="secondary-action rh-footer-btn"
            onClick={() => setLimit(limit + 8)}
          >
            {t("studio.historyMore")}
          </button>
        )}
        <RunComparePanel runs={runs} />
      </div>
    </ColabCell>
  );
}

export function ProjectFork({projectName, runs, milestones, onRevertAndFork, onRequestServe, hasActiveRun,
  busy, manualRefresh, onSetup}: Pick<RunHistoryCellProps, "projectName" | "milestones" | "onRevertAndFork" |
    "onRequestServe" | "hasActiveRun" | "busy" | "manualRefresh"> & {
      runs: StudioRun[]; onSetup?: (stage: "dataset_audit" | "train") => void;
    }) {
  const { language } = useI18n();
  const vi = language === "vi";
  const forkCopy = getForkHistoryCopy(language);
  const [forkDrawerOpen, setForkDrawerOpen] = useState(false);
  const [allRuns, setAllRuns] = useState<StudioRun[]>([]);
  const [history, setHistory] = useState<Awaited<ReturnType<typeof desktopIpc.forkHistory>>>();
  useEffect(() => {
    if (!forkDrawerOpen || milestones) return;
    let active = true;
    if (onSetup) desktopIpc.studioRunsList().then(result => {
      if (active) setAllRuns(result.runs);
    }).catch(() => { if (active) setAllRuns([]); });
    desktopIpc.forkHistory().then(data => {
      if (active) setHistory(data);
    }).catch(() => { if (active) setHistory(undefined); });
    return () => { active = false; };
  }, [forkDrawerOpen, milestones]);
  const tree = useMemo(() => {
    if (milestones) return milestones;
    const saved = history?.milestones ?? [];
    const savedRuns = new Map(saved.map(m => [m.run_id, m.checkpoint_id]));
    const byId = new Map([...allRuns, ...runs].map(run => [run.run_id, run]));
    const unsaved = studioRunsToMilestones(Array.from(byId.values()).filter(run => !savedRuns.has(run.run_id)));
    for (const m of unsaved) {
      if (m.parent_checkpoint_id) m.parent_checkpoint_id = savedRuns.get(m.parent_checkpoint_id) ?? m.parent_checkpoint_id;
    }
    return [...saved, ...unsaved];
  }, [history, milestones, runs, allRuns]);
  const fork: ForkHistoryDrawerProps["onRevertAndFork"] = history && !milestones
    ? async ({checkpointId, newBranchName}) => {
        const result = await desktopIpc.forkBranch({
          project_id: history.project_id, checkpoint_id: checkpointId, new_branch_name: newBranchName,
          fencing_token: history.fencing_token, workspace_generation: history.workspace_generation,
        });
        const refreshed = await desktopIpc.forkHistory();
        if (refreshed.project_id !== history.project_id || refreshed.workspace_generation !== history.workspace_generation ||
            !refreshed.milestones.some(m => m.checkpoint_id === result.draft_checkpoint_id)) {
          throw new Error(forkCopy.actionFailed);
        }
        setHistory(refreshed);
        return {ok: true, branchName: result.branch_name, draftId: result.draft_checkpoint_id};
      } : undefined;

  const scope = history && !milestones ? {
    project_id: history.project_id, fencing_token: history.fencing_token, workspace_generation: history.workspace_generation,
  } : null;
  async function refresh(id: string, serving = false) {
    const data = await desktopIpc.forkHistory();
    if (data.project_id !== scope?.project_id || data.workspace_generation !== scope.workspace_generation ||
        !data.milestones.some(m => m.checkpoint_id === id && (!serving || m.is_serving))) {
      throw new Error(forkCopy.actionFailed);
    }
    setHistory(data);
    manualRefresh();
  }
  return <>
          <button
            type="button"
            className="secondary-action rh-fork-trigger"
            onClick={() => setForkDrawerOpen(true)}
          >
            {forkCopy.openButton}
          </button>
      <ForkHistoryDrawer
        open={forkDrawerOpen}
        onClose={() => { setForkDrawerOpen(false); setHistory(undefined); setAllRuns([]); }}
        locale={language}
        projectName={projectName}
        milestones={tree}
        onRevertAndFork={onRevertAndFork ?? fork}
        onSetup={onSetup}
        onContinue={scope && !busy && !hasActiveRun ? async m => {
          if (m.runOnly) {
            const saved = await desktopIpc.forkCapture({...scope, run_id: m.checkpoint_id});
            await refresh(saved.checkpoint_id);
            return {ok: true, draftId: saved.checkpoint_id, message: vi ? "Đã lưu mốc" : "Checkpoint saved"};
          }
          const result = await desktopIpc.forkTrain({...scope, checkpoint_id: m.checkpoint_id, confirmed: true});
          await refresh(result.checkpoint_id);
          return {ok: true, draftId: result.checkpoint_id, message: vi
            ? `Bước đầu sau phục hồi ${result.first_restored_step} · ${result.run_id}`
            : `First step after recovery ${result.first_restored_step} · ${result.run_id}`};
        } : undefined}
        onRequestServe={onRequestServe ?? (scope ? async ({checkpointId, confirmed}) => {
          if (!confirmed) throw new Error(forkCopy.actionFailed);
          const result = await desktopIpc.forkServe({...scope, checkpoint_id: checkpointId, confirmed});
          if (result.status !== "served" || result.serving_checkpoint_id !== checkpointId ||
              result.project_id !== scope.project_id) throw new Error(forkCopy.actionFailed);
          await refresh(checkpointId, true);
          return {ok: true, servingModelChanged: true};
        } : undefined)}
      />
  </>;
}
