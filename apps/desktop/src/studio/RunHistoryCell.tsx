import { useEffect, useState, useMemo } from "react";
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

function Evidence({ run }: { run: StudioRun }) {
  const { t } = useI18n();
  const [results, setResults] = useState<EvalSuiteResult[] | null>();
  useEffect(() => {
    let active = true;
    desktopIpc.studioEvalResultsList({ runId: run.run_id }).then(({ results }) => {
      if (active) setResults(results.filter(result => result.run_id === run.run_id));
    }).catch(() => { if (active) setResults(null); });
    return () => { active = false; };
  }, [run.run_id, run.updated_at]);
  const config = run.config_summary ?? {};
  const labels: Record<string, string> = {
    record_count: t("studio.historyRecords"), training_objective: t("studio.trainingObjective"),
    epochs: t("studio.epochs"), lora_r: t("studio.loraRank"), learning_rate: t("studio.learningRate"),
    train_loss: t("studio.trainLossLabel"),
  };
  return <div className="studio-run-evidence">
    <strong>{run.execution_mode} · {run.runtime_spec}</strong>
    <p>{t("studio.historyData")} <code>{String(config.manifest_artifact_id ||
      run.artifacts.sft_jsonl_path || config.dataset_digest || t("studio.historyUnknown"))}</code></p>
    <div className="studio-run-settings">{["dataset_digest", "model_revision", "recipe_id", "training_objective", "record_count",
      "epochs", "learning_rate", "lora_r", "train_loss", "plan_digest", "source_run_id"].map(key =>
        ["string", "number"].includes(typeof config[key]) &&
          <div key={key}>{labels[key] ?? key} · <code>{String(config[key])}</code></div>)}</div>
    <strong>{t("studio.historyEval")}</strong>
    {results === null ? <p role="alert">{t("common.error.action")}</p> :
      results === undefined ? " …" : results.length === 0 ? <p>{t("studio.historyUnknown")}</p> :
        results.map(r => <p key={r.eval_id}>{r.suite_name} · {r.overall_score} · {r.passed_count}/{r.sample_count} · <code>{r.eval_id}</code></p>)}
  </div>;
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
}

export function RunHistoryCell({
  hasActiveRun, manualRefresh, busy, collapsedCells, toggleStudioCell, overview, cancellingRunId,
  cancelActiveRun, hideTelemetryOutputs, projectName, milestones, onRevertAndFork, onRequestServe,
}: RunHistoryCellProps) {
  const { t } = useI18n();
  const [query, setQuery] = useState("");
  const [limit, setLimit] = useState(8);
  const [expanded, setExpanded] = useState("");
  const [archive, setArchive] = useState<StudioRun[]>([]);
  const [failed, setFailed] = useState(false);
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
      <div className="d5-toolbar">
        <h2 className="ft-tui-legend" id="studio-runs-title">{t("studio.recentRuns")}</h2>
        <div className="welcome-actions-row">
          {hasActiveRun && <span className="d5-badge">{t("studio.activeRunPolling")}</span>}
          <ProjectFork {...{projectName, runs, milestones, onRevertAndFork, onRequestServe, hasActiveRun, busy, manualRefresh}} />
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
      <label className="studio-field">
        <span>{projectName} · {t("studio.historySearch")} ({matches.length}/{runs.length})</span>
        <input type="search" value={query} onChange={event => {
          setQuery(event.currentTarget.value);
          setLimit(8);
        }} />
      </label>
      {failed && more && <p role="alert">{t("common.error.action")}</p>}
      <ul className="studio-run-list ft-tui-metrics">
        {matches.slice(0, limit).map((run) => {
          const events = Array.isArray(run.events) ? run.events : [];
          const latestEvents = [...events].reverse();
          const liveLossEv = latestEvents
            .find((ev) => ev.stage === "train_step" && typeof ev.loss === "number");
          const optimizerSteps = latestEvents.find((ev) => typeof ev.optimizer_steps === "number")?.optimizer_steps;
          const trainLoss = run.config_summary?.train_loss ?? liveLossEv?.loss;
          const fallbackSummary = run.config_summary?.colab_fallback;
          const fallbackEvent = fallbackSummary == null
            ? latestEvents.find((ev) => ev.colab_fallback || ev.stage === "colab_fallback")
            : undefined;
          const fallback = (fallbackSummary ?? fallbackEvent?.colab_fallback ?? fallbackEvent) as
            StudioColabFallbackState | undefined;
          const fallbackUsed = fallback?.fallback_triggered === true || run.config_summary?.gpu_fallback_used === true;
          const activeFallbackSpec = typeof fallback?.active_spec === "string" ? fallback.active_spec : "";
          const autoShutdown = run.config_summary?.gpu_auto_shutdown === true;
          const durationLabel = formatRunDuration(run.created_at, run.updated_at);
          const extractedVecId =
            run.kind === "steering_extract" && typeof run.config_summary?.vector_id === "string"
              ? run.config_summary.vector_id
              : "";
          const localRunHint =
            typeof run.config_summary?.local_run_hint === "string"
              ? run.config_summary.local_run_hint
              : "";
          return (
            <li key={run.run_id} className="studio-run-item">
              <div className="studio-run-meta">
                <div className="studio-run-head">
                  <div>
                    <code>{run.run_id}</code> · <strong>{run.kind}</strong> · <span>{formatRunStatus(run.status, t)}</span>
                    {durationLabel && <span> · <span className="d5-badge">{durationLabel}</span></span>}
                    {autoShutdown && (
                      <span> · <span className="d5-badge">{t("studio.gpuAutoShutdownBadge")}</span></span>
                    )}
                    {fallbackUsed && (
                      <span> · <span className="d5-badge">{t("studio.gpuFallbackUsed")}: {activeFallbackSpec || run.runtime_spec}</span></span>
                    )}
                    {typeof optimizerSteps === "number" && (
                      <span> · {t("studio.optimizerSteps")}: <strong>{optimizerSteps}</strong></span>
                    )}
                    {trainLoss !== undefined && trainLoss !== null && (
                      <span> · {t("studio.trainLossLabel")}: <strong>{String(trainLoss)}</strong></span>
                    )}
                  </div>
                  {isActiveStudioStatus(run.status) && (
                    <button
                      type="button"
                      className="secondary-action studio-cancel-btn"
                      disabled={cancellingRunId === run.run_id}
                      onClick={() => void cancelActiveRun(run.run_id)}
                    >
                      {cancellingRunId === run.run_id ? t("studio.cancellingRun") : t("studio.cancelRun")}
                    </button>
                  )}
                </div>
                <div>{run.base_model || t("studio.historyUnknown")} · {run.created_at}</div>
                {run.unavailable_artifacts?.map(key => <div className="action-error" key={key}>
                  {t("studio.historyMissing")} · {key}
                </div>)}
                <button type="button" className="secondary-action studio-run-toggle" aria-expanded={expanded === run.run_id}
                  onClick={() => setExpanded(expanded === run.run_id ? "" : run.run_id)}>
                  {t("studio.historyDetails")}
                </button>
                {expanded === run.run_id && <Evidence run={run} />}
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
                    {t("studio.adapterDownloaded")}: <code>{run.artifacts.adapter_zip_path}</code>{" "}
                    {run.kind === "finetune" && !run.unavailable_artifacts?.includes("adapter_zip_path") && (
                      <a className="secondary-action" href={`#/eval?run=${encodeURIComponent(run.run_id)}`}>
                        {t("studio.testAdapterInEval")}
                      </a>
                    )}
                  </div>
                )}
                {extractedVecId && (
                  <div className="studio-path">
                    <a className="secondary-action" href={`#/eval?vector=${encodeURIComponent(extractedVecId)}`}>
                      {t("studio.openVectorInEval")}
                    </a>
                  </div>
                )}
                {run.artifacts.exported_model_path && (
                  <div className="studio-path">
                    {t("studio.exportArtifactPath")}: <code>{run.artifacts.exported_model_path}</code>
                  </div>
                )}
                {localRunHint && (
                  <div className="studio-path">
                    {t("studio.localRunHint")}: <code>{localRunHint}</code>
                  </div>
                )}
                {run.artifacts.notebook_path && (
                  <div className="studio-path">
                    <code>{run.artifacts.notebook_path}</code>
                  </div>
                )}
                {!hideTelemetryOutputs && (events.length > 0 || isActiveStudioStatus(run.status)) && (
                  <RunLiveTelemetryPanel run={run} />
                )}
                {run.error && <div className="action-error">{run.error}</div>}
              </div>
            </li>
          );
        })}
      </ul>
      {matches.length > limit && <button type="button" className="secondary-action"
        onClick={() => setLimit(limit + 8)}>{t("studio.historyMore")}</button>}
      <RunComparePanel runs={runs} />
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
            className={onSetup ? "primary-action" : "secondary-action"}
            onClick={() => setForkDrawerOpen(true)}
          >
            {onSetup ? (vi ? "Fork · Không gian huấn luyện" : "Fork · Training workspace") : forkCopy.openButton}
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
