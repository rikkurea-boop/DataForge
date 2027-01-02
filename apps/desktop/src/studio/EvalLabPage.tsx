import { type ComponentProps, type ReactNode, Fragment, Suspense, lazy, useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import {
  desktopIpc,
  subscribeStudioRefresh,
  type StudioAdapterComparison,
  type StudioBakeMode,
  type StudioComparison,
  type StudioExecutionMode,
  type StudioExportFormat,
  type StudioModelExportResult,
  type StudioRun,
  type StudioStreamBakeResult,
  type StudioStreamSurgeryMode,
  type StudioVector,
} from "../desktopIpc";
import { isActiveStudioStatus } from "../runStatus";
import { canListenTauriEvents } from "./studioHelpers";
import { InfoPopover } from "../ContextHelp";
import { useI18n } from "../i18n";
import {
  evalCellIds,
  flushEvalDraft,
  loadEvalDraft,
  saveEvalDraft,
  type EvalCellTab,
} from "../studioDrafts";
import { computeWordDiff, type DiffSegment } from "../textDiff";
import {
  appendOutput,
  pushToast,
  subscribeRefreshScopes,
} from "../workbenchBus";
import type { StudioPageProps } from "../StudioPages";
import { usePendingBehaviorFlag } from "../behaviorFlagStore";
import {
  ColabCell,
  NotebookToolbar,
  formatRunStatus,
  formatStudioError,
  readQueryParamFromHash,
} from "./NotebookWidgets";
import { isSeq2SeqModelName } from "./modelStudioConstants";
import type { MergeStackStepModel } from "./MergeStackPanel";

const BehaviorLabWorkspace = /* @__PURE__ */ lazy(() => import("../BehaviorLabWorkspace").then((m) => ({ default: m.BehaviorLabWorkspace })));
const EvalLabV4Panel = /* @__PURE__ */ lazy(() => import("../EvalLabV4Panel").then((m) => ({ default: m.EvalLabV4Panel })));
const HuggingFaceHubPushPanel = /* @__PURE__ */ lazy(() => import("../HuggingFaceHubPanel").then((m) => ({ default: m.HuggingFaceHubPushPanel })));
const MergeStackPanel = /* @__PURE__ */ lazy(() => import("./MergeStackPanel").then((m) => ({ default: m.MergeStackPanel })));
const VectorInspectorSection = /* @__PURE__ */ lazy(() => import("../WeightVectorInspector").then((m) => ({ default: m.VectorInspectorSection })));
const WeightInspectorSection = /* @__PURE__ */ lazy(() => import("../WeightVectorInspector").then((m) => ({ default: m.WeightInspectorSection })));

type MergeStackNoticeAction = "preview" | "export" | "undo";

const MERGE_STACK_IPC_PENDING_COPY: Record<"en" | "vi", Record<MergeStackNoticeAction, string>> = {
  en: {
    preview:
      "Supply matrices for a numerical preview. Without matrices only the plan is validated. Use CLI parity: dforge surgery merge-stack-preview.",
    export:
      "Live Tauri IPC execution for GGUF export gating is pending backend adapter selection. Use CLI parity: dforge surgery merge-stack-gate.",
    undo:
      "Live Tauri IPC execution for snapshot undo is pending backend adapter selection. Use CLI parity: dforge surgery merge-stack-preview / merge-stack-gate.",
  },
  vi: {
    preview:
      "Nhập ma trận để xem trước. Thiếu ma trận thì chỉ kiểm tra kế hoạch. Dùng CLI tương đương: dforge surgery merge-stack-preview.",
    export:
      "Thực thi Tauri IPC trực tiếp cho cổng xuất GGUF đang chờ chọn adapter backend. Dùng CLI tương đương: dforge surgery merge-stack-gate.",
    undo:
      "Thực thi Tauri IPC trực tiếp cho hoàn tác snapshot đang chờ chọn adapter backend. Dùng CLI tương đương: dforge surgery merge-stack-preview / merge-stack-gate.",
  },
};

function EvalFormCell({ children, footer, ...cell }: ComponentProps<typeof ColabCell> & { footer?: ReactNode }) {
  return (
    <ColabCell {...cell}>
      <div className="eval-tui-section">{children}</div>
      {footer}
    </ColabCell>
  );
}

function DiffText({ segments }: { segments: DiffSegment[] }) {
  return (
    <>
      {segments.map((seg, idx) =>
        seg.kind === "equal" ? (
          <Fragment key={idx}>{seg.text}</Fragment>
        ) : (
          <mark key={idx} className={seg.kind === "ins" ? "diff-ins" : "diff-del"}>
            {seg.text}
          </mark>
        ),
      )}
    </>
  );
}

function parseBatchLines(raw: string): string[] {
  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .slice(0, 16);
}

export function EvalLabPage(props: StudioPageProps) {
  return <EvalLabContent key={props.workspace?.workspaceId ?? "__default__"} {...props} />;
}

function EvalLabContent({
  ready,
  workspace,
  backend,
  droppedWeights = null,
  onConsumeDroppedWeights,
  onChooseWorkspace,
  onInitializeWorkspace,
}: StudioPageProps) {
  const { language, t } = useI18n();
  const tRef = useRef(t);
  tRef.current = t;
  const draftWsKey = workspace?.workspaceId || "__default__";
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  const [initialDraft] = useState(() => loadEvalDraft(draftWsKey));
  const [highlightDiff, setHighlightDiff] = useState(true);
  const [droppedWeightPath, setDroppedWeightPath] = useState<string | null>(null);
  const [vectors, setVectors] = useState<StudioVector[]>([]);
  const [studioRuns, setStudioRuns] = useState<StudioRun[]>([]);
  const [finetuneRuns, setFinetuneRuns] = useState<StudioRun[]>([]);
  const [selectedRunId, setSelectedRunId] = useState(() => initialDraft.selectedRunId ?? "");
  const [adapterPrompt, setAdapterPrompt] = useState(() => initialDraft.adapterPrompt ?? "");
  const [adapterBatchMode, setAdapterBatchMode] = useState(() => initialDraft.adapterBatchMode ?? false);
  const [adapterComparison, setAdapterComparison] = useState<StudioAdapterComparison | null>(null);
  const [selectedVectorId, setSelectedVectorId] = useState(() => initialDraft.selectedVectorId ?? "");
  const [prompt, setPrompt] = useState(() => initialDraft.prompt ?? "");
  const [steeringBatchMode, setSteeringBatchMode] = useState(() => initialDraft.steeringBatchMode ?? false);
  const [alpha, setAlpha] = useState(() => initialDraft.alpha ?? "1.0");
  const [bakeMode, setBakeMode] = useState<StudioBakeMode>(() => initialDraft.bakeMode ?? "none");
  const [executionMode, setExecutionMode] = useState<StudioExecutionMode>("notebook_fallback");
  const [comparison, setComparison] = useState<StudioComparison | null>(null);
  const [exportRunId, setExportRunId] = useState(() => initialDraft.exportRunId ?? "");
  const [exportVectorId, setExportVectorId] = useState(() => initialDraft.exportVectorId ?? "");
  const [exportFormat, setExportFormat] = useState<StudioExportFormat>(() => initialDraft.exportFormat ?? "gguf_q4_k_m");
  const [exportBakeMode, setExportBakeMode] = useState<StudioBakeMode>(() => initialDraft.exportBakeMode ?? "none");
  const [exportOutputName, setExportOutputName] = useState(() => initialDraft.exportOutputName ?? "");
  const [exportResult, setExportResult] = useState<StudioModelExportResult | null>(null);
  const [streamSourcePath, setStreamSourcePath] = useState(() => initialDraft.streamSourcePath ?? "");
  const [streamMode, setStreamMode] = useState<StudioStreamSurgeryMode>(() => initialDraft.streamMode ?? "orthogonalize");
  const [streamVectorId, setStreamVectorId] = useState(() => initialDraft.streamVectorId ?? "");
  const [streamAlpha, setStreamAlpha] = useState(() => initialDraft.streamAlpha ?? "1.0");
  const [streamLayerScale, setStreamLayerScale] = useState(() => initialDraft.streamLayerScale ?? "1.0");
  const [streamLayersText, setStreamLayersText] = useState(() => initialDraft.streamLayersText ?? "");
  const [streamSubmodules, setStreamSubmodules] = useState<string[]>(["o_proj", "down_proj"]);
  const [streamOutputName, setStreamOutputName] = useState(() => initialDraft.streamOutputName ?? "");
  const [streamResult, setStreamResult] = useState<StudioStreamBakeResult | null>(null);
  const [streamingBusy, setStreamingBusy] = useState(false);
  const [mergeStackSteps, setMergeStackSteps] = useState<MergeStackStepModel[]>([]);
  const [mergeStackNoticeAction, setMergeStackNoticeAction] = useState<MergeStackNoticeAction | null>(null);
  const [modelName, setModelName] = useState("");
  const [sizeB, setSizeB] = useState("");
  const [vram, setVram] = useState("");
  const [benchInput, setBenchInput] = useState("");
  const [benchBusy, setBenchBusy] = useState<string>("");
  const [benchResult, setBenchResult] = useState<Record<string, unknown> | null>(null);
  const runBenchmarkTool = useCallback(async (kind: "settings_finder" | "quant_plan" | "mlx_eval" | "moe_cache_eval" | "pareto_eval" | "lora_merge") => {
    setBenchBusy(kind);
    try {
      setBenchResult(null);
      const sizing = { model_params_b: Number(sizeB), available_vram_gb: Number(vram) };
      if ((kind === "settings_finder" || kind === "quant_plan") && !(sizing.model_params_b > 0 && sizing.available_vram_gb > 0)) {
        throw new Error(language === "vi" ? "Nhập số tham số và VRAM." : "Enter model size and VRAM.");
      }
      const input = () => {
        const value = JSON.parse(benchInput.trim() || "{}");
        if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Expected JSON object");
        return value;
      };
      const res = kind === "settings_finder" ? await desktopIpc.benchmarkSettingsFinder(sizing)
        : kind === "quant_plan" ? await desktopIpc.benchmarkQuantPlan({ ...sizing, base_model: modelName })
        : kind === "mlx_eval" ? await desktopIpc.benchmarkMlxEval({ model: modelName })
        : kind === "moe_cache_eval" ? await desktopIpc.benchmarkMoeCacheEval(input())
        : kind === "pareto_eval" ? await desktopIpc.benchmarkParetoEval(input())
        : await desktopIpc.benchmarkLoraMerge(mergeStackSteps.length ? { ...input(), steps: mergeStackSteps } : input());
      setBenchResult(res);
    } catch (err) {
      setBenchResult({ ok: false, tool: kind, error: err instanceof Error ? err.message : String(err) });
    } finally {
      setBenchBusy("");
    }
  }, [mergeStackSteps, modelName, sizeB, vram, benchInput, language]);
  const handleMergeStackPreview = useCallback(() => {
    setMergeStackNoticeAction("preview");
    void runBenchmarkTool("lora_merge");
  }, [runBenchmarkTool]);
  const handleMergeStackExport = useCallback(() => {
    setMergeStackNoticeAction("export");
  }, []);
  const handleMergeStackUndo = useCallback(() => {
    setMergeStackNoticeAction("undo");
  }, []);
  const [confirmedStreamTarget, setConfirmedStreamTarget] = useState<string | null>(null);
  const streamTarget = JSON.stringify([streamSourcePath.trim(), streamMode, streamVectorId, streamAlpha, streamLayerScale, streamLayersText, streamSubmodules, streamOutputName.trim()]);
  const streamConfirmed = confirmedStreamTarget === streamTarget;
  useEffect(() => { setConfirmedStreamTarget(null); }, [streamTarget, ready]);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const pendingBehaviorFlag = usePendingBehaviorFlag();
  const [activeCell, setActiveCell] = useState<EvalCellTab>(() => {
    if (pendingBehaviorFlag || readQueryParamFromHash("tab") === "behavior") return "behavior";
    if (readQueryParamFromHash("vector") && !readQueryParamFromHash("run")) return "steering";
    return initialDraft.activeCell ?? "adapters";
  });
  const showBehavior = activeCell === "all" || activeCell === "behavior";
  const [behaviorOpened, setBehaviorOpened] = useState(showBehavior);
  const behaviorTabId = useId();
  useEffect(() => {
    if (showBehavior) setBehaviorOpened(true);
  }, [showBehavior]);
  useEffect(() => {
    if (pendingBehaviorFlag) {
      setActiveCell("behavior");
      setCollapsedCells((prev) => prev.filter((item) => item !== "behavior"));
    }
  }, [pendingBehaviorFlag]);
  const showRubrics = activeCell === "all" || activeCell === "rubrics";
  const [rubricsOpened, setRubricsOpened] = useState(showRubrics);
  const [evalHistoryNonce, setEvalHistoryNonce] = useState(0);
  const [clearNonce, setClearNonce] = useState(0);
  const rubricsTabId = useId();
  useEffect(() => {
    if (showRubrics) setRubricsOpened(true);
  }, [showRubrics]);
  const [collapsedCells, setCollapsedCells] = useState<string[]>(
    () => initialDraft.collapsedCells ?? [],
  );

  useEffect(() => {
    saveEvalDraft(draftWsKey, {
      activeCell,
      collapsedCells,
      selectedRunId, selectedVectorId, exportRunId, exportVectorId, streamVectorId,
      adapterPrompt,
      adapterBatchMode,
      prompt,
      steeringBatchMode,
      alpha,
      bakeMode,
      exportFormat,
      exportBakeMode,
      exportOutputName,
      streamSourcePath,
      streamMode,
      streamAlpha,
      streamLayerScale,
      streamLayersText,
      streamOutputName,
    }, true);
  }, [
    draftWsKey,
    activeCell,
    collapsedCells,
    selectedRunId, selectedVectorId, exportRunId, exportVectorId, streamVectorId,
    adapterPrompt,
    adapterBatchMode,
    prompt,
    steeringBatchMode,
    alpha,
    bakeMode,
    exportFormat,
    exportBakeMode,
    exportOutputName,
    streamSourcePath,
    streamMode,
    streamAlpha,
    streamLayerScale,
    streamLayersText,
    streamOutputName,
  ]);
  useEffect(() => () => flushEvalDraft(draftWsKey), [draftWsKey]);

  const serverMode = useRef<StudioExecutionMode | null>(null);
  const refreshSequence = useRef(0);
  const refreshEvalOverview = useCallback(async (preserveError = false) => {
    if (!mounted.current) return;
    const sequence = ++refreshSequence.current;
    const isCurrent = () => mounted.current && sequence === refreshSequence.current;
    try {
      const ov = await desktopIpc.studioOverview();
      if (!isCurrent()) return;
      const hashRun = readQueryParamFromHash("run");
      if (hashRun && !ov.runs.some(run => run.run_id === hashRun) && ov.counts.runs > ov.runs.length) {
        ov.runs = (await desktopIpc.studioRunsList()).runs;
        if (!isCurrent()) return;
      }
      setVectors(ov.vectors);
      setStudioRuns(ov.runs);
      const ftRuns = ov.runs.filter((run) => run.kind === "finetune");
      setFinetuneRuns(ftRuns);
      if (serverMode.current !== ov.colab.execution_mode) {
        serverMode.current = ov.colab.execution_mode;
        setExecutionMode(ov.colab.execution_mode);
      }
      const hashVector = readQueryParamFromHash("vector");
      setSelectedVectorId((prev) => {
        if (hashVector && ov.vectors.some((v) => v.vector_id === hashVector)) return hashVector;
        if (prev && ov.vectors.some((v) => v.vector_id === prev)) return prev;
        return ov.vectors[0]?.vector_id ?? "";
      });
      setExportVectorId((prev) => ov.vectors.some((v) => v.vector_id === prev) ? prev : "");
      setStreamVectorId((prev) => {
        if (prev && ov.vectors.some((v) => v.vector_id === prev)) return prev;
        return ov.vectors[0]?.vector_id ?? "";
      });
      const selectable = ftRuns.filter((run) => run.artifacts.adapter_zip_path &&
        !run.unavailable_artifacts?.includes("adapter_zip_path"));
      if (hashRun && !selectable.some(run => run.run_id === hashRun)) {
        setSelectedRunId("");
        setExportRunId("");
        setErrorMsg(tRef.current("studio.historyMissing"));
        return;
      }
      const preferredRunId =
        hashRun && selectable.some((run) => run.run_id === hashRun)
          ? hashRun
          : selectable[0]?.run_id ?? "";
      setSelectedRunId((prev) => {
        if (hashRun && selectable.some((run) => run.run_id === hashRun)) return hashRun;
        if (prev && selectable.some((run) => run.run_id === prev)) return prev;
        return preferredRunId;
      });
      setExportRunId((prev) => {
        if (prev && selectable.some((run) => run.run_id === prev)) return prev;
        return preferredRunId;
      });
    } catch {
      if (isCurrent() && !preserveError) setErrorMsg(tRef.current("common.error.action"));
    }
  }, []);

  useEffect(() => {
    if (!ready) return;
    void refreshEvalOverview();
    const unsubscribe = subscribeStudioRefresh(() => void refreshEvalOverview(true), canListenTauriEvents());
    return () => {
      unsubscribe();
      refreshSequence.current += 1;
    };
  }, [ready, refreshEvalOverview]);

  const hasActiveRun = studioRuns.some(run => isActiveStudioStatus(run.status));
  useEffect(() => {
    if (!ready || !hasActiveRun) return;
    let stopped = false;
    const poll = async () => {
      await refreshEvalOverview(true);
      if (!stopped) timer = window.setTimeout(poll, 5000);
    };
    let timer = window.setTimeout(poll, 5000);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [ready, hasActiveRun, refreshEvalOverview]);

  useEffect(() => {
    if (!ready) return;
    return subscribeRefreshScopes(["eval", "studio", "workspace"], () => {
      setEvalHistoryNonce((nonce) => nonce + 1);
      void refreshEvalOverview(true);
    });
  }, [ready, refreshEvalOverview]);

  useEffect(() => {
    if (!droppedWeights) return;
    setDroppedWeightPath(droppedWeights.sourcePath);
    setStreamSourcePath(droppedWeights.sourcePath);
    setActiveCell((prev) => (prev === "all" || prev === "surgery" ? prev : "adapters"));
    onConsumeDroppedWeights?.();
  }, [droppedWeights, onConsumeDroppedWeights]);

  useEffect(() => {
    const syncHashParams = () => {
      if (readQueryParamFromHash("tab") === "behavior") {
        setActiveCell("behavior");
      }
      const hashRun = readQueryParamFromHash("run");
      if (hashRun) {
        setSelectedRunId("");
        setExportRunId("");
        if (ready) void refreshEvalOverview();
        setActiveCell("adapters");
      }
      const hashVector = readQueryParamFromHash("vector");
      if (hashVector) {
        setSelectedVectorId(hashVector);
        if (!hashRun) setActiveCell("steering");
      }
    };
    window.addEventListener("hashchange", syncHashParams);
    return () => window.removeEventListener("hashchange", syncHashParams);
  }, [ready, refreshEvalOverview]);

  async function runAdapterCompare() {
    if (!selectedRunId || !adapterPrompt.trim() || busy) return;
    const batchLines = adapterBatchMode ? parseBatchLines(adapterPrompt) : [];
    const primaryPrompt = batchLines[0] ?? adapterPrompt.trim();
    if (!primaryPrompt) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await desktopIpc.studioAdapterCompare({
        runId: selectedRunId,
        prompt: primaryPrompt,
        ...(adapterBatchMode && batchLines.length > 0 ? { prompts: JSON.stringify(batchLines) } : {}),
        runtimeSpec: "",
        executionMode,
      });
      if (!mounted.current) return;
      setAdapterComparison(res.comparison);
      appendOutput({
        level: "success",
        source: "eval",
        message: `${t("eval.adapterComparisonTitle")} (${res.comparison.mode})`,
      });
    } catch (err) {
      setErrorMsg(formatStudioError(err, t));
    } finally {
      setBusy(false);
      void refreshEvalOverview(true);
    }
  }

  async function runCompare() {
    if (!selectedVectorId || !prompt.trim() || busy) return;
    const batchLines = steeringBatchMode ? parseBatchLines(prompt) : [];
    const primaryPrompt = batchLines[0] ?? prompt.trim();
    if (!primaryPrompt) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await desktopIpc.studioSteeringCompare({
        vectorId: selectedVectorId,
        prompt: primaryPrompt,
        ...(steeringBatchMode && batchLines.length > 0 ? { prompts: JSON.stringify(batchLines) } : {}),
        alpha,
        bakeMode,
        executionMode,
      });
      if (!mounted.current) return;
      setComparison(res.comparison);
      appendOutput({
        level: "success",
        source: "eval",
        message: `${t("eval.comparisonTitle")} (Δ ${res.comparison.trait_score_delta >= 0 ? `+${res.comparison.trait_score_delta}` : res.comparison.trait_score_delta})`,
      });
    } catch (err) {
      setErrorMsg(formatStudioError(err, t));
    } finally {
      setBusy(false);
      void refreshEvalOverview(true);
    }
  }

  async function runModelExport() {
    if (busy) return;
    const selectedAdapter = finetuneRuns.find((r) => r.run_id === exportRunId);
    const seq2seqExport = selectedAdapter ? isSeq2SeqModelName(selectedAdapter.base_model) : false;
    const effectiveVecId = seq2seqExport ? "" : exportVectorId;
    const effectiveFormat: StudioExportFormat = seq2seqExport ? "hf_merged" : exportFormat;
    const effectiveBake: StudioBakeMode =
      !effectiveVecId || seq2seqExport
        ? "none"
        : exportBakeMode === "none"
          ? "bias_shift"
          : exportBakeMode;
    if (!exportRunId && !effectiveVecId) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await desktopIpc.studioModelExport({
        ...(exportRunId ? { runId: exportRunId } : {}),
        ...(effectiveVecId ? { vectorId: effectiveVecId } : {}),
        exportFormat: effectiveFormat,
        bakeMode: effectiveBake,
        alpha,
        ...(exportOutputName.trim() ? { outputName: exportOutputName.trim() } : {}),
        runtimeSpec: "",
        executionMode,
      });
      if (!mounted.current) return;
      setExportResult(res);
      pushToast({ kind: "success", title: t("eval.exportResultReady") });
      appendOutput({ level: "success", source: "export", message: `${res.export_format} (${res.run.status})` });
    } catch (err) {
      setErrorMsg(formatStudioError(err, t));
    } finally {
      setBusy(false);
      void refreshEvalOverview(true);
    }
  }

  async function runStreamSurgery() {
    if (!ready || !streamConfirmed || !streamSourcePath.trim() || streamSubmodules.length === 0 || busy || streamingBusy) return;
    if (streamMode !== "layer_scale" && !streamVectorId) return;
    const rawTokens = streamLayersText
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
    const parsedLayers: number[] = [];
    for (const token of rawTokens) {
      const n = Number(token);
      if (!Number.isInteger(n) || n < 0) {
        setErrorMsg(t("common.error.action"));
        return;
      }
      parsedLayers.push(n);
    }
    setConfirmedStreamTarget(null);
    setStreamingBusy(true);
    setErrorMsg(null);
    try {
      const res = await desktopIpc.studioWeightsStreamBake({
        sourcePath: streamSourcePath.trim(),
        mode: streamMode,
        ...(streamMode !== "layer_scale" && streamVectorId ? { vectorId: streamVectorId } : {}),
        ...(streamOutputName.trim() ? { outputName: streamOutputName.trim() } : {}),
        ...(streamMode !== "layer_scale" ? { alpha: streamAlpha } : { layerScale: streamLayerScale }),
        ...(parsedLayers.length > 0 ? { layerIndices: JSON.stringify(parsedLayers) } : {}),
        targetSubmodules: JSON.stringify(streamSubmodules),
      });
      if (!mounted.current) return;
      setStreamResult(res);
      void refreshEvalOverview(true);
    } catch (err) {
      setErrorMsg(formatStudioError(err, t));
    } finally {
      setStreamingBusy(false);
    }
  }

  const downloadedAdapters = useMemo(() => finetuneRuns.filter(
    (run) => Boolean(run.artifacts.adapter_zip_path) || run.status === "completed",
  ), [finetuneRuns]);
  const selectableAdapters = useMemo(() => finetuneRuns.filter((run) => run.artifacts.adapter_zip_path && !run.unavailable_artifacts?.includes("adapter_zip_path")), [finetuneRuns]);
  const selectedExportAdapter = selectableAdapters.find((run) => run.run_id === exportRunId);
  const exportIsSeq2Seq = selectedExportAdapter
    ? isSeq2SeqModelName(selectedExportAdapter.base_model)
    : false;
  const effectiveExportFormat: StudioExportFormat = exportIsSeq2Seq ? "hf_merged" : exportFormat;
  const effectiveExportVectorId = exportIsSeq2Seq ? "" : exportVectorId;
  const adapterBatchRows = adapterComparison?.batch_results ?? [];
  const steeringBatchRows = comparison?.batch_results ?? [];
  const adapterBatchDiffs = useMemo(
    () => highlightDiff ? adapterComparison?.batch_results?.map((row) => computeWordDiff(row.base_output, row.finetuned_output)) ?? [] : [],
    [adapterComparison, highlightDiff],
  );
  const steeringBatchDiffs = useMemo(
    () => highlightDiff ? comparison?.batch_results?.map((row) => computeWordDiff(row.base_output, row.steered_output)) ?? [] : [],
    [comparison, highlightDiff],
  );
  const adapterSingleDiff = useMemo(
    () =>
      adapterComparison && adapterBatchRows.length <= 1
        ? computeWordDiff(adapterComparison.base_output, adapterComparison.finetuned_output)
        : null,
    [adapterComparison, adapterBatchRows.length],
  );
  const steeringSingleDiff = useMemo(
    () =>
      comparison && steeringBatchRows.length <= 1
        ? computeWordDiff(comparison.base_output, comparison.steered_output)
        : null,
    [comparison, steeringBatchRows.length],
  );

  if (!ready) {
    return (
      <ColabCell index={1} status="idle">
        <p className="d5-empty">{t("empty.eval.body")}</p>
        {onChooseWorkspace && (
          <div className="studio-empty-actions">
            <button
              className="primary-action"
              type="button"
              onClick={onChooseWorkspace}
              disabled={backend ? backend.state !== "connected" : false}
            >
              {t("home.openWorkspace")}
            </button>
            {workspace?.state === "missing" && onInitializeWorkspace && (
              <button
                className="secondary-action"
                type="button"
                onClick={onInitializeWorkspace}
              >
                {t("home.createWorkspace")}
              </button>
            )}
          </div>
        )}
      </ColabCell>
    );
  }

  const evalTabs: { id: EvalCellTab; label: string; labelId?: string }[] = [
    { id: "behavior", label: t("eval.cellBehavior"), labelId: behaviorTabId },
    { id: "adapters", label: t("eval.cellAdapters") },
    { id: "surgery", label: t("eval.cellSurgery") },
    { id: "steering", label: t("eval.cellSteering") },
    { id: "export", label: t("eval.cellExport") },
    { id: "rubrics", label: t("eval.cellRubrics"), labelId: rubricsTabId },
    { id: "all", label: t("studio.cellAll") },
  ];
  const allEvalCollapsed = evalCellIds.every((id) => collapsedCells.includes(id));

  function toggleEvalCell(id: string) {
    setCollapsedCells((prev) => (prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]));
  }

  function toggleCollapseAllEval() {
    setCollapsedCells(allEvalCollapsed ? [] : [...evalCellIds]);
  }

  function clearEvalOutputs() {
    setClearNonce((nonce) => nonce + 1);
    setAdapterComparison(null);
    setComparison(null);
    setStreamResult(null);
    setMergeStackNoticeAction(null);
    setExportResult(null);
    setErrorMsg(null);
  }

  return (
    <div className="ft-layout eval-lab">
      <NotebookToolbar
        tabs={evalTabs}
        active={activeCell}
        onSelect={setActiveCell}
        ariaLabel={t("eval.cellsAria")}
        runtimeBadge={t("eval.runtimeBadge", { adapters: downloadedAdapters.length, vectors: vectors.length })}
        allCollapsed={allEvalCollapsed}
        onToggleCollapseAll={toggleCollapseAllEval}
        collapseAllLabel={t("studio.collapseAll")}
        expandAllLabel={t("studio.expandAll")}
        onClearOutputs={clearEvalOutputs}
        clearOutputsLabel={t("studio.clearOutputs")}
      />
      {errorMsg && <div className="action-error" role="alert">{errorMsg}</div>}
      {(showBehavior || behaviorOpened) && <div hidden={!showBehavior}>
        <ColabCell
          index={0}
          status={pendingBehaviorFlag ? "active" : "idle"}
          ariaLabelledBy={behaviorTabId}
          collapsed={collapsedCells.includes("behavior")}
          onToggleCollapse={() => toggleEvalCell("behavior")}
          collapseLabel={t("studio.cellCollapse")}
          expandLabel={t("studio.cellExpand")}
          collapsedTitle={t("eval.cellBehavior")}
        >
          <Suspense fallback={null}>
            <BehaviorLabWorkspace workspace={workspace} clearNonce={clearNonce} />
          </Suspense>
        </ColabCell>
      </div>}
      {(activeCell === "all" || activeCell === "adapters") && (
      <>
      <EvalFormCell
        index={1}
        status={adapterComparison ? "done" : selectableAdapters.length > 0 ? "active" : "idle"}
        ariaLabelledBy="eval-adapters-title"
        onRun={() => void runAdapterCompare()}
        runDisabled={busy || !selectedRunId || !adapterPrompt.trim()}
        runLabel={`${t("studio.cellRun")}: ${t("eval.adaptersTitle")}`}
        collapsed={collapsedCells.includes("adapters")}
        onToggleCollapse={() => toggleEvalCell("adapters")}
        collapseLabel={t("studio.cellCollapse")}
        expandLabel={t("studio.cellExpand")}
        collapsedTitle={t("eval.adaptersTitle")}
      >
        <h2 className="eval-tui-legend" id="eval-adapters-title">{t("eval.adaptersTitle")}</h2>
        {downloadedAdapters.length === 0 ? (
          <p className="d5-subcopy">{t("eval.adaptersEmpty")}</p>
        ) : (
          <>
            <ul className="studio-run-list">
              {downloadedAdapters.map((run) => (
                <li key={run.run_id} className="studio-run-item">
                  <div className="studio-run-meta">
                    <div>
                      <code>{run.run_id}</code> · <strong>{run.base_model}</strong> · <span>{run.status === "interrupted" ? t("studio.runStatus.interrupted") : formatRunStatus(run.status, t)}</span>
                      {run.config_summary?.train_loss !== undefined && (
                        <span> · {t("studio.trainLossLabel")}: <strong>{String(run.config_summary.train_loss)}</strong></span>
                      )}
                    </div>
                    {run.artifacts.adapter_zip_path && (
                      <div className="studio-path">
                        {t("eval.adapterZipLabel")}: <code>{run.artifacts.adapter_zip_path}</code>
                      </div>
                    )}
                  </div>
                </li>
              ))}
            </ul>
            {selectableAdapters.length > 0 && (
              <div className="studio-stack studio-adapter-compare">
                <div className="studio-form-grid ft-surface-box">
                  <label className="studio-field">
                    <span>{t("eval.adapterSelect")}</span>
                    <select
                      value={selectedRunId}
                      onChange={(e) => setSelectedRunId(e.currentTarget.value)}
                      disabled={busy}
                    >
                      {selectableAdapters.map((run) => (
                        <option key={run.run_id} value={run.run_id}>
                          {run.run_id} · {run.base_model}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="studio-field">
                    <span>{t("eval.executionMode")}</span>
                    <select
                      value={executionMode}
                      onChange={(e) => setExecutionMode(e.currentTarget.value as StudioExecutionMode)}
                      disabled={busy}
                    >
                      <option value="notebook_fallback">{t("studio.modeNotebook")}</option>
                      <option value="colab_api">{t("studio.modeColabApi")}</option>
                      <option value="local">{t("studio.modeLocal")}</option>
                      <option value="local_mlx">{t("studio.modeLocalMlx")}</option>
                      <option value="ssh_remote">{t("studio.modeSshRemote")}</option>
                    </select>
                  </label>
                </div>
                <label className="studio-field ft-surface-box">
                  <span>{t("eval.adapterPromptLabel")}</span>
                  <textarea
                    rows={adapterBatchMode ? 4 : 3}
                    value={adapterPrompt}
                    placeholder={adapterBatchMode ? t("eval.batchPromptPlaceholder") : t("eval.adapterPromptPlaceholder")}
                    onChange={(e) => setAdapterPrompt(e.currentTarget.value)}
                    onKeyDown={(e) => {
                      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                        e.preventDefault();
                        void runAdapterCompare();
                      }
                    }}
                    disabled={busy}
                  />
                </label>
                <label className="studio-checkbox">
                  <input
                    type="checkbox"
                    checked={adapterBatchMode}
                    onChange={(e) => setAdapterBatchMode(e.currentTarget.checked)}
                    disabled={busy}
                  />
                  <span>{t("eval.batchModeToggle")}</span>
                </label>
                <div className="d5-actions">
                  <button
                    type="button"
                    className="primary-action"
                    disabled={busy || !selectedRunId || !adapterPrompt.trim()}
                    onClick={() => void runAdapterCompare()}
                  >
                    {t("eval.adapterRunCompare")}
                  </button>
                </div>
                {adapterComparison && (
                  <div className="studio-stack" aria-live="polite">
                    <div className="d5-toolbar">
                      <h3>{t("eval.adapterComparisonTitle")}</h3>
                      <div className="welcome-actions-row eval-diff-controls">
                        <label className="studio-checkbox">
                          <input
                            type="checkbox"
                            checked={highlightDiff}
                            onChange={(e) => setHighlightDiff(e.currentTarget.checked)}
                          />
                          <span>{t("eval.highlightDiff")}</span>
                        </label>
                        {adapterSingleDiff && (
                          <span className="d5-badge eval-diff-stats">
                            {t("eval.diffSummary", {
                              added: adapterSingleDiff.stats.added,
                              removed: adapterSingleDiff.stats.removed,
                              pct: adapterSingleDiff.stats.changePct,
                            })}
                          </span>
                        )}
                        <span className="d5-badge">{adapterComparison.mode}</span>
                        {adapterComparison.batch_summary && adapterBatchRows.length > 1 && (
                          <span className="d5-badge">
                            {t("eval.batchSummaryLine", {
                              count: adapterComparison.batch_summary.evaluated_count,
                              changed: adapterComparison.batch_summary.changed_count,
                              pct: adapterComparison.batch_summary.changed_vs_base_pct,
                            })}
                          </span>
                        )}
                      </div>
                    </div>
                    {adapterBatchRows.length > 1 ? (
                      <div className="eval-batch-table-wrap">
                        <table className="eval-batch-table">
                          <thead>
                            <tr>
                              <th>{t("eval.batchColPrompt")}</th>
                              <th>{t("eval.batchColBase")}</th>
                              <th>{t("eval.batchColAfter")}</th>
                              <th>{t("eval.batchColDelta")}</th>
                            </tr>
                          </thead>
                          <tbody>
                            {adapterBatchRows.map((row, index) => {
                              const rowDiff = adapterBatchDiffs[index];
                              return (
                                <tr key={`adp-batch-${row.index}`}>
                                  <td><pre className="eval-batch-pre">{row.prompt}</pre></td>
                                  <td><pre className="eval-batch-pre">{rowDiff ? <DiffText segments={rowDiff.left} /> : row.base_output}</pre></td>
                                  <td><pre className="eval-batch-pre">{rowDiff ? <DiffText segments={rowDiff.right} /> : row.finetuned_output}</pre></td>
                                  <td>
                                    <span className="d5-badge">
                                      {row.changed ? t("eval.changedYes") : t("eval.changedNo")}
                                    </span>
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <div className="eval-ab-grid">
                        <article className="eval-card">
                          <h3>{t("eval.baseOutput")}</h3>
                          <pre className="eval-pre">
                            {highlightDiff && adapterSingleDiff ? (
                              <DiffText segments={adapterSingleDiff.left} />
                            ) : (
                              adapterComparison.base_output
                            )}
                          </pre>
                        </article>
                        <article className="eval-card eval-card-steered">
                          <h3>{t("eval.finetunedOutput")}</h3>
                          <pre className="eval-pre">
                            {highlightDiff && adapterSingleDiff ? (
                              <DiffText segments={adapterSingleDiff.right} />
                            ) : (
                              adapterComparison.finetuned_output
                            )}
                          </pre>
                        </article>
                      </div>
                    )}
                    {adapterComparison.notebook_path && (
                      <p className="d5-subcopy">
                        {t("eval.generatedNotebook")}: <code>{adapterComparison.notebook_path}</code>
                      </p>
                    )}
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </EvalFormCell>

      </>
      )}
      {(["all", "adapters", "steering", "surgery"].includes(activeCell)) && (
        <>
          <div className="eval-tui-2col">
            <Suspense fallback={null}>
              <WeightInspectorSection
                runs={finetuneRuns}
                selectedAdapterRunId={selectedRunId}
                vectors={vectors}
                onBakeBusy={setStreamingBusy}
                droppedWeightPath={droppedWeightPath}
                onOverviewChanged={refreshEvalOverview}
                onAdapterEdited={setSelectedRunId}
                busy={busy || streamingBusy}
              />
            </Suspense>
            <Suspense fallback={null}>
              <VectorInspectorSection
                selectedVectorId={selectedVectorId}
                onOverviewChanged={refreshEvalOverview}
                onVectorCreated={setSelectedVectorId}
                busy={busy}
              />
            </Suspense>
          </div>
          {["all", "surgery"].includes(activeCell) && (
            <div className="studio-stack" data-testid="eval-merge-stack-section">
              <Suspense fallback={null}>
                <MergeStackPanel
                  locale={language}
                  stackId={streamOutputName.trim() || "default-merge-stack"}
                  steps={mergeStackSteps}
                  impactVerdict="MISSING"
                  currentDigest=""
                  evaluatedDigest={null}
                  busy={busy || streamingBusy}
                  onStepsChange={setMergeStackSteps}
                  onPreview={handleMergeStackPreview}
                  onExportGguf={handleMergeStackExport}
                  onUndoSnapshot={handleMergeStackUndo}
                />
              </Suspense>
              {mergeStackNoticeAction && (
                <p
                  className="d5-subcopy studio-boundary-note"
                  role="status"
                  aria-live="polite"
                  data-testid="merge-stack-ipc-notice"
                >
                  {MERGE_STACK_IPC_PENDING_COPY[language][mergeStackNoticeAction]}
                </p>
              )}
              <div className="ft-surface-box" style={{ marginTop: 12, padding: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <strong style={{ fontSize: "0.85rem" }}>
                    {language === "vi" ? "Benchmark & Tối ưu (App + MCP dataforge_eval)" : "Benchmark & Optimization (App + MCP dataforge_eval)"}
                  </strong>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                    <label>Model <input value={modelName} onChange={e => setModelName(e.target.value)} /></label>
                    <label>{language === "vi" ? "Tham số (tỷ)" : "Parameters (B)"} <input type="number" min="0" step="any" value={sizeB} onChange={e => setSizeB(e.target.value)} /></label>
                    <label>VRAM (GB) <input type="number" min="0" step="any" value={vram} onChange={e => setVram(e.target.value)} /></label>
                  </div>
                  <label>Pareto / MoE / LoRA · JSON
                    <textarea rows={3} style={{ width: "100%" }} value={benchInput} onChange={e => setBenchInput(e.target.value)}
                      placeholder={'{"candidates":[{"name":"A","score":85,"latency_ms":30}]}'} />
                  </label>
                  <small>MoE · trace_expert_ids, expert_size_bytes, fast_tier_slots · LoRA · matrices, task_deltas</small>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    {(["settings_finder", "quant_plan", "mlx_eval", "moe_cache_eval", "pareto_eval", "lora_merge"] as const).map((tool) => (
                      <button
                        key={tool}
                        type="button"
                        className="secondary-action"
                        disabled={benchBusy !== ""}
                        onClick={() => void runBenchmarkTool(tool)}
                      >
                        {benchBusy === tool ? "…" : ({
                          settings_finder: language === "vi" ? "Ước tính cấu hình" : "Estimate settings",
                          quant_plan: language === "vi" ? "Ước tính GGUF" : "Estimate GGUF",
                          mlx_eval: language === "vi" ? "Kiểm tra MLX" : "Probe MLX",
                          moe_cache_eval: language === "vi" ? "Mô phỏng MoE" : "Simulate MoE",
                          pareto_eval: "Pareto", lora_merge: language === "vi" ? "Xem trước LoRA" : "Preview LoRA",
                        })[tool]}
                      </button>
                    ))}
                  </div>
                </div>
                {benchResult && (
                  <pre style={{ marginTop: 8, maxHeight: 200, overflow: "auto", fontSize: 11 }}>
                    {JSON.stringify(benchResult, null, 2)}
                  </pre>
                )}
              </div>
            </div>
          )}
        </>
      )}
      {(activeCell === "all" || activeCell === "surgery") && (
      <EvalFormCell
        index={2}
        status={streamResult ? "done" : streamingBusy ? "active" : "idle"}
        ariaLabelledBy="stream-surgery-title"
        onRun={() => void runStreamSurgery()}
        running={streamingBusy}
        runDisabled={
          busy ||
          streamingBusy ||
          !streamConfirmed ||
          !streamSourcePath.trim() ||
          streamSubmodules.length === 0 ||
          (streamMode !== "layer_scale" && !streamVectorId)
        }
        runLabel={`${t("studio.cellRun")}: ${t("eval.streamSurgeryTitle")}`}
        collapsed={collapsedCells.includes("surgery")}
        onToggleCollapse={() => toggleEvalCell("surgery")}
        collapseLabel={t("studio.cellCollapse")}
        expandLabel={t("studio.cellExpand")}
        collapsedTitle={t("eval.streamSurgeryTitle")}
      >
        <div className="eval-tui-legend">
          <div className="d5-inline-head">
            <h2 id="stream-surgery-title">{t("eval.streamSurgeryTitle")}</h2>
            <InfoPopover label={t("studio.infoPopoverLabel")} text={t("eval.streamSurgerySubtitle")} />
          </div>
          <span className="d5-badge">{t("studio.localReadySurgery")}</span>
        </div>
        <p className="d5-subcopy studio-boundary-note" data-testid="eval-surgery-boundary-note">
          {t("eval.surgeryBoundaryNote")}
        </p>
        <div className="studio-form-grid ft-surface-box">
          <label className="studio-field studio-span-full">
            <span>{t("eval.streamSourcePath")}</span>
            <input
              type="text"
              value={streamSourcePath}
              placeholder={t("eval.streamSourcePlaceholder")}
              onChange={(e) => setStreamSourcePath(e.currentTarget.value)}
              disabled={busy || streamingBusy}
            />
          </label>
          <label className="studio-field">
            <span>{t("eval.streamMode")}</span>
            <select
              value={streamMode}
              onChange={(e) => setStreamMode(e.currentTarget.value as StudioStreamSurgeryMode)}
              disabled={busy || streamingBusy}
            >
              <option value="orthogonalize">{t("eval.streamModeOrthogonalize")}</option>
              <option value="bias_shift">{t("eval.streamModeBiasShift")}</option>
              <option value="layer_scale">{t("eval.streamModeLayerScale")}</option>
            </select>
          </label>
          {streamMode !== "layer_scale" ? (
            <>
              <label className="studio-field">
                <span>{t("eval.streamVector")}</span>
                <select
                  value={streamVectorId}
                  onChange={(e) => setStreamVectorId(e.currentTarget.value)}
                  disabled={busy || streamingBusy}
                >
                  <option value="">{t("eval.chooseVector")}</option>
                  {vectors.map((v) => (
                    <option key={`stream-v-${v.vector_id}`} value={v.vector_id}>
                      {v.trait} · {v.base_model}
                    </option>
                  ))}
                </select>
              </label>
              <label className="studio-field">
                <span>{t("eval.streamAlpha")}</span>
                <input
                  type="text"
                  value={streamAlpha}
                  onChange={(e) => setStreamAlpha(e.currentTarget.value)}
                  disabled={busy || streamingBusy}
                />
              </label>
            </>
          ) : (
            <label className="studio-field">
              <span>{t("eval.streamLayerScale")}</span>
              <input
                type="text"
                value={streamLayerScale}
                onChange={(e) => setStreamLayerScale(e.currentTarget.value)}
                disabled={busy || streamingBusy}
              />
            </label>
          )}
          <label className="studio-field">
            <span>{t("eval.streamLayers")}</span>
            <input
              type="text"
              value={streamLayersText}
              placeholder={t("eval.streamLayersPlaceholder")}
              onChange={(e) => setStreamLayersText(e.currentTarget.value)}
              disabled={busy || streamingBusy}
            />
          </label>
          <label className="studio-field">
            <span>{t("eval.streamOutputName")}</span>
            <input
              type="text"
              value={streamOutputName}
              onChange={(e) => setStreamOutputName(e.currentTarget.value)}
              disabled={busy || streamingBusy}
            />
          </label>
        </div>
        <div className="wvi-submodules-block ft-surface-box">
          <span className="wvi-visual-label">{t("eval.streamSubmodules")}</span>
          <div className="wvi-submodule-checks">
            {["o_proj", "down_proj", "c_proj", "q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"].map((sub) => (
              <label key={`stream-sub-${sub}`} className="studio-checkbox">
                <input
                  type="checkbox"
                  aria-label={`stream:${sub}`}
                  checked={streamSubmodules.includes(sub)}
                  disabled={busy || streamingBusy}
                  onChange={() =>
                    setStreamSubmodules((prev) =>
                      prev.includes(sub) ? prev.filter((item) => item !== sub) : [...prev, sub],
                    )
                  }
                />
                <span>{sub}</span>
              </label>
            ))}
          </div>
        </div>
        <label className="studio-checkbox">
          <input type="checkbox" checked={streamConfirmed} disabled={busy || streamingBusy}
            onChange={(event) => setConfirmedStreamTarget(event.target.checked ? streamTarget : null)} />
          {t("eval.confirmStreamSurgery")}
        </label>
        {streamMode === "bias_shift" && (
          <div className="wvi-notice" data-testid="stream-bias-shift-notice">
            {t("eval.streamBiasShiftNotice")}
          </div>
        )}
        <div className="d5-actions">
          <button
            type="button"
            className="primary-action"
            disabled={
              busy ||
              streamingBusy ||
              !streamConfirmed ||
              !streamSourcePath.trim() ||
              streamSubmodules.length === 0 ||
              (streamMode !== "layer_scale" && !streamVectorId)
            }
            onClick={() => void runStreamSurgery()}
          >
            {streamingBusy ? t("eval.streamRunning") : t("eval.streamRunBtn")}
          </button>
        </div>
        {streamResult && (
          <div className="studio-stack" data-testid="stream-surgery-result" aria-live="polite">
            <p className="d5-subcopy">
              <strong>{t("eval.streamResultSaved")}:</strong> <code>{streamResult.output_dir}</code>
            </p>
            <p className="d5-subcopy">
              shards {streamResult.surgery.modified_shards}/{streamResult.surgery.shard_count} · untouched{" "}
              {streamResult.surgery.copied_untouched_shards} · tensors {streamResult.surgery.modified_tensors} ·
              synthesized biases {streamResult.surgery.synthesized_biases} · TBW{" "}
              {streamResult.surgery.estimated_ssd_tbw_pct_of_600tbw}%
            </p>
            {streamResult.surgery.warnings && streamResult.surgery.warnings.length > 0 && (
              <div className="wvi-notice" role="alert" data-testid="stream-surgery-warnings">
                {streamResult.surgery.warnings.map((warn, idx) => (
                  <div key={`sw-${idx}`}>{warn}</div>
                ))}
              </div>
            )}
          </div>
        )}
      </EvalFormCell>
      )}
      {(activeCell === "all" || activeCell === "steering") && (
      <>
      <EvalFormCell
        index={3}
        status={comparison ? "done" : selectedVectorId ? "active" : "idle"}
        ariaLabelledBy="eval-controls-title"
        onRun={() => void runCompare()}
        runDisabled={busy || !selectedVectorId || !prompt.trim()}
        runLabel={`${t("studio.cellRun")}: ${t("eval.controlsTitle")}`}
        collapsed={collapsedCells.includes("steering")}
        onToggleCollapse={() => toggleEvalCell("steering")}
        collapseLabel={t("studio.cellCollapse")}
        expandLabel={t("studio.cellExpand")}
        collapsedTitle={t("eval.controlsTitle")}
      >
        <h2 className="eval-tui-legend" id="eval-controls-title">{t("eval.controlsTitle")}</h2>
        <div className="studio-form-grid ft-surface-box">
          <label className="studio-field">
            <span>{t("eval.vector")}</span>
            <select
              value={selectedVectorId}
              onChange={(e) => setSelectedVectorId(e.currentTarget.value)}
              disabled={busy}
            >
              <option value="">{t("eval.chooseVector")}</option>
              {vectors.map((v) => (
                <option key={v.vector_id} value={v.vector_id}>
                  {v.trait} · {v.base_model}
                </option>
              ))}
            </select>
          </label>
          <label className="studio-field">
            <span>{t("eval.alphaSlider", { alpha })}</span>
            <input
              type="range"
              min="-20.0"
              max="20.0"
              step="0.25"
              value={alpha}
              onChange={(e) => setAlpha(e.currentTarget.value)}
              disabled={busy}
            />
          </label>
          <label className="studio-field">
            <span>{t("eval.bakeMode")}</span>
            <select
              value={bakeMode}
              onChange={(e) => setBakeMode(e.currentTarget.value as StudioBakeMode)}
              disabled={busy}
            >
              <option value="none">{t("eval.bakeNone")}</option>
              <option value="orthogonalize">{t("eval.bakeOrthogonalize")}</option>
              <option value="bias_shift">{t("eval.bakeBiasShift")}</option>
            </select>
          </label>
        </div>
        <label className="studio-field ft-surface-box">
          <span>{t("eval.promptLabel")}</span>
          <textarea
            rows={steeringBatchMode ? 4 : 3}
            value={prompt}
            placeholder={steeringBatchMode ? t("eval.batchPromptPlaceholder") : t("eval.promptPlaceholder")}
            onChange={(e) => setPrompt(e.currentTarget.value)}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                e.preventDefault();
                void runCompare();
              }
            }}
            disabled={busy}
          />
        </label>
        <label className="studio-checkbox">
          <input
            type="checkbox"
            checked={steeringBatchMode}
            onChange={(e) => setSteeringBatchMode(e.currentTarget.checked)}
            disabled={busy}
          />
          <span>{t("eval.batchModeToggle")}</span>
        </label>
        <div className="d5-actions">
          <button
            type="button"
            className="primary-action"
            disabled={busy || !selectedVectorId || !prompt.trim()}
            onClick={() => void runCompare()}
          >
            {t("eval.runCompare")}
          </button>
        </div>
      </EvalFormCell>


      {comparison && (
        <section className="d5-panel" aria-labelledby="eval-results-title">
          <div className="d5-toolbar">
            <h2 id="eval-results-title">{t("eval.comparisonTitle")}</h2>
            <div className="welcome-actions-row eval-diff-controls">
              <label className="studio-checkbox">
                <input
                  type="checkbox"
                  checked={highlightDiff}
                  onChange={(e) => setHighlightDiff(e.currentTarget.checked)}
                />
                <span>{t("eval.highlightDiff")}</span>
              </label>
              {steeringSingleDiff && (
                <span className="d5-badge eval-diff-stats">
                  {t("eval.diffSummary", {
                    added: steeringSingleDiff.stats.added,
                    removed: steeringSingleDiff.stats.removed,
                    pct: steeringSingleDiff.stats.changePct,
                  })}
                </span>
              )}
              <span className="d5-badge">
                {comparison.mode} · Δ {comparison.trait_score_delta >= 0 ? `+${comparison.trait_score_delta}` : comparison.trait_score_delta}
              </span>
              {comparison.batch_summary && steeringBatchRows.length > 1 && (
                <span className="d5-badge">
                  {t("eval.batchSummaryLine", {
                    count: comparison.batch_summary.evaluated_count,
                    changed: comparison.batch_summary.changed_count,
                    pct: comparison.batch_summary.changed_vs_base_pct,
                  })}
                </span>
              )}
            </div>
          </div>
          {steeringBatchRows.length > 1 ? (
            <div className="eval-batch-table-wrap">
              <table className="eval-batch-table">
                <thead>
                  <tr>
                    <th>{t("eval.batchColPrompt")}</th>
                    <th>{t("eval.batchColBase")}</th>
                    <th>{t("eval.batchColAfter")}</th>
                    <th>{t("eval.batchColDelta")}</th>
                  </tr>
                </thead>
                <tbody>
                  {steeringBatchRows.map((row, index) => {
                    const rowDiff = steeringBatchDiffs[index];
                    return (
                      <tr key={`steer-batch-${row.index}`}>
                        <td><pre className="eval-batch-pre">{row.prompt}</pre></td>
                        <td><pre className="eval-batch-pre">{rowDiff ? <DiffText segments={rowDiff.left} /> : row.base_output}</pre></td>
                        <td><pre className="eval-batch-pre">{rowDiff ? <DiffText segments={rowDiff.right} /> : row.steered_output}</pre></td>
                        <td>
                          <span className="d5-badge">
                            {row.trait_score_delta >= 0 ? `+${row.trait_score_delta}` : row.trait_score_delta}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="eval-ab-grid">
              <article className="eval-card">
                <h3>{t("eval.baseOutput")} ({comparison.trait_score_base})</h3>
                <pre className="eval-pre">
                  {highlightDiff && steeringSingleDiff ? (
                    <DiffText segments={steeringSingleDiff.left} />
                  ) : (
                    comparison.base_output
                  )}
                </pre>
              </article>
              <article className="eval-card eval-card-steered">
                <h3>{t("eval.steeredOutput")} (α={comparison.alpha}, {comparison.trait_score_steered})</h3>
                <pre className="eval-pre">
                  {highlightDiff && steeringSingleDiff ? (
                    <DiffText segments={steeringSingleDiff.right} />
                  ) : (
                    comparison.steered_output
                  )}
                </pre>
              </article>
            </div>
          )}
          {comparison.top_neurons.length > 0 && (
            <div className="eval-neurons">
              <strong>{t("eval.topNeurons")}</strong>
              <div className="eval-neuron-chips">
                {comparison.top_neurons.map((n) => (
                  <span key={n.neuron_index} className="d5-badge">
                    #{n.neuron_index} ({n.weight >= 0 ? `+${n.weight}` : n.weight})
                  </span>
                ))}
              </div>
            </div>
          )}
          {comparison.notebook_path && (
            <p className="d5-subcopy">
              {t("eval.generatedNotebook")}: <code>{comparison.notebook_path}</code>
            </p>
          )}
        </section>
      )}
      </>
      )}

      {(activeCell === "all" || activeCell === "export") && (
      <EvalFormCell
        index={4}
        status={exportResult ? "done" : exportRunId || effectiveExportVectorId ? "active" : "idle"}
        ariaLabelledBy="eval-export-title"
        onRun={() => void runModelExport()}
        runDisabled={busy || (!exportRunId && !effectiveExportVectorId)}
        runLabel={`${t("studio.cellRun")}: ${t("eval.exportTitle")}`}
        collapsed={collapsedCells.includes("export")}
        onToggleCollapse={() => toggleEvalCell("export")}
        collapseLabel={t("studio.cellCollapse")}
        expandLabel={t("studio.cellExpand")}
        collapsedTitle={t("eval.exportTitle")}
        footer={
          <Suspense fallback={null}>
            <HuggingFaceHubPushPanel ready={ready} runs={studioRuns} vectors={vectors} />
          </Suspense>
        }
      >
        <div className="eval-tui-legend">
          <div className="d5-inline-head">
            <h2 id="eval-export-title">{t("eval.exportTitle")}</h2>
            <InfoPopover label={t("studio.infoPopoverLabel")} text={t("eval.exportSubtitle")} />
          </div>
        </div>
        <div className="studio-form-grid ft-surface-box">
          <label className="studio-field">
            <span>{t("eval.exportAdapterLabel")}</span>
            <select
              value={exportRunId}
              onChange={(e) => {
                const nextRun = e.currentTarget.value;
                setExportRunId(nextRun);
                const matched = selectableAdapters.find((r) => r.run_id === nextRun);
                if (matched && isSeq2SeqModelName(matched.base_model)) {
                  setExportFormat("hf_merged");
                  setExportVectorId("");
                  setExportBakeMode("none");
                }
              }}
              disabled={busy}
            >
              <option value="">{t("eval.exportNoneOption")}</option>
              {selectableAdapters.map((run) => (
                <option key={`exp-${run.run_id}`} value={run.run_id}>
                  {run.run_id} · {run.base_model}
                </option>
              ))}
            </select>
          </label>
          <label className="studio-field">
            <span>{t("eval.exportVectorLabel")}</span>
            <select
              value={effectiveExportVectorId}
              onChange={(e) => {
                const nextVec = e.currentTarget.value;
                setExportVectorId(nextVec);
                if (nextVec && exportBakeMode === "none") {
                  setExportBakeMode("bias_shift");
                } else if (!nextVec) {
                  setExportBakeMode("none");
                }
              }}
              disabled={busy || exportIsSeq2Seq}
            >
              <option value="">{t("eval.exportNoneOption")}</option>
              {vectors.map((v) => (
                <option key={`exp-v-${v.vector_id}`} value={v.vector_id}>
                  {v.trait} · {v.base_model}
                </option>
              ))}
            </select>
          </label>
          <label className="studio-field">
            <span>{t("eval.exportFormatLabel")}</span>
            <select
              value={effectiveExportFormat}
              onChange={(e) => setExportFormat(e.currentTarget.value as StudioExportFormat)}
              disabled={busy}
            >
              {!exportIsSeq2Seq && (
                <>
                  <option value="gguf_q4_k_m">{t("eval.exportFormatGgufQ4")}</option>
                  <option value="gguf_q8_0">{t("eval.exportFormatGgufQ8")}</option>
                  <option value="gguf_f16">{t("eval.exportFormatGgufF16")}</option>
                  <option value="mlx_4bit">{t("eval.exportFormatMlx4")}</option>
                  <option value="mlx_8bit">{t("eval.exportFormatMlx8")}</option>
                </>
              )}
              <option value="hf_merged">{t("eval.exportFormatHfMerged")}</option>
            </select>
          </label>
          <label className="studio-field">
            <span>{t("eval.exportBakeLabel", { alpha })}</span>
            <select
              value={effectiveExportVectorId ? (exportBakeMode === "none" ? "bias_shift" : exportBakeMode) : "none"}
              onChange={(e) => setExportBakeMode(e.currentTarget.value as StudioBakeMode)}
              disabled={busy || !effectiveExportVectorId}
            >
              {!effectiveExportVectorId && <option value="none">{t("eval.exportNoneOption")}</option>}
              <option value="bias_shift">{t("eval.bakeBiasShift")}</option>
              <option value="orthogonalize">{t("eval.bakeOrthogonalize")}</option>
            </select>
          </label>
          <label className="studio-field">
            <span>{t("eval.exportOutputNameLabel")}</span>
            <input
              type="text"
              value={exportOutputName}
              placeholder={t("eval.exportOutputNamePlaceholder")}
              onChange={(e) => setExportOutputName(e.currentTarget.value)}
              disabled={busy}
            />
          </label>
        </div>
        {exportIsSeq2Seq && <p className="d5-subcopy">{t("eval.exportSeq2SeqNotice")}</p>}
        {!exportRunId && !effectiveExportVectorId && <p className="d5-subcopy">{t("eval.exportNeedSource")}</p>}
        <div className="d5-actions">
          <button
            type="button"
            className="primary-action"
            disabled={busy || (!exportRunId && !effectiveExportVectorId)}
            onClick={() => void runModelExport()}
          >
            {t("eval.exportAction")}
          </button>
        </div>
        {exportResult && (
          <div className="eval-export-hint" role="status" aria-live="polite">
            <div>
              <strong>{t("eval.exportResultReady")}</strong> · <span className="d5-badge">{exportResult.run.status}</span> · <span className="d5-badge">{exportResult.export_format}</span>
            </div>
            {exportResult.exported_model_path && (
              <div>
                {t("studio.exportArtifactPath")}: <code>{exportResult.exported_model_path}</code>
              </div>
            )}
            {exportResult.download_skipped_reason && exportResult.remote_artifact_path && (
              <div className="d5-subcopy">
                {t("eval.exportDownloadSkippedNotice", { path: exportResult.remote_artifact_path })}
              </div>
            )}
            {exportResult.notebook_path && (
              <div>
                {t("eval.generatedNotebook")}: <code>{exportResult.notebook_path}</code>
              </div>
            )}
            <div>
              {t("eval.exportLocalHintLabel")} <code>{exportResult.local_run_hint}</code>
            </div>
          </div>
        )}
      </EvalFormCell>
      )}
      {(showRubrics || rubricsOpened) && <div hidden={!showRubrics}>
        <ColabCell
          index={5}
          status="idle"
          ariaLabelledBy={rubricsTabId}
          collapsed={collapsedCells.includes("rubrics")}
          onToggleCollapse={() => toggleEvalCell("rubrics")}
          collapseLabel={t("studio.cellCollapse")}
          expandLabel={t("studio.cellExpand")}
          collapsedTitle={t("eval.cellRubrics")}
        >
          <Suspense fallback={null}>
            <EvalLabV4Panel runs={studioRuns} busy={busy} clearNonce={clearNonce} evalHistoryNonce={evalHistoryNonce} />
          </Suspense>
        </ColabCell>
      </div>}
    </div>
  );
}
