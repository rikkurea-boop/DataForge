import { Fragment, useCallback, useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import {
  DesktopIpcError,
  desktopIpc,
  type BackendStatus,
  type DroppedWeightsResult,
  type ProTrainingConfig,
  type StudioAdapterComparison,
  type StudioBakeMode,
  type StudioColabFallbackState,
  type StudioColabSpec,
  type StudioComparison,
  type StudioExecutionMode,
  type StudioExportFormat,
  type StudioLocalDevicePreference,
  type StudioLocalProbeResult,
  type StudioModelExportResult,
  type StudioOverview,
  type StudioPair,
  type StudioPreferenceExportResult,
  type StudioPreferenceSource,
  type StudioRun,
  type StudioSshHostKeyPolicy,
  type StudioSshProbeResult,
  type StudioStreamBakeResult,
  type StudioStreamSurgeryMode,
  type StudioTrainingObjective,
  type StudioVector,
  type TrainingPresetHyperparameters,
  type TrainingPresetImportResult,
  type TrainingTargetFamily,
  type VramEstimateResult,
  type WhisperFinetuneLaunchPayload,
  type WorkspaceResult,
} from "./desktopIpc";
import { InfoPopover } from "./ContextHelp";
import { ConfirmActionButton } from "./ConfirmActionButton";
import { EvalLabV4Panel } from "./EvalLabV4Panel";
import { useI18n, type TranslationKey } from "./i18n";
import {
  flushEvalDraft,
  flushStudioDraft,
  loadEvalDraft,
  loadStudioDraft,
  saveEvalDraft,
  saveStudioDraft,
  type EvalCellTab,
  type StudioCellTab,
} from "./studioDrafts";
import { isActiveStudioStatus } from "./runStatus";
import { computeWordDiff, type DiffSegment } from "./textDiff";
import {
  appendOutput,
  pushToast,
  subscribeAgentPageSync,
  subscribeRefreshScopes,
} from "./workbenchBus";
import { VectorInspectorSection, WeightInspectorSection } from "./WeightVectorInspector";
import {
  HuggingFaceHubPushPanel,
  HuggingFaceHubSearchPullPanel,
} from "./HuggingFaceHubPanel";
import {
  buildGpuTargetOptions,
  ColabScratchpadPanel,
  defaultGpuTargetKey,
  ResourceMonitorStrip,
  RunComparePanel,
  RunLiveTelemetryPanel,
} from "./ColabLiveView";

export interface StudioPageProps {
  ready: boolean;
  workspace?: WorkspaceResult;
  backend?: BackendStatus;
  droppedWeights?: DroppedWeightsResult | null;
  pairsRefreshNonce?: number;
  pendingGpuAction?: { id: string; power?: "on" | "off" | "toggle"; target?: string } | null;
  onConsumePendingGpuAction?: (id: string) => void;
  onConsumeDroppedWeights?: () => void;
  onChooseWorkspace?: () => void;
  onInitializeWorkspace?: () => void;
}

function isLocalExecutionMode(mode: StudioExecutionMode): boolean {
  return mode === "local" || mode === "local_mlx";
}

function downloadStudioFile(contents: string, filename: string, mimeType: string) {
  if (typeof URL.createObjectURL !== "function") return;
  const url = URL.createObjectURL(new Blob([contents], { type: mimeType }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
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

function ColabCell({
  index,
  status = "idle",
  ariaLabelledBy,
  className,
  onRun,
  onStop,
  running = false,
  runDisabled = false,
  runLabel,
  stopLabel,
  collapsed = false,
  onToggleCollapse,
  collapseLabel,
  expandLabel,
  collapsedTitle,
  durationBadge,
  children,
}: {
  index: number;
  status?: "idle" | "active" | "done";
  ariaLabelledBy?: string;
  className?: string;
  onRun?: () => void;
  onStop?: () => void;
  running?: boolean;
  runDisabled?: boolean;
  runLabel?: string;
  stopLabel?: string;
  collapsed?: boolean;
  onToggleCollapse?: () => void;
  collapseLabel?: string;
  expandLabel?: string;
  collapsedTitle?: string;
  durationBadge?: string;
  children: ReactNode;
}) {
  const effectiveStatus = running ? "active" : status;
  const playAction = running && onStop ? onStop : onRun;
  const interactive = Boolean(playAction);
  return (
    <section
      className={`colab-cell${collapsed ? " is-collapsed" : ""}${className ? ` ${className}` : ""}`}
      aria-labelledby={ariaLabelledBy}
    >
      <div className="colab-gutter">
        {interactive ? (
          <button
            type="button"
            className={`colab-play colab-play-btn colab-play-${effectiveStatus}`}
            disabled={!running && runDisabled}
            aria-label={running && onStop ? (stopLabel ?? "Stop cell") : (runLabel ?? `Run cell ${index}`)}
            title={running && onStop ? (stopLabel ?? "Stop cell") : (runLabel ?? `Run cell ${index}`)}
            onClick={() => playAction?.()}
          >
            {running ? "■" : status === "done" ? "✓" : "▶"}
          </button>
        ) : (
          <span className={`colab-play colab-play-${effectiveStatus}`} aria-hidden="true">
            {status === "done" ? "✓" : "▶"}
          </span>
        )}
        <span className="colab-index">[{index}]</span>
        {onToggleCollapse && (
          <button
            type="button"
            className="colab-collapse-btn"
            aria-expanded={!collapsed}
            aria-label={collapsed ? (expandLabel ?? "Expand cell") : (collapseLabel ?? "Collapse cell")}
            title={collapsed ? (expandLabel ?? "Expand cell") : (collapseLabel ?? "Collapse cell")}
            onClick={onToggleCollapse}
          >
            {collapsed ? "▸" : "▾"}
          </button>
        )}
      </div>
      <div className="colab-cell-body">
        {collapsed && collapsedTitle && (
          <div className="colab-collapsed-summary">
            <strong>{collapsedTitle}</strong>
            {durationBadge && <span className="d5-badge">{durationBadge}</span>}
          </div>
        )}
        <div className="colab-cell-content" hidden={collapsed}>
          {children}
        </div>
      </div>
    </section>
  );
}

function NotebookToolbar<T extends string>({
  tabs,
  active,
  onSelect,
  ariaLabel,
  runtimeBadge,
  allCollapsed,
  onToggleCollapseAll,
  collapseAllLabel,
  expandAllLabel,
  onClearOutputs,
  clearOutputsLabel,
  onRuntimeClick,
}: {
  tabs: { id: T; label: string; labelId?: string }[];
  active: T;
  onSelect: (id: T) => void;
  ariaLabel: string;
  runtimeBadge: string;
  allCollapsed?: boolean;
  onToggleCollapseAll?: () => void;
  collapseAllLabel?: string;
  expandAllLabel?: string;
  onClearOutputs?: () => void;
  clearOutputsLabel?: string;
  onRuntimeClick?: () => void;
}) {
  return (
    <div className="studio-notebook-bar">
      <div className="notebook-tabs" role="tablist" aria-label={ariaLabel}>
        {tabs.map((tab) => (
          <button
            key={tab.id}
            id={tab.labelId}
            type="button"
            role="tab"
            aria-selected={active === tab.id}
            className={`notebook-tab${active === tab.id ? " active" : ""}`}
            onClick={() => onSelect(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </div>
      <div className="studio-notebook-actions">
        {onToggleCollapseAll && (
          <button
            type="button"
            className="notebook-action-btn"
            onClick={onToggleCollapseAll}
          >
            {allCollapsed ? (expandAllLabel ?? "Expand all") : (collapseAllLabel ?? "Collapse all")}
          </button>
        )}
        {onClearOutputs && (
          <button
            type="button"
            className="notebook-action-btn"
            onClick={onClearOutputs}
          >
            {clearOutputsLabel ?? "Clear outputs"}
          </button>
        )}
        {onRuntimeClick ? (
          <button
            type="button"
            className="notebook-runtime-pill notebook-runtime-btn"
            onClick={onRuntimeClick}
          >
            {runtimeBadge}
          </button>
        ) : (
          <span className="notebook-runtime-pill">{runtimeBadge}</span>
        )}
      </div>
    </div>
  );
}

const MODEL_PRESETS = [
  { id: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit", labelKey: "studio.modelPresetTinyQwen3" },
  { id: "unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit", labelKey: "studio.modelPresetTinyQwen25" },
  { id: "unsloth/Llama-3.2-1B-Instruct-bnb-4bit", labelKey: "studio.modelPresetSmallLlama" },
  { id: "unsloth/Qwen2.5-3B-Instruct-bnb-4bit", labelKey: "studio.modelPresetFast" },
  { id: "unsloth/Llama-3.2-3B-Instruct-bnb-4bit", labelKey: "studio.modelPresetCompact" },
  { id: "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", labelKey: "studio.modelPresetStrong" },
  { id: "unsloth/gemma-2-2b-it-bnb-4bit", labelKey: "studio.modelPresetLight" },
  { id: "facebook/nllb-200-distilled-600M", labelKey: "studio.modelPresetNllb600m" },
  { id: "Qwen/Qwen2.5-0.5B-Instruct", labelKey: "studio.modelPresetLocalQwen25" },
  { id: "Qwen/Qwen3-0.6B", labelKey: "studio.modelPresetLocalQwen3" },
] as const;

const SEQ2SEQ_MODEL_MARKERS = ["nllb", "m2m100", "mbart", "opus-mt", "helsinki-nlp/", "mt5"];
const DEFAULT_COLAB_GPU_FALLBACK_ORDER = ["A100", "L4", "T4"];
const COLAB_GPU_FALLBACK_PRESETS = [DEFAULT_COLAB_GPU_FALLBACK_ORDER.join(","), "A100,L4,G4,T4", "L4,T4"];
const COLAB_FALLBACK_GPUS = ["H100", "A100", "L4", "G4", "T4"];
const LORA_RANKS = ["4", "8", "16", "32", "64"];

function isPreferenceBeta(value: number): boolean {
  return value >= 0.01 && value <= 5;
}

function isPositiveInteger(value: number): boolean {
  return Number.isSafeInteger(value) && value > 0;
}

const PRO_NUMBER_FIELDS = [
  { key: "lora_alpha", min: 1, step: 1 },
  { key: "lora_dropout", min: 0, max: 0.5, step: "any" },
  { key: "gradient_accumulation_steps", min: 1, max: 128, step: 1 },
  { key: "warmup_ratio", min: 0, max: 0.5, step: "any" },
  { key: "weight_decay", min: 0, max: 0.3, step: "any" },
  { key: "max_grad_norm", min: 0, max: 10, step: "any" },
  { key: "eval_split_ratio", min: 0, max: 0.5, step: "any" },
  { key: "seed", min: 0, max: 2147483647, step: 1 },
] as const;

const PRO_SELECT_FIELDS = {
  quantization_mode: ["none", "4bit", "8bit"],
  lr_scheduler_type: ["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
  gradient_checkpointing: ["off", "standard", "unsloth"],
} as const satisfies { [K in "quantization_mode" | "lr_scheduler_type" | "gradient_checkpointing"]: readonly NonNullable<ProTrainingConfig[K]>[] };

const TARGET_MODULE_PRESETS = ["auto", "all_linear", "attention_only", "attention_mlp"] as const;

function readTextPresetSettings(settings: TrainingPresetHyperparameters) {
  function positiveNumber(value: unknown, integer = false) {
    if (value === undefined) return undefined;
    if (typeof value !== "number" && (typeof value !== "string" || !value.trim())) throw new Error();
    const number = Number(value);
    if ((!Number.isFinite(number) || number <= 0) || (integer && !isPositiveInteger(number))) throw new Error();
    return String(number);
  }
  const { runtime_spec: runtimeSpec, training_objective: objective, preference_source: source, pair_trait_filter: trait } = settings;
  const beta = positiveNumber(settings.beta);
  const lisaLayers = settings.lisa_layers === 0 || settings.lisa_layers === "0"
    ? "0" : positiveNumber(settings.lisa_layers, true);
  if ((runtimeSpec !== undefined && (typeof runtimeSpec !== "string" || !runtimeSpec.trim()))
    || (objective !== undefined && objective !== "sft" && objective !== "dpo" && objective !== "orpo")
    || (source !== undefined && source !== "pairs" && source !== "dataset")
    || (trait !== undefined && (typeof trait !== "string" || trait.length > 128))
    || (beta !== undefined && !isPreferenceBeta(Number(beta)))) throw new Error();
  return {
    epochs: positiveNumber(settings.epochs, true),
    loraR: positiveNumber(settings.lora_r, true),
    learningRate: positiveNumber(settings.learning_rate),
    lisaLayers, runtimeSpec: runtimeSpec?.trim(), objective, beta, source, trait: trait?.trim(),
  } as const;
}

function isSeq2SeqModelName(baseModel: string): boolean {
  const lowered = baseModel.toLowerCase();
  return SEQ2SEQ_MODEL_MARKERS.some((marker) => lowered.includes(marker));
}

function parseBatchLines(raw: string): string[] {
  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .slice(0, 16);
}

function formatRunDuration(createdAt: string, updatedAt: string): string {
  const start = Date.parse(createdAt);
  const end = Date.parse(updatedAt);
  if (!Number.isFinite(start) || !Number.isFinite(end)) return "";
  const secs = Math.max(0, Math.round((end - start) / 1000));
  if (secs < 60) return `${secs}s`;
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  return rem > 0 ? `${mins}m ${rem}s` : `${mins}m`;
}

function readQueryParamFromHash(name: string): string {
  const hash = window.location.hash;
  const qIdx = hash.indexOf("?");
  if (qIdx < 0) return "";
  return new URLSearchParams(hash.slice(qIdx + 1)).get(name) ?? "";
}

const readDatasetParamFromHash = () => readQueryParamFromHash("dataset");

function formatStudioError(err: unknown, t: (key: TranslationKey) => string): string {
  if (!(err instanceof DesktopIpcError)) return t("common.error.action");
  if (err.diagnostic.code === "DF812") return t("studio.errorTargetMissing");
  if (err.diagnostic.code === "DF099") return t("studio.errorColabRuntime");
  return `${t("common.error.action")} (${err.diagnostic.code})`;
}

function formatRunStatus(status: string, t: (key: TranslationKey) => string): string {
  const keyMap: Record<string, TranslationKey> = {
    allocating_gpu: "studio.runStatus.allocating_gpu",
    uploading_dataset: "studio.runStatus.uploading_dataset",
    running_training: "studio.runStatus.running_training",
    downloading_adapter: "studio.runStatus.downloading_adapter",
    downloading_artifacts: "studio.runStatus.downloading_artifacts",
    exporting_model: "studio.runStatus.exporting_model",
    completed: "studio.runStatus.completed",
    failed: "studio.runStatus.failed",
    cancelled: "studio.runStatus.cancelled",
    ready_for_colab_notebook: "studio.runStatus.ready_for_colab_notebook",
  };
  return keyMap[status] ? t(keyMap[status]) : status;
}

function canListenTauriEvents(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export function ModelStudioPage(props: StudioPageProps) {
  return <ModelStudioContent key={props.workspace?.workspaceId ?? "__default__"} {...props} />;
}

function ModelStudioContent({
  ready,
  workspace,
  backend,
  pairsRefreshNonce,
  pendingGpuAction,
  onConsumePendingGpuAction,
  onChooseWorkspace,
  onInitializeWorkspace,
}: StudioPageProps) {
  const { t } = useI18n();
  const draftWsKey = workspace?.workspaceId || "__default__";
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  const [initialDraft] = useState(() => loadStudioDraft(draftWsKey));
  const [overview, setOverview] = useState<StudioOverview | null>(null);
  const overviewRef = useRef(overview);
  overviewRef.current = overview;
  const [specs, setSpecs] = useState<StudioColabSpec[]>([]);
  const [pairs, setPairs] = useState<StudioPair[]>([]);
  const [busy, setBusy] = useState(false);
  const [cancellingRunId, setCancellingRunId] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [showColabConfig, setShowColabConfig] = useState(false);
  const [activeCell, setActiveCell] = useState<StudioCellTab>(() => initialDraft.activeCell ?? "all");
  const [gpuPowerOn, setGpuPowerOn] = useState<boolean>(() => initialDraft.gpuPowerOn ?? true);
  const [preferredGpuTarget, setPreferredGpuTarget] = useState<string>(
    () => initialDraft.preferredGpuTarget ?? "",
  );
  const [collapsedCells, setCollapsedCells] = useState<string[]>(
    () => initialDraft.collapsedCells ?? [],
  );
  const [showFinetuneCode, setShowFinetuneCode] = useState(false);
  const [presetImportOpen, setPresetImportOpen] = useState(false);
  const [presetJsonDraft, setPresetJsonDraft] = useState("");
  const [presetImportError, setPresetImportError] = useState<string | null>(null);
  const [proOpen, setProOpen] = useState(false);
  const proPanelId = useId();
  const vramEstimatorId = useId();
  const [proOverrides, setProOverrides] = useState<ProTrainingConfig>({});
  const [targetModules, setTargetModules] = useState("");
  const [estimatorContextLength, setEstimatorContextLength] = useState("");
  const [availableVram, setAvailableVram] = useState("");
  const [vramEstimate, setVramEstimate] = useState<{ key: string; result?: VramEstimateResult }>();
  const [estimatingVram, setEstimatingVram] = useState(false);
  const [proPresetDraft, setProPresetDraft] = useState<string | null>(null);
  const [importedPresetMeta, setImportedPresetMeta] = useState<Pick<TrainingPresetImportResult, "name" | "notes" | "hyperparameters">>();
  const [proPresetError, setProPresetError] = useState<string | null>(null);
  const [workingOnPreset, setWorkingOnPreset] = useState(false);
  const [whisperOpen, setWhisperOpen] = useState(false);
  const whisperPanelId = useId();
  const [whisperBundle, setWhisperBundle] = useState("");
  const [whisperModel, setWhisperModel] = useState("openai/whisper-small");
  const [whisperLanguage, setWhisperLanguage] = useState("");
  const [whisperTask, setWhisperTask] = useState<NonNullable<WhisperFinetuneLaunchPayload["task"]>>("transcribe");
  const [whisperDuration, setWhisperDuration] = useState("30000");
  const [hideTelemetryOutputs, setHideTelemetryOutputs] = useState(false);
  const colabInitRef = useRef(false);
  const resourceRef = useRef<HTMLDivElement | null>(null);

  // Colab & Local Compute config
  const [clientId, setClientId] = useState("");
  const [defaultSpec, setDefaultSpec] = useState("gpu_t4");
  const [executionMode, setExecutionMode] = useState<StudioExecutionMode>("notebook_fallback");
  const [allowGpuFallback, setAllowGpuFallback] = useState(false);
  const [colabGpuFallbackOrder, setColabGpuFallbackOrder] = useState(() =>
    Array.isArray(initialDraft.colabGpuFallbackOrder) ? initialDraft.colabGpuFallbackOrder : undefined);
  const [localPython, setLocalPython] = useState("");
  const [localDevice, setLocalDevice] = useState<StudioLocalDevicePreference>("auto");
  const [idleTimeoutMinutes, setIdleTimeoutMinutes] = useState<number>(30);
  const [disconnectingRuntime, setDisconnectingRuntime] = useState(false);
  const [exportingNotebook, setExportingNotebook] = useState(false);
  const [scratchpadCode, setScratchpadCode] = useState(
    "import sys, platform\nprint(platform.platform(), sys.version.split()[0])",
  );
  const [localProbe, setLocalProbe] = useState<StudioLocalProbeResult | null>(null);
  const [probingLocal, setProbingLocal] = useState(false);

  // SSH Remote GPU & OS Keychain state (never persisted in draft storage)
  const [sshHostId, setSshHostId] = useState("default");
  const [sshHostname, setSshHostname] = useState("");
  const [sshPort, setSshPort] = useState("22");
  const [sshUsername, setSshUsername] = useState("root");
  const [sshWorkDir, setSshWorkDir] = useState("~/dataforge_studio");
  const [sshPython, setSshPython] = useState("python3");
  const [sshHostKeyPolicy, setSshHostKeyPolicy] = useState<StudioSshHostKeyPolicy>("strict");
  const [sshKnownHosts, setSshKnownHosts] = useState("");
  const [sshPrivateKey, setSshPrivateKey] = useState("");
  const [sshKeyWarning, setSshKeyWarning] = useState<string | null>(null);
  const [sshProbe, setSshProbe] = useState<StudioSshProbeResult | null>(null);
  const [probingSsh, setProbingSsh] = useState(false);
  const sshConfigKey = JSON.stringify([sshHostId, sshHostname, sshPort, sshUsername, sshWorkDir, sshPython, sshHostKeyPolicy, sshKnownHosts]);
  const sshConfigKeyRef = useRef(sshConfigKey);
  sshConfigKeyRef.current = sshConfigKey;
  const [savedSshConfigKey, setSavedSshConfigKey] = useState("");
  useEffect(() => { setSshProbe(null); }, [sshConfigKey]);


  // Unsloth fine-tune form
  const [baseModel, setBaseModel] = useState<string>(() => initialDraft.baseModel ?? MODEL_PRESETS[0].id);
  const [customModelSelected, setCustomModelSelected] = useState(() => initialDraft.customModelSelected ?? false);
  const [manifestId, setManifestId] = useState(() => initialDraft.manifestId ?? "");
  const [epochs, setEpochs] = useState(() => initialDraft.epochs ?? "1");
  const [loraR, setLoraR] = useState(() => initialDraft.loraR ?? "16");
  const [learningRate, setLearningRate] = useState(() => initialDraft.learningRate ?? "0.0002");
  const [trainingObjective, setTrainingObjective] = useState(() => initialDraft.trainingObjective);
  const [draftBeta, setBeta] = useState(() => initialDraft.beta);
  const [preferenceSource, setPreferenceSource] = useState(() => initialDraft.preferenceSource ?? "pairs");
  const [pairTraitFilter, setPairTraitFilter] = useState(() => initialDraft.pairTraitFilter ?? "");
  const [resumeFromCheckpoint, setResumeFromCheckpoint] = useState(() => initialDraft.resumeFromCheckpoint ?? "");
  const [qaResult, setPreferenceQa] = useState<StudioPreferenceExportResult | null>(null);
  const betaHintId = useId();
  const [lisaLayers, setLisaLayers] = useState(() => initialDraft.lisaLayers ?? "0");
  const [vaccineVectorId, setVaccineVectorId] = useState(() => initialDraft.vaccineVectorId ?? "");

  // Contrastive pair & steering extraction form
  const [traitName, setTraitName] = useState(() => initialDraft.traitName ?? "concise_technical");
  const [pairPrompt, setPairPrompt] = useState(() => initialDraft.pairPrompt ?? "");
  const [positiveResp, setPositiveResp] = useState(() => initialDraft.positiveResp ?? "");
  const [negativeResp, setNegativeResp] = useState(() => initialDraft.negativeResp ?? "");
  const [layerFraction, setLayerFraction] = useState(() => initialDraft.layerFraction ?? "0.6");

  useEffect(() => {
    saveStudioDraft(draftWsKey, {
      activeCell,
      gpuPowerOn,
      preferredGpuTarget,
      collapsedCells,
      baseModel,
      manifestId,
      customModelSelected,
      epochs,
      loraR,
      learningRate,
      trainingObjective,
      beta: draftBeta,
      preferenceSource,
      pairTraitFilter,
      resumeFromCheckpoint,
      colabGpuFallbackOrder,
      lisaLayers,
      vaccineVectorId,
      traitName,
      layerFraction,
      pairPrompt,
      positiveResp,
      negativeResp,
    }, true);
  }, [
    draftWsKey,
    activeCell,
    gpuPowerOn,
    preferredGpuTarget,
    collapsedCells,
    baseModel,
    manifestId,
    customModelSelected,
    epochs,
    loraR,
    learningRate,
    trainingObjective,
    draftBeta,
    preferenceSource,
    pairTraitFilter,
    resumeFromCheckpoint,
    colabGpuFallbackOrder,
    lisaLayers,
    vaccineVectorId,
    traitName,
    layerFraction,
    pairPrompt,
    positiveResp,
    negativeResp,
  ]);
  useEffect(() => () => flushStudioDraft(draftWsKey), [draftWsKey]);
  useEffect(() => setPreferenceQa(null), [preferenceSource, pairTraitFilter]);

  const refreshFlight = useRef<Promise<void> | null>(null);
  const refreshPending = useRef(false);
  const pairsPending = useRef(false);
  const overviewPending = useRef(false);
  const refreshSequence = useRef(0);
  const specsConfig = useRef<string | null>(null);
  const readyRef = useRef(ready);
  readyRef.current = ready;
  useEffect(() => () => {
    refreshSequence.current += 1;
    refreshPending.current = false;
  }, [ready]);

  const refreshAll = useCallback((includePairs = false, runsOnly = false): Promise<void> => {
    if (!readyRef.current || !mounted.current) return Promise.resolve();
    refreshSequence.current += 1;
    refreshPending.current = true;
    pairsPending.current ||= includePairs;
    overviewPending.current ||= !runsOnly;
    if (refreshFlight.current) return refreshFlight.current;
    refreshFlight.current = (async () => {
      try {
        let failure: unknown;
        while (refreshPending.current && readyRef.current && mounted.current) {
          refreshPending.current = false;
          const sequence = refreshSequence.current;
          const loadOverview = overviewPending.current;
          overviewPending.current = false;
          const loadPairs = pairsPending.current;
          pairsPending.current = false;
          const isCurrent = () => mounted.current && readyRef.current && sequence === refreshSequence.current;
          try {
            if (!loadOverview) {
              const result = await desktopIpc.studioRunsList();
              if (isCurrent()) {
                const finishedRun = (overviewRef.current?.runs ?? []).some((previous) =>
                  isActiveStudioStatus(previous.status) && result.runs.some((run) =>
                    run.run_id === previous.run_id && !isActiveStudioStatus(run.status)));
                setOverview((current) => current ? { ...current, runs: result.runs } : current);
                if (finishedRun) {
                  overviewPending.current = true;
                  refreshPending.current = true;
                }
              }
              failure = undefined;
              continue;
            }
            const ov = await desktopIpc.studioOverview();
            if (!isCurrent()) { pairsPending.current ||= loadPairs; overviewPending.current = true; continue; }
            const { active_runtime: _runtime, ...config } = ov.colab;
            const configKey = JSON.stringify(config);
            const [specResult, pairResult] = await Promise.allSettled([
              specsConfig.current !== configKey ? desktopIpc.studioColabSpecs() : null,
              loadPairs ? desktopIpc.studioPairsList("") : null,
            ]);
            if (!isCurrent()) { pairsPending.current ||= loadPairs; overviewPending.current = true; continue; }
            if (specResult.status === "rejected") throw specResult.reason;
            if (pairResult.status === "rejected") throw pairResult.reason;
            const specRes = specResult.value;
            const pairRes = pairResult.value;
            setOverview(ov);
            if (specRes) { setSpecs(specRes.specs); specsConfig.current = configKey; }
            if (pairRes) setPairs(pairRes.pairs);
            if (!colabInitRef.current) {
              colabInitRef.current = true;
              setClientId(ov.colab.client_id);
              setDefaultSpec(ov.colab.default_spec);
              setExecutionMode(ov.colab.execution_mode);
              setAllowGpuFallback(Boolean(ov.colab.allow_gpu_fallback));
              setLocalPython(ov.colab.local_python || "");
              setLocalDevice(ov.colab.local_device ?? "auto");
              setIdleTimeoutMinutes(ov.colab.idle_timeout_minutes ?? 30);
              const ssh = ov.colab.ssh_host;
              setSshHostId(ssh?.host_id || "default");
              setSshHostname(ssh?.hostname || "");
              setSshPort(String(ssh?.port ?? 22));
              setSshUsername(ssh?.username || "root");
              setSshWorkDir(ssh?.remote_work_dir || "~/dataforge_studio");
              setSshPython(ssh?.remote_python || "python3");
              setSshHostKeyPolicy(ssh?.host_key_policy || "strict");
              setSshKnownHosts(ssh?.known_hosts_path || "");
              setSavedSshConfigKey(JSON.stringify([ssh?.host_id || "default", ssh?.hostname || "", String(ssh?.port ?? 22), ssh?.username || "root", ssh?.remote_work_dir || "~/dataforge_studio", ssh?.remote_python || "python3", ssh?.host_key_policy || "strict", ssh?.known_hosts_path || ""]));
            }
            const hashDataset = readDatasetParamFromHash();
            setManifestId((prev) => {
              if (hashDataset && ov.datasets.some((d) => d.manifestArtifactId === hashDataset)) {
                return hashDataset;
              }
              if (prev && ov.datasets.some((d) => d.manifestArtifactId === prev)) {
                return prev;
              }
              return ov.datasets[0]?.manifestArtifactId ?? "";
            });
            failure = undefined;
          } catch (error) {
            if (isCurrent()) failure = error;
            else { pairsPending.current ||= loadPairs; overviewPending.current ||= loadOverview; }
          }
        }
        if (failure) throw failure;
      } finally { refreshFlight.current = null; }
    })();
    return refreshFlight.current;
  }, []);

  const manualRefresh = () => {
    void refreshAll(true).catch((error) => {
      if (mounted.current) setErrorMsg(formatStudioError(error, t));
    });
  };

  useEffect(() => {
    void refreshAll(true).catch(() => {
      if (mounted.current) setErrorMsg(t("common.error.action"));
    });
  }, [ready, refreshAll, t]);

  useEffect(() => {
    if (!ready || !pairsRefreshNonce) return;
    void refreshAll(true).catch(() => undefined);
  }, [ready, pairsRefreshNonce, refreshAll]);

  useEffect(() => {
    const syncHashDataset = () => {
      const ds = readDatasetParamFromHash();
      if (ds) setManifestId(ds);
    };
    window.addEventListener("hashchange", syncHashDataset);
    return () => window.removeEventListener("hashchange", syncHashDataset);
  }, []);

  const hasActiveRun = (overview?.runs ?? []).some((run) => isActiveStudioStatus(run.status));
  const hasCompletedFinetune = (overview?.runs ?? []).some(
    (run) => run.kind === "finetune" && run.status === "completed",
  );

  const hasActiveRuntime = Boolean(overview?.colab.active_runtime?.active);
  useEffect(() => {
    if (!ready || (!hasActiveRun && !hasActiveRuntime)) return;
    let active = true;
    let timer = 0;
    const delay = hasActiveRun ? 1500 : 30_000;
    const poll = async () => {
      try { await refreshAll(false, hasActiveRun); } catch { /* A later tick can recover from a transient failure. */ }
      if (active) timer = window.setTimeout(poll, delay);
    };
    timer = window.setTimeout(poll, delay);
    return () => { active = false; window.clearTimeout(timer); };
  }, [ready, hasActiveRun, hasActiveRuntime, refreshAll]);

  const autoDisconnectingRef = useRef(false);
  useEffect(() => {
    const activeRuntime = overview?.colab.active_runtime;
    if (!ready || !activeRuntime?.active) return;
    const timeoutMin = activeRuntime.idle_timeout_minutes ?? 0;
    if (timeoutMin <= 0) return;

    const triggerAutoDisconnect = () => {
      if (autoDisconnectingRef.current) return;
      autoDisconnectingRef.current = true;
      void desktopIpc
        .studioColabDisconnect(false)
        .then(() => {
          if (!mounted.current) return;
          const msg = t("studio.disconnectDone");
          setNotice(msg);
          pushToast({ kind: "info", title: msg });
          appendOutput({ level: "info", source: "colab", message: msg });
          return refreshAll().catch(() => undefined);
        })
        .catch(() => undefined)
        .finally(() => {
          autoDisconnectingRef.current = false;
        });
    };

    if (activeRuntime.expired) {
      triggerAutoDisconnect();
      return;
    }

    const remainingSecs = activeRuntime.expires_in_seconds ?? timeoutMin * 60;
    const delayMs = Math.max(1000, remainingSecs * 1000 + 500);
    const disconnectTimer = window.setTimeout(triggerAutoDisconnect, delayMs);
    return () => {
      window.clearTimeout(disconnectTimer);
    };
  }, [
    ready,
    overview?.colab.active_runtime?.active,
    overview?.colab.active_runtime?.expired,
    overview?.colab.active_runtime?.idle_timeout_minutes,
    overview?.colab.active_runtime?.expires_in_seconds,
    refreshAll,
    t,
  ]);

  const gpuPowerOnRef = useRef(gpuPowerOn);
  const gpuPowerChangingRef = useRef(false);
  gpuPowerOnRef.current = gpuPowerOn;
  const lastHandledGpuOpRef = useRef<string | null>(null);
  const applyGpuSyncRef = useRef<(opId: string, action: { power?: "on" | "off" | "toggle"; target?: string }) => void>(() => undefined);

  useEffect(() => {
    if (!ready) return;
    return subscribeRefreshScopes(["studio", "workspace"], (event) => {
      void refreshAll(event.method.includes("pairs")).catch(() => undefined);
    });
  }, [ready, refreshAll]);

  useEffect(() => {
    return subscribeAgentPageSync((event) => {
      if (event.gpuAction?.power) {
        applyGpuSyncRef.current(event.opId, event.gpuAction);
      }
    });
  }, []);

  useEffect(() => {
    if (!pendingGpuAction?.power) return;
    applyGpuSyncRef.current(pendingGpuAction.id, pendingGpuAction);
    onConsumePendingGpuAction?.(pendingGpuAction.id);
  }, [pendingGpuAction, onConsumePendingGpuAction]);

  useEffect(() => {
    if (!ready || !canListenTauriEvents()) return;
    let active = true;
    let unlisten: (() => void) | undefined;
    void import("@tauri-apps/api/event")
      .then(({ listen }) =>
        listen("dataforge:studio-runs-changed", () => {
          if (active) void refreshAll(false, true).catch(() => undefined);
        }),
      )
      .then((dispose) => {
        if (active) unlisten = dispose;
        else dispose();
      })
      .catch(() => undefined);
    return () => {
      active = false;
      unlisten?.();
    };
  }, [ready, refreshAll]);

  async function cancelActiveRun(runId: string) {
    if (cancellingRunId) return;
    setCancellingRunId(runId);
    setErrorMsg(null);
    setNotice(null);
    try {
      await desktopIpc.studioRunCancel(runId);
      if (!mounted.current) return;
      const msg = `${t("studio.runCancelled")}: ${runId}`;
      setNotice(msg);
      pushToast({ kind: "info", title: t("toast.runCancelled"), detail: runId });
      appendOutput({ level: "info", source: "studio", message: msg });
      await refreshAll();
    } catch (err) {
      setErrorMsg(formatStudioError(err, t));
    } finally {
      setCancellingRunId(null);
    }
  }

  async function runBusy(fn: () => Promise<void>, refreshPairs = false) {
    if (busy) return;
    setBusy(true);
    setErrorMsg(null);
    setNotice(null);
    try {
      await fn();
      if (!mounted.current) return;
      await refreshAll(refreshPairs);
    } catch (err) {
      setErrorMsg(formatStudioError(err, t));
    } finally {
      setBusy(false);
    }
  }

  if (!ready) {
    return (
      <ColabCell index={1} status="idle">
        <p className="d5-empty">{t("empty.studio.body")}</p>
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

  const hasRuns = (overview?.runs.length ?? 0) > 0;
  const activeFinetuneRun = (overview?.runs ?? []).find(
    (run) => run.kind === "finetune" && isActiveStudioStatus(run.status),
  );
  const studioTabs: { id: "all" | "runtime" | "finetune" | "steering" | "runs"; label: string }[] = [
    { id: "all", label: t("studio.cellAll") },
    { id: "runtime", label: t("studio.cellRuntime") },
    { id: "finetune", label: t("studio.cellFinetune") },
    { id: "steering", label: t("studio.cellSteering") },
    ...(hasRuns ? [{ id: "runs" as const, label: t("studio.cellRuns") }] : []),
  ];
  const studioRuntimeBadge = !gpuPowerOn
    ? "GPU OFF"
    : executionMode === "local_mlx"
      ? "APPLE MLX"
      : executionMode === "ssh_remote"
        ? `SSH${overview?.colab.ssh?.configured ? ` (${overview.colab.ssh.target})` : ""}`
        : executionMode === "local"
          ? (localProbe?.accelerator?.toUpperCase() || "LOCAL")
          : (overview?.colab.connected ? "COLAB GPU" : "COLAB");

  const isSshReady =
    executionMode === "ssh_remote" &&
    Boolean(overview?.colab.ssh?.configured) &&
    Boolean(overview?.colab.ssh?.has_key);
  const isInfraReady =
    isLocalExecutionMode(executionMode) || isSshReady || Boolean(overview?.colab.connected);

  const studioCellIds = hasRuns ? ["runtime", "finetune", "steering", "runs"] : ["runtime", "finetune", "steering"];
  const allStudioCollapsed = studioCellIds.every((id) => collapsedCells.includes(id));

  function toggleStudioCell(id: string) {
    setCollapsedCells((prev) => (prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]));
  }

  function toggleCollapseAllStudio() {
    setCollapsedCells(allStudioCollapsed ? [] : studioCellIds);
  }

  function clearStudioOutputs() {
    setNotice(null);
    setErrorMsg(null);
    setHideTelemetryOutputs((prev) => !prev);
  }

  function probeLocalHardware() {
    setProbingLocal(true);
    setErrorMsg(null);
    void desktopIpc
      .studioLocalProbe(localPython.trim() || undefined)
      .then((res) => setLocalProbe(res))
      .catch((err) => setErrorMsg(formatStudioError(err, t)))
      .finally(() => setProbingLocal(false));
  }

  function probeSshHardware() {
    if (sshConfigKey !== savedSshConfigKey) return;
    const probedConfigKey = sshConfigKey;
    setProbingSsh(true);
    setErrorMsg(null);
    void desktopIpc
      .studioSshProbe(sshHostId.trim() || undefined)
      .then((res) => { if (sshConfigKeyRef.current === probedConfigKey) setSshProbe(res); })
      .catch((err) => setErrorMsg(formatStudioError(err, t)))
      .finally(() => setProbingSsh(false));
  }

  async function handleToggleGpuPower(nextOn: boolean, overrideTargetKey?: string) {
    if (busy || gpuPowerChangingRef.current) return;
    gpuPowerChangingRef.current = true;
    setBusy(true);
    const options = buildGpuTargetOptions(localProbe, specs, executionMode);
    const desiredKey = overrideTargetKey || preferredGpuTarget;
    const targetKey =
      desiredKey && options.some((opt) => opt.key === desiredKey)
        ? desiredKey
        : defaultGpuTargetKey(options, executionMode, localDevice, defaultSpec);
    const target = options.find((opt) => opt.key === targetKey) ?? options[0];

    setErrorMsg(null);
    setNotice(null);
    try {
      if (!nextOn) {
        const cancellations = await Promise.allSettled((overview?.runs ?? [])
          .filter((run) => isActiveStudioStatus(run.status))
          .map((run) => desktopIpc.studioRunCancel(run.run_id)));
        const failed = cancellations.find((result) => result.status === "rejected");
        if (failed?.status === "rejected") throw failed.reason;
        if (!mounted.current) return;
        if (executionMode !== "ssh_remote" && overview?.colab.active_runtime?.active) {
          await desktopIpc.studioColabDisconnect(false);
          if (!mounted.current) return;
        }
        const offMode: StudioExecutionMode = isLocalExecutionMode(executionMode) ? "local" : executionMode === "ssh_remote" ? "ssh_remote" : "notebook_fallback";
        const offDev: StudioLocalDevicePreference = isLocalExecutionMode(executionMode) ? "cpu" : localDevice;
        await desktopIpc
          .studioColabConfigure(clientId.trim(), defaultSpec, offMode, allowGpuFallback, localPython.trim(), offDev, idleTimeoutMinutes);
        if (!mounted.current) return;
        setExecutionMode(offMode);
        setLocalDevice(offDev);
        setPreferredGpuTarget(targetKey);
        setGpuPowerOn(false);
        const msg = t("studio.gpuTurnedOffToast");
        setNotice(msg);
        pushToast({ kind: "info", title: msg });
        appendOutput({ level: "info", source: "studio", message: msg });
      } else {
        if (executionMode === "ssh_remote") {
          await desktopIpc.studioColabConfigure(clientId.trim(), defaultSpec, "ssh_remote", allowGpuFallback, localPython.trim(), localDevice, idleTimeoutMinutes);
          if (!mounted.current) return;
        } else if (target?.mode === "local_mlx") {
          await desktopIpc
            .studioColabConfigure(clientId.trim(), defaultSpec, "local_mlx", allowGpuFallback, localPython.trim(), "mps");
          if (!mounted.current) return;
          setExecutionMode("local_mlx");
          setLocalDevice("mps");
          void desktopIpc
            .studioLocalProbe(localPython.trim() || undefined)
            .then((res) => setLocalProbe(res))
            .catch(() => undefined);
        } else if (target?.mode === "local") {
          const nextDev = target.localDevice ?? "mps";
          await desktopIpc
            .studioColabConfigure(clientId.trim(), defaultSpec, "local", allowGpuFallback, localPython.trim(), nextDev);
          if (!mounted.current) return;
          setExecutionMode("local");
          setLocalDevice(nextDev);
          void desktopIpc
            .studioLocalProbe(localPython.trim() || undefined)
            .then((res) => setLocalProbe(res))
            .catch(() => undefined);
        } else {
          const nextSpec = target?.specId ?? defaultSpec;
          await desktopIpc
            .studioColabConfigure(clientId.trim(), nextSpec, "colab_api", allowGpuFallback,
              undefined, undefined, undefined, colabGpuFallbackOrder);
          if (!mounted.current) return;
          setExecutionMode("colab_api");
          setDefaultSpec(nextSpec);
        }
        setGpuPowerOn(true);
        const msg = t("studio.gpuTurnedOnToast", { target: target?.label ?? defaultSpec });
        setNotice(msg);
        pushToast({ kind: "success", title: msg });
        appendOutput({ level: "success", source: "studio", message: msg });
      }
      await refreshAll().catch(() => undefined);
    } catch (err) {
      if (mounted.current) setErrorMsg(formatStudioError(err, t));
    } finally {
      gpuPowerChangingRef.current = false;
      if (mounted.current) setBusy(false);
    }
  }

  applyGpuSyncRef.current = (opId, action) => {
    if (opId && lastHandledGpuOpRef.current === opId) return;
    if (opId) lastHandledGpuOpRef.current = opId;
    if (action.target) {
      setPreferredGpuTarget(action.target);
    }
    const nextOn =
      action.power === "on"
        ? true
        : action.power === "off"
          ? false
          : !gpuPowerOnRef.current;
    void handleToggleGpuPower(nextOn, action.target);
  };

  const seq2seq = isSeq2SeqModelName(baseModel);
  const effectiveTrainingObjective = seq2seq ? "sft" : trainingObjective ?? "sft";
  const isPreferenceTraining = effectiveTrainingObjective !== "sft";
  const usesPreferencePairs = isPreferenceTraining && preferenceSource === "pairs";
  const preferenceTrait = pairTraitFilter.trim();
  const trainingDataReady = usesPreferencePairs
    ? pairs.some((pair) => !preferenceTrait || pair.trait === preferenceTrait)
    : Boolean(manifestId);
  const beta = draftBeta ?? "0.1";
  const parsedBeta = Number(beta);
  const validBeta = isPreferenceBeta(parsedBeta);
  const validEpochs = isPositiveInteger(Number(epochs));
  const validLoraRank = isPositiveInteger(Number(loraR));
  const checkpointPath = resumeFromCheckpoint.trim();
  const mlxTraining = executionMode === "local_mlx";
  const unsupportedMlxTraining = mlxTraining && (isPreferenceTraining || Boolean(checkpointPath));
  const qaWarnings = qaResult ? [
    ["studio.preferenceQaIdentical", qaResult.qa.identical_response_count],
    ["studio.preferenceQaEmptyFields", qaResult.qa.empty_fields_count ?? 0],
    ["studio.preferenceQaDuplicatePrompts", qaResult.qa.duplicate_prompt_count ?? 0],
    ["studio.preferenceQaLengthRatio", qaResult.qa.length_ratio_warnings ?? 0],
  ] as const : [];
  const workspaceOrder = overview?.colab.colab_gpu_fallback_order;
  const savedFallbackOrder = Array.isArray(workspaceOrder) ? workspaceOrder : DEFAULT_COLAB_GPU_FALLBACK_ORDER;
  const launchDisabled = busy || !gpuPowerOn || !trainingDataReady || !baseModel.trim()
    || !validEpochs || !validLoraRank || unsupportedMlxTraining || (isPreferenceTraining && !validBeta);
  const notebookExportDisabled = busy || exportingNotebook || !baseModel.trim() || !validEpochs || !validLoraRank
    || (isPreferenceTraining && (!validBeta || !trainingDataReady));
  const finetuneOptions = {
    ...(trainingObjective ? { trainingObjective: effectiveTrainingObjective } : {}),
    ...(isPreferenceTraining ? { preferenceSource } : {}),
    ...(isPreferenceTraining && validBeta ? { beta: parsedBeta } : {}),
    ...(isPreferenceTraining && preferenceTrait ? { pairTraitFilter: preferenceTrait } : {}),
    ...(checkpointPath ? { resumeFromCheckpoint: checkpointPath } : {}),
    ...(colabGpuFallbackOrder ? { colabGpuFallbackOrder } : {}),
  };
  const proPayload = Object.keys(proOverrides).length ? { pro_config: proOverrides } : {};
  const targetFamily: TrainingTargetFamily = mlxTraining ? "text_mlx" : seq2seq ? "text_seq2seq" : "text_causal";
  const estimatePayload = {
    baseModel: baseModel.trim(),
    targetFamily,
    ...(validLoraRank ? { loraR: Number(loraR) } : {}),
    ...(estimatorContextLength ? { maxSeqLength: Number(estimatorContextLength) } : {}),
    ...(availableVram ? { availableVramGb: Number(availableVram) } : {}),
    ...proPayload,
  };
  const estimateKey = JSON.stringify(estimatePayload);
  const estimate = vramEstimate?.key === estimateKey ? vramEstimate.result : undefined;
  const canEstimate = Boolean(baseModel.trim()) && validLoraRank
    && (!estimatorContextLength || isPositiveInteger(Number(estimatorContextLength)))
    && (!availableVram || (Number.isFinite(Number(availableVram)) && Number(availableVram) > 0));
  const whisperLaunchDisabled = busy || !gpuPowerOn || mlxTraining || !whisperBundle.trim() || !whisperModel.trim()
    || !isPositiveInteger(Number(whisperDuration));

  function setProValue<K extends keyof ProTrainingConfig>(key: K, value: ProTrainingConfig[K]) {
    setProOverrides((current) => {
      const next = { ...current };
      if (value === undefined) delete next[key];
      else next[key] = value;
      return next;
    });
  }

  function changeTargetModules(value: string) {
    setTargetModules(value);
    const modules = value.trim();
    const preset = TARGET_MODULE_PRESETS.find((choice) => choice === modules);
    setProValue("target_modules", modules ? preset ?? modules.split(",").map((item) => item.trim()) : undefined);
  }

  async function estimateVram() {
    if (!canEstimate || estimatingVram) return;
    setEstimatingVram(true);
    try {
      const result = await desktopIpc.studioEstimateVram(estimatePayload);
      if (mounted.current) setVramEstimate({ key: estimateKey, result });
    } catch {
      if (mounted.current) setVramEstimate({ key: estimateKey });
    } finally {
      if (mounted.current) setEstimatingVram(false);
    }
  }

  async function exportProTrainingPreset() {
    if (workingOnPreset) return;
    setWorkingOnPreset(true);
    setProPresetError(null);
    try {
      const hyperparameters: TrainingPresetHyperparameters = {
        ...importedPresetMeta?.hyperparameters,
        epochs, lora_r: loraR, learning_rate: learningRate, lisa_layers: lisaLayers, runtime_spec: defaultSpec,
        training_objective: effectiveTrainingObjective, preference_source: preferenceSource,
        pair_trait_filter: preferenceTrait,
        ...(isPreferenceTraining ? { beta } : {}),
      };
      if (!isPreferenceTraining) delete hyperparameters.beta;
      readTextPresetSettings(hyperparameters);
      const { preset_json: json } = await desktopIpc.studioExportTrainingPreset({
        ...importedPresetMeta, ...proPayload, targetFamily, hyperparameters,
      });
      if (!mounted.current) return;
      if (typeof json !== "string") throw new Error();
      setProPresetDraft(json);
      downloadStudioFile(json, "dataforge-training-preset.json", "application/json");
    } catch (err) {
      if (mounted.current) setProPresetError(err instanceof DesktopIpcError ? formatStudioError(err, t) : t("studio.presetInvalid"));
    } finally {
      if (mounted.current) setWorkingOnPreset(false);
    }
  }

  async function importProTrainingPreset() {
    if (workingOnPreset || !proPresetDraft?.trim()) return;
    setWorkingOnPreset(true);
    setProPresetError(null);
    try {
      const preset = await desktopIpc.studioImportTrainingPreset({ presetJson: proPresetDraft });
      if (!mounted.current) return;
      if (preset.target_family === "vlm" || preset.target_family === "whisper") {
        setProPresetError(t("studio.pro.presetTextOnly"));
        return;
      }
      const { name, notes, hyperparameters } = preset;
      const settings = readTextPresetSettings(hyperparameters);
      const target = preset.pro_config.target_modules;
      setImportedPresetMeta({ name, notes, hyperparameters });
      setProOverrides(preset.pro_config);
      setTargetModules(Array.isArray(target) ? target.join(", ") : target ?? "");
      if (settings.epochs !== undefined) setEpochs(settings.epochs);
      if (settings.loraR !== undefined) setLoraR(settings.loraR);
      if (settings.learningRate !== undefined) setLearningRate(settings.learningRate);
      if (settings.lisaLayers !== undefined) setLisaLayers(settings.lisaLayers);
      if (settings.runtimeSpec !== undefined) setDefaultSpec(settings.runtimeSpec);
      if (settings.objective !== undefined) setTrainingObjective(settings.objective);
      if (settings.source !== undefined) setPreferenceSource(settings.source);
      if (settings.trait !== undefined) setPairTraitFilter(settings.trait);
      if (settings.beta !== undefined) setBeta(settings.beta);
      setPreferenceQa(null);
      setProPresetDraft(null);
      pushToast({ kind: "success", title: t("studio.presetApplied") });
    } catch (err) {
      if (mounted.current) setProPresetError(err instanceof DesktopIpcError ? formatStudioError(err, t) : t("studio.presetInvalid"));
    } finally {
      if (mounted.current) setWorkingOnPreset(false);
    }
  }

  function announceTrainingRun(run: StudioRun) {
    if (!mounted.current) return;
    setHideTelemetryOutputs(false);
    const msg = `${t("studio.runCreated")}: ${run.run_id} (${run.status})`;
    setNotice(msg);
    pushToast({ kind: "success", title: t("toast.runLaunched"), detail: run.run_id });
    appendOutput({ level: "success", source: "studio", message: msg });
  }

  function launchWhisper() {
    if (whisperLaunchDisabled || gpuPowerChangingRef.current) return;
    void runBusy(async () => {
      const { run } = await desktopIpc.studioWhisperFinetuneLaunch({
        bundleId: whisperBundle.trim(),
        baseModel: whisperModel.trim(),
        ...(whisperLanguage.trim() ? { language: whisperLanguage.trim() } : {}),
        task: whisperTask,
        maxDurationMs: Number(whisperDuration),
        executionMode,
        runtimeSpec: defaultSpec,
      });
      announceTrainingRun(run);
    });
  }

  function launchFinetune() {
    if (launchDisabled || gpuPowerChangingRef.current) return;
    void runBusy(async () => {
      const res = await desktopIpc.studioFinetuneLaunch({
        baseModel: baseModel.trim(),
        manifestArtifactId: usesPreferencePairs ? "" : manifestId,
        epochs: String(Number(epochs)),
        loraR: String(Number(loraR)),
        learningRate,
        runtimeSpec: defaultSpec,
        executionMode,
        vaccineVectorId,
        ...finetuneOptions,
        ...proPayload,
        ...(Number(lisaLayers) > 0 ? { lisaLayers } : {}),
      });
      announceTrainingRun(res.run);
    });
  }

  function exportPreferencePairs() {
    if (!usesPreferencePairs) return;
    void runBusy(async () => {
      setPreferenceQa(null);
      const result = await desktopIpc.studioPairsExportPreference({ traitName: preferenceTrait || undefined });
      if (mounted.current) setPreferenceQa(result);
    });
  }

  function extractSteeringVector() {
    if (busy || !gpuPowerOn || gpuPowerChangingRef.current || pairs.length === 0 || !traitName.trim()) return;
    void runBusy(async () => {
      const res = await desktopIpc.studioSteeringExtract({
        baseModel: baseModel.trim(),
        traitName: traitName.trim(),
        layerFraction,
        runtimeSpec: defaultSpec,
        executionMode,
      });
      if (!mounted.current) return;
      setHideTelemetryOutputs(false);
      const msg = `${t("studio.vectorExtracted")}: ${res.vector.vector_id}`;
      setNotice(msg);
      pushToast({ kind: "success", title: msg });
      appendOutput({ level: "success", source: "steering", message: msg });
    });
  }

  async function handleDisconnectRuntime() {
    if (busy || disconnectingRuntime) return;
    setDisconnectingRuntime(true);
    setErrorMsg(null);
    setNotice(null);
    try {
      await desktopIpc.studioColabDisconnect(false);
      if (!mounted.current) return;
      const msg = t("studio.disconnectDone");
      setNotice(msg);
      pushToast({ kind: "info", title: msg });
      appendOutput({ level: "info", source: "colab", message: msg });
      await refreshAll();
    } catch (err) {
      setErrorMsg(formatStudioError(err, t));
    } finally {
      setDisconnectingRuntime(false);
    }
  }

  async function handleRunScratchpadCell(code: string, resetRuntime: boolean) {
    if (!gpuPowerOn || gpuPowerChangingRef.current) throw new Error("GPU OFF");
    const res = await desktopIpc.studioColabExecCell({
      code,
      executionMode,
      runtimeSpec: defaultSpec,
      timeoutS: 120,
      resetRuntime,
    });
    if (!mounted.current) return res;
    appendOutput({
      level: res.ok ? "success" : "error",
      source: "scratchpad",
      message: `${res.runtime_spec} (${res.duration_ms}ms)${res.reused_runtime ? " [reused]" : ""}`,
    });
    await refreshAll().catch(() => undefined);
    return res;
  }

  async function handleExportNotebook() {
    if (notebookExportDisabled) return;
    setExportingNotebook(true);
    setErrorMsg(null);
    setNotice(null);
    try {
      const res = await desktopIpc.studioNotebookExport({
        baseModel: baseModel.trim(),
        manifestArtifactId: usesPreferencePairs ? "" : manifestId,
        epochs: String(Number(epochs)),
        loraR: String(Number(loraR)),
        learningRate,
        runtimeSpec: defaultSpec,
        vaccineVectorId,
        lisaLayers,
        scratchpadCode,
        ...finetuneOptions,
        ...proPayload,
      });
      if (!mounted.current) return;
      downloadStudioFile(res.notebook_json, res.filename, "application/x-ipynb+json");
      const msg = t("studio.exportIpynbDone", { path: res.relative_path });
      setNotice(msg);
      pushToast({ kind: "success", title: msg });
      appendOutput({ level: "success", source: "colab", message: msg });
    } catch (err) {
      setErrorMsg(formatStudioError(err, t));
    } finally {
      setExportingNotebook(false);
    }
  }

  const finetunePresetJson = showFinetuneCode ? JSON.stringify(
    {
      baseModel: baseModel.trim(),
      epochs,
      loraR,
      learningRate,
      lisaLayers,
      runtimeSpec: defaultSpec,
      executionMode,
      ...finetuneOptions,
      ...(preferenceSource !== "pairs" && { preferenceSource }),
      ...(preferenceTrait && { pairTraitFilter: preferenceTrait }),
      ...(vaccineVectorId ? { vaccineVectorId } : {}),
    },
    null,
    2,
  ) : "";

  async function copyFinetunePreset() {
    try {
      if (!navigator.clipboard?.writeText) return;
      await navigator.clipboard.writeText(finetunePresetJson);
      pushToast({ kind: "info", title: t("studio.presetCopied") });
    } catch { /* Clipboard access can be denied by the webview. */ }
  }

  function applyFinetunePreset() {
    if (busy) return;
    try {
      const parsed = JSON.parse(presetJsonDraft) as Record<string, unknown>;
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("invalid");
      const { baseModel: model, runtimeSpec, executionMode: mode, vaccineVectorId: vaccine } = parsed;
      const {
        trainingObjective: objective, beta: presetBeta, preferenceSource: source = "pairs",
        pairTraitFilter: trait = "", resumeFromCheckpoint: checkpoint = "", colabGpuFallbackOrder: fallbackOrder,
      } = parsed;
      const presetBetaText = typeof presetBeta === "string" ? presetBeta.trim() : presetBeta;
      const modes: readonly unknown[] = ["colab_api", "notebook_fallback", "local", "local_mlx", "ssh_remote"];
      if (typeof model !== "string" || !model.trim()
        || typeof runtimeSpec !== "string" || !runtimeSpec.trim()
        || !modes.includes(mode)
        || (vaccine !== undefined && typeof vaccine !== "string")) throw new Error("invalid");
      if ((objective !== undefined && objective !== "sft" && objective !== "dpo" && objective !== "orpo")
        || (source !== "pairs" && source !== "dataset")
        || (presetBeta !== undefined && ((typeof presetBeta !== "number" && typeof presetBeta !== "string")
          || !isPreferenceBeta(Number(presetBetaText))))
        || typeof trait !== "string" || typeof checkpoint !== "string"
        || (fallbackOrder !== undefined && (!Array.isArray(fallbackOrder) || fallbackOrder.length === 0
          || !fallbackOrder.every((gpu) => COLAB_FALLBACK_GPUS.includes(gpu))
          || new Set(fallbackOrder).size !== fallbackOrder.length))) throw new Error("invalid");
      for (const key of ["epochs", "loraR", "learningRate", "lisaLayers"] as const) {
        const value = parsed[key];
        if ((typeof value !== "number" && typeof value !== "string")
          || (typeof value === "string" && !value.trim())) throw new Error("invalid");
        const number = Number(value);
        if ((key === "epochs" || key === "loraR") ? !isPositiveInteger(number)
          : key === "lisaLayers" ? !Number.isSafeInteger(number) || number < 0
          : !Number.isFinite(number) || number <= 0) {
          throw new Error("invalid");
        }
      }
      // Validate the entire preset before changing any live form state.
      setBaseModel(model.trim());
      setCustomModelSelected(!MODEL_PRESETS.some((p) => p.id === model.trim()));
      setEpochs(String(Number(parsed.epochs)));
      setLoraR(String(Number(parsed.loraR)));
      setLearningRate(String(parsed.learningRate));
      setLisaLayers(String(parsed.lisaLayers));
      setDefaultSpec(runtimeSpec.trim());
      setExecutionMode(mode as StudioExecutionMode);
      setVaccineVectorId(typeof vaccine === "string" ? vaccine.trim() : "");
      setTrainingObjective(objective);
      setBeta(presetBetaText === undefined ? undefined : String(presetBetaText));
      setPreferenceSource(source);
      setPairTraitFilter(trait.trim());
      setResumeFromCheckpoint(checkpoint.trim());
      setColabGpuFallbackOrder(fallbackOrder);
      setPreferenceQa(null);
      setPresetImportError(null);
      setPresetImportOpen(false);
      pushToast({ kind: "success", title: t("studio.presetApplied") });
    } catch {
      setPresetImportError(t("studio.presetInvalid"));
    }
  }

  return (
    <div className="studio-stack">
      <NotebookToolbar
        tabs={studioTabs}
        active={activeCell}
        onSelect={setActiveCell}
        ariaLabel={t("studio.cellsAria")}
        runtimeBadge={studioRuntimeBadge}
        allCollapsed={allStudioCollapsed}
        onToggleCollapseAll={toggleCollapseAllStudio}
        collapseAllLabel={t("studio.collapseAll")}
        expandAllLabel={t("studio.expandAll")}
        onClearOutputs={clearStudioOutputs}
        clearOutputsLabel={t("studio.clearOutputs")}
        onRuntimeClick={() => resourceRef.current?.scrollIntoView?.({ block: "nearest" })}
      />
      <div ref={resourceRef}>
        <ResourceMonitorStrip
          executionMode={executionMode}
          localDevice={localDevice}
          defaultSpec={defaultSpec}
          localProbe={localProbe}
          specs={specs}
          latestRun={overview?.runs?.[0] ?? null}
          gpuPowerOn={gpuPowerOn}
          preferredGpuTarget={preferredGpuTarget}
          onChangePreferredGpuTarget={setPreferredGpuTarget}
          onToggleGpuPower={(nextOn) => void handleToggleGpuPower(nextOn)}
          onReprobeLocal={probeLocalHardware}
          busy={busy || probingLocal}
        />
      </div>
      {notice && <div className="source-result" role="status">{notice}</div>}
      {errorMsg && <div className="action-error" role="alert">{errorMsg}</div>}

      {(activeCell === "all" || activeCell === "runtime") && (
      <ColabCell
        index={1}
        status={isInfraReady ? "done" : "active"}
        ariaLabelledBy="colab-bridge-title"
        onRun={() => {
          if (isLocalExecutionMode(executionMode)) probeLocalHardware();
          else if (executionMode === "ssh_remote") probeSshHardware();
          else manualRefresh();
        }}
        runDisabled={busy || probingLocal || probingSsh}
        runLabel={`${t("studio.cellRun")}: ${t("studio.colabTitle")}`}
        collapsed={collapsedCells.includes("runtime")}
        onToggleCollapse={() => toggleStudioCell("runtime")}
        collapseLabel={t("studio.cellCollapse")}
        expandLabel={t("studio.cellExpand")}
        collapsedTitle={t("studio.colabTitle")}
      >
        <div className="d5-toolbar" data-testid="colab-compact-bar">
          <div className="d5-inline-head">
            <h2 id="colab-bridge-title">{t("studio.colabTitle")}</h2>
            <InfoPopover
              label={t("studio.infoPopoverLabel")}
              text={`${t("studio.colabSubtitle")} ${t("studio.gpuAutoShutdownNote")}`}
            />
          </div>
          <div className="d5-actions">
            <span className="d5-badge">
              {executionMode === "local_mlx"
                ? "MLX"
                : executionMode === "ssh_remote"
                  ? (overview?.colab.ssh?.target || "SSH")
                  : executionMode === "local"
                    ? `${localDevice.toUpperCase()}`
                    : `${defaultSpec} · ${
                        overview?.colab.active_runtime?.active
                          ? t("studio.runtimeWarm", {
                              spec: overview.colab.active_runtime.spec_id || defaultSpec,
                              idle: overview.colab.active_runtime.idle_seconds,
                            })
                          : t("studio.runtimeIdle")
                      }`}
            </span>
            <span
              className={`d5-capability-state ${isInfraReady ? "ready" : "pending"}`}
            >
              {executionMode === "local_mlx"
                ? t("studio.localMlxModeBadge")
                : executionMode === "ssh_remote"
                  ? t("studio.sshModeBadge")
                  : executionMode === "local"
                    ? t("studio.localModeBadge")
                    : overview?.colab.connected
                      ? t("studio.colabConnected")
                      : t("studio.colabFallbackBadge")}
            </span>
            <button
              type="button"
              className="secondary-action"
              aria-expanded={showColabConfig}
              onClick={() => setShowColabConfig((prev) => !prev)}
            >
              {t("studio.colabSettingsToggle")}
            </button>
          </div>
        </div>
        {showColabConfig && (
          <>
            <div className="studio-form-grid">
              <label className="studio-field">
                <span>{t("studio.gpuSpec")}</span>
                <select
                  value={defaultSpec}
                  onChange={(e) => setDefaultSpec(e.currentTarget.value)}
                  disabled={busy}
                >
                  {(specs.length > 0 ? specs : [{ spec_id: "gpu_t4", accelerator_type: "NVIDIA_TESLA_T4", vram_gb: 16, eligible: true }]).map((item) => {
                    const id = item.spec_id ?? item.acceleratorType ?? "gpu_t4";
                    const shapeTag = item.shape === "SHAPE_HIGHMEM" ? " · High-RAM" : "";
                    return (
                      <option key={id} value={id} disabled={item.eligible === false}>
                        {item.accelerator_type ?? item.acceleratorType ?? id}
                        {shapeTag}
                        {item.vram_gb ? ` (${item.vram_gb} GB)` : ""}
                      </option>
                    );
                  })}
                </select>
              </label>
              <label className="studio-field">
                <span>{t("studio.clientId")}</span>
                <input
                  type="text"
                  value={clientId}
                  placeholder="123456-abc.apps.googleusercontent.com"
                  onChange={(e) => setClientId(e.currentTarget.value)}
                  disabled={busy}
                />
              </label>
              <label className="studio-field">
                <span>{t("studio.executionMode")}</span>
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
              <label className="studio-field">
                <span>{t("studio.idleTimeout")}</span>
                <select
                  aria-label={t("studio.idleTimeout")}
                  value={String(idleTimeoutMinutes)}
                  onChange={(e) => setIdleTimeoutMinutes(Number(e.currentTarget.value))}
                  disabled={busy}
                >
                  <option value="0">{t("studio.idleDisabled")}</option>
                  <option value="15">15 min</option>
                  <option value="30">30 min</option>
                  <option value="60">60 min</option>
                  <option value="120">120 min</option>
                </select>
              </label>
              {isLocalExecutionMode(executionMode) ? (
                <>
                  <label className="studio-field">
                    <span>{t("studio.localPythonPath")}</span>
                    <input
                      type="text"
                      value={localPython}
                      placeholder={t("studio.localPythonPlaceholder")}
                      onChange={(e) => setLocalPython(e.currentTarget.value)}
                      disabled={busy || probingLocal}
                    />
                  </label>
                  {executionMode === "local" && (
                    <label className="studio-field">
                      <span>{t("studio.localDevice")}</span>
                      <select
                        value={localDevice}
                        onChange={(e) => setLocalDevice(e.currentTarget.value as StudioLocalDevicePreference)}
                        disabled={busy || probingLocal}
                      >
                        <option value="auto">{t("studio.localDeviceAuto")}</option>
                        <option value="cuda">CUDA (NVIDIA GPU)</option>
                        <option value="mps">Apple MPS (Metal)</option>
                        <option value="cpu">CPU</option>
                      </select>
                    </label>
                  )}
                </>
              ) : (
                <>
                  <label className="studio-checkbox studio-span-full">
                    <input
                      type="checkbox"
                      checked={allowGpuFallback}
                      onChange={(e) => setAllowGpuFallback(e.currentTarget.checked)}
                      disabled={busy}
                    />
                    <span>
                      {t("studio.allowGpuFallback")}
                      <small className="d5-subcopy"> {t("studio.allowGpuFallbackNote")}</small>
                    </span>
                  </label>
                  <div className="studio-field">
                    <label className="studio-field">
                      <span>{t("studio.gpuFallbackOrder")}</span>
                      <select
                        value={colabGpuFallbackOrder?.join(",") ?? ""}
                        onChange={(e) => setColabGpuFallbackOrder(e.currentTarget.value ? e.currentTarget.value.split(",") : undefined)}
                        disabled={busy}
                      >
                        <option value="">{t("studio.gpuFallbackDefault")}</option>
                        {COLAB_GPU_FALLBACK_PRESETS.map((order) => (
                          <option key={order} value={order}>{order.replaceAll(",", " → ")}</option>
                        ))}
                        {colabGpuFallbackOrder && !COLAB_GPU_FALLBACK_PRESETS.includes(colabGpuFallbackOrder.join(",")) && (
                          <option value={colabGpuFallbackOrder.join(",")}>{colabGpuFallbackOrder.join(" → ")}</option>
                        )}
                      </select>
                    </label>
                    <small>{t("studio.gpuFallbackSavedOrder", { order: savedFallbackOrder.join(" → ") })}</small>
                  </div>
                </>
              )}
            </div>
            {isLocalExecutionMode(executionMode) && localProbe && (() => {
              const effectiveInstallHint =
                executionMode === "local_mlx" && localProbe.mlx_install_hint
                  ? localProbe.mlx_install_hint
                  : localProbe.install_hint;
              const showMlxBadge =
                executionMode === "local_mlx" ||
                Boolean(localProbe.apple_silicon) ||
                localProbe.os === "Darwin";
              return (
              <div className="studio-stack" data-testid="local-probe-panel" aria-live="polite">
                <div className="d5-toolbar">
                  <strong>{t("studio.localProbeTitle")}</strong>
                  <span className="d5-badge">
                    {`${executionMode === "local_mlx" ? "APPLE MLX" : localProbe.accelerator.toUpperCase()}${
                      localProbe.cuda_device_name ? ` (${localProbe.cuda_device_name})` : ""
                    } · ${localProbe.system_ram_gb} GB RAM${
                      localProbe.cuda_vram_gb > 0 ? ` · ${localProbe.cuda_vram_gb} GB VRAM` : ""
                    } · ${localProbe.disk_free_gb} GB`}
                  </span>
                </div>
                <div className="d5-actions">
                  <span className={`d5-capability-state ${localProbe.finetune_ready ? "ready" : "pending"}`}>
                    {localProbe.finetune_ready ? t("studio.localReadyFinetune") : t("studio.localMissingDeps")}
                  </span>
                  {showMlxBadge && (
                    <span className={`d5-capability-state ${localProbe.mlx_ready ? "ready" : "pending"}`}>
                      {localProbe.mlx_ready ? t("studio.localReadyMlx") : t("studio.localMissingMlx")}
                    </span>
                  )}
                  <span className={`d5-capability-state ${localProbe.steering_ready ? "ready" : "pending"}`}>
                    {t("studio.localReadySteering")}
                  </span>
                  <span className={`d5-capability-state ${localProbe.streaming_surgery_ready ? "ready" : "pending"}`}>
                    {t("studio.localReadySurgery")}
                  </span>
                </div>
                {localProbe.probe_error && <div className="action-error">{localProbe.probe_error}</div>}
                {effectiveInstallHint && (
                  <p className="d5-subcopy">
                    {t("studio.localInstallHint")} <code>{effectiveInstallHint}</code>
                  </p>
                )}
                {localProbe.tier_recommendations.length > 0 && (
                  <ul className="studio-pair-list">
                    {localProbe.tier_recommendations.map((rec) => (
                      <li key={rec.tier} className="studio-pair-item">
                        <strong>{rec.tier}</strong> [{rec.status}]: {rec.note}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
              );
            })()}
            <div className="d5-actions">
              <button
                type="button"
                className="primary-action"
                disabled={busy}
                onClick={() => void runBusy(async () => {
                  const localCustomized =
                    isLocalExecutionMode(executionMode) ||
                    localPython.trim() !== (overview?.colab.local_python ?? "") ||
                    localDevice !== (overview?.colab.local_device ?? "auto");
                  const idleCustomized =
                    idleTimeoutMinutes !== (overview?.colab.idle_timeout_minutes ?? 30);
                  await desktopIpc.studioColabConfigure(
                    clientId.trim(),
                    defaultSpec,
                    executionMode,
                    allowGpuFallback,
                    localCustomized ? localPython.trim() : undefined,
                    localCustomized ? localDevice : undefined,
                    idleCustomized ? idleTimeoutMinutes : undefined,
                    colabGpuFallbackOrder ?? (isLocalExecutionMode(executionMode) ? undefined : DEFAULT_COLAB_GPU_FALLBACK_ORDER),
                  );
                  colabInitRef.current = false;
                  setNotice(t("studio.colabSaved"));
                })}
              >
                {t("studio.saveColabConfig")}
              </button>
              {isLocalExecutionMode(executionMode) && (
                <button
                  type="button"
                  className="secondary-action"
                  disabled={busy || probingLocal}
                  onClick={probeLocalHardware}
                >
                  {probingLocal ? t("studio.localProbing") : t("studio.localProbeBtn")}
                </button>
              )}
              <button
                type="button"
                className="secondary-action"
                disabled={busy}
                onClick={() => void runBusy(async () => {
                  const res = await desktopIpc.studioColabLogin("", true);
                  if (res) setNotice(t("studio.colabLoginSuccess"));
                })}
              >
                {t("studio.colabLoginJson")}
              </button>
              {clientId.trim() && (
                <button
                  type="button"
                  className="secondary-action"
                  disabled={busy}
                  onClick={() => void runBusy(async () => {
                    const res = await desktopIpc.studioColabLogin(clientId.trim(), false);
                    if (res) setNotice(t("studio.colabLoginSuccess"));
                  })}
                >
                  {t("studio.colabLoginClientId")}
                </button>
              )}
            </div>

            <div className="colab-oauth-checklist" aria-label={t("studio.oauthChecklist")}>
              {(overview?.colab.oauth_checklist ?? [
                { id: "client_id", ok: Boolean(clientId.trim()), detail: clientId.trim() ? "Configured" : "" },
                { id: "sign_in", ok: Boolean(overview?.colab.connected), detail: "" },
                {
                  id: "runtime_ready",
                  ok: isLocalExecutionMode(executionMode) || (Boolean(clientId.trim()) && Boolean(overview?.colab.connected)),
                  detail: "",
                },
              ]).map((step) => {
                const labelKey =
                  step.id === "client_id"
                    ? "studio.oauthStepClientId"
                    : step.id === "sign_in"
                      ? "studio.oauthStepSignIn"
                      : "studio.oauthStepRuntime";
                return (
                  <div key={step.id} className={`colab-oauth-step ${step.ok ? "is-ok" : "is-pending"}`}>
                    <span className="colab-oauth-mark" aria-hidden="true">{step.ok ? "✓" : "○"}</span>
                    <span>{t(labelKey)}</span>
                  </div>
                );
              })}
              <span className="colab-runtime-bar">
                {overview?.colab.active_runtime?.active
                  ? t("studio.runtimeWarm", {
                      spec: overview.colab.active_runtime.spec_id || defaultSpec,
                      idle: overview.colab.active_runtime.idle_seconds,
                    })
                  : t("studio.runtimeIdle")}
              </span>
              {overview?.colab.active_runtime?.active && (
                <ConfirmActionButton
                  identity={JSON.stringify([overview.colab.active_runtime.runtime_name, overview.colab.active_runtime.started_at, overview.colab.active_runtime.spec_id])}
                  className="bottom-panel-btn"
                  disabled={busy || disconnectingRuntime}
                  label={disconnectingRuntime ? t("studio.disconnecting") : t("studio.disconnectRuntime")}
                  description={t("studio.confirmDisconnect", { target: overview.colab.active_runtime.spec_id || defaultSpec })}
                  onConfirm={() => void handleDisconnectRuntime()}
                />
              )}
            </div>

            <ColabScratchpadPanel
              code={scratchpadCode}
              onChangeCode={setScratchpadCode}
              busy={busy}
              activeRuntime={overview?.colab.active_runtime}
              onRunCell={handleRunScratchpadCell}
            />
          </>
        )}

        {executionMode === "ssh_remote" && (
          <div className="studio-stack" data-testid="ssh-remote-panel">
            <div className="d5-toolbar">
              <div className="d5-inline-head">
                <strong>{t("studio.sshTitle")}</strong>
                <InfoPopover label={t("studio.infoPopoverLabel")} text={t("studio.sshSubtitle")} />
              </div>
              <span className={`d5-capability-state ${overview?.colab.ssh?.has_key ? "ready" : "pending"}`}>
                {overview?.colab.ssh?.has_key ? t("studio.sshKeyPresent") : t("studio.sshKeyMissing")}
              </span>
            </div>
            <div className="studio-form-grid">
              <label className="studio-field">
                <span>{t("studio.sshHostId")}</span>
                <input
                  type="text"
                  value={sshHostId}
                  onChange={(e) => setSshHostId(e.currentTarget.value)}
                  disabled={busy}
                />
              </label>
              <label className="studio-field">
                <span>{t("studio.sshHostname")}</span>
                <input
                  type="text"
                  value={sshHostname}
                  placeholder="gpu.example.net"
                  onChange={(e) => setSshHostname(e.currentTarget.value)}
                  disabled={busy}
                />
              </label>
              <label className="studio-field">
                <span>{t("studio.sshPort")}</span>
                <input
                  type="number"
                  min={1}
                  max={65535}
                  value={sshPort}
                  onChange={(e) => setSshPort(e.currentTarget.value)}
                  disabled={busy}
                />
              </label>
              <label className="studio-field">
                <span>{t("studio.sshUsername")}</span>
                <input
                  type="text"
                  value={sshUsername}
                  onChange={(e) => setSshUsername(e.currentTarget.value)}
                  disabled={busy}
                />
              </label>
              <label className="studio-field">
                <span>{t("studio.sshWorkDir")}</span>
                <input
                  type="text"
                  value={sshWorkDir}
                  onChange={(e) => setSshWorkDir(e.currentTarget.value)}
                  disabled={busy}
                />
              </label>
              <label className="studio-field">
                <span>{t("studio.sshPython")}</span>
                <input
                  type="text"
                  value={sshPython}
                  onChange={(e) => setSshPython(e.currentTarget.value)}
                  disabled={busy}
                />
              </label>
              <label className="studio-field">
                <span>{t("studio.sshHostKeyPolicy")}</span>
                <select
                  value={sshHostKeyPolicy}
                  onChange={(e) => setSshHostKeyPolicy(e.currentTarget.value as StudioSshHostKeyPolicy)}
                  disabled={busy}
                >
                  <option value="strict">strict (Verified known_hosts)</option>
                  <option value="accept_new">accept_new (TOFU)</option>
                </select>
              </label>
              <label className="studio-field">
                <span>{t("studio.sshKnownHosts")}</span>
                <input
                  type="text"
                  value={sshKnownHosts}
                  placeholder="/Users/me/.ssh/known_hosts"
                  onChange={(e) => setSshKnownHosts(e.currentTarget.value)}
                  disabled={busy}
                />
              </label>
            </div>
            <div className="d5-actions">
              <button
                type="button"
                className="primary-action"
                disabled={busy || !sshHostname.trim()}
                onClick={() => void runBusy(async () => {
                  const parsedPort = Number.parseInt(sshPort, 10);
                  await desktopIpc.studioSshConfigure({
                    hostId: sshHostId.trim() || "default",
                    hostname: sshHostname.trim(),
                    port: Number.isFinite(parsedPort) ? parsedPort : 22,
                    username: sshUsername.trim() || "root",
                    remoteWorkDir: sshWorkDir.trim() || "~/dataforge_studio",
                    remotePython: sshPython.trim() || "python3",
                    hostKeyPolicy: sshHostKeyPolicy,
                    knownHostsPath: sshKnownHosts.trim(),
                    setAsDefaultMode: true,
                  });
                  setSavedSshConfigKey(sshConfigKey);
                  colabInitRef.current = false;
                  setNotice(t("studio.sshSaved"));
                })}
              >
                {t("studio.sshSaveConfig")}
              </button>
              <button
                type="button"
                className="secondary-action"
                disabled={busy || probingSsh || !sshHostname.trim() || sshConfigKey !== savedSshConfigKey}
                title={sshConfigKey !== savedSshConfigKey ? t("studio.sshSaveConfig") : undefined}
                onClick={probeSshHardware}
              >
                {probingSsh ? t("studio.sshProbing") : t("studio.sshProbeBtn")}
              </button>
            </div>
            <label className="studio-field studio-span-full">
              <span>{t("studio.sshKeyLabel")}</span>
              <textarea
                data-testid="ssh-private-key-input"
                rows={3}
                value={sshPrivateKey}
                placeholder={t("studio.sshKeyPlaceholder")}
                autoComplete="off"
                spellCheck={false}
                autoCapitalize="off"
                onChange={(e) => setSshPrivateKey(e.currentTarget.value)}
                disabled={busy}
              />
            </label>
            <div className="d5-actions">
              <button
                type="button"
                className="secondary-action"
                disabled={busy || !sshPrivateKey.trim()}
                onClick={() => void runBusy(async () => {
                  const keyMaterial = sshPrivateKey;
                  setSshPrivateKey("");
                  const slot = `ssh_key:${sshHostId.trim() || "default"}`;
                  const saved = await desktopIpc.secretsSet(slot, keyMaterial);
                  setSshKeyWarning(saved.warning ?? null);
                  setNotice(t("studio.sshKeySaved"));
                })}
              >
                {t("studio.sshKeySave")}
              </button>
              {overview?.colab.ssh?.has_key && (
                <ConfirmActionButton
                  identity={sshHostId.trim() || "default"}
                  label={t("studio.sshKeyDelete")}
                  description={t("studio.confirmKeyDelete", { target: sshHostId.trim() || "default" })}
                  className="secondary-action"
                  disabled={busy}
                  onConfirm={() => void runBusy(async () => {
                    const slot = `ssh_key:${sshHostId.trim() || "default"}`;
                    await desktopIpc.secretsDelete(slot);
                    setSshKeyWarning(null);
                    setNotice(t("studio.sshKeyDeleted"));
                  })}
                />
              )}
            </div>
            {sshKeyWarning && <div className="action-error" role="status">{sshKeyWarning}</div>}
            {sshProbe && (
              <div className="studio-stack" data-testid="ssh-probe-panel" aria-live="polite">
                <div className="d5-toolbar">
                  <strong>{sshProbe.reachable ? t("studio.sshReachable") : (sshProbe.probe_error ?? sshProbe.target)}</strong>
                  <span className="d5-badge">
                    {`${sshProbe.target}${sshProbe.gpu_name ? ` · ${sshProbe.gpu_name}` : ""}${
                      sshProbe.gpu_vram_gb > 0 ? ` (${sshProbe.gpu_vram_gb} GB)` : ""
                    }${sshProbe.disk_free_gb > 0 ? ` · ${sshProbe.disk_free_gb} GB` : ""}`}
                  </span>
                </div>
                {sshProbe.probe_error && <div className="action-error">{sshProbe.probe_error}</div>}
              </div>
            )}
          </div>
        )}

        <HuggingFaceHubSearchPullPanel
          ready={ready}
          onSelectBaseModel={(modelPath) => {
            setCustomModelSelected(true);
            setBaseModel(modelPath);
            pushToast({ kind: "info", title: t("studio.hf.baseModelSelected", { model: modelPath }) });
          }}
        />
      </ColabCell>
      )}

      {(activeCell === "all" || activeCell === "finetune") && (
      <ColabCell
        index={2}
        status={hasCompletedFinetune ? "done" : trainingDataReady ? "active" : "idle"}
        ariaLabelledBy="unsloth-ft-title"
        onRun={launchFinetune}
        onStop={activeFinetuneRun ? () => void cancelActiveRun(activeFinetuneRun.run_id) : undefined}
        running={Boolean(activeFinetuneRun)}
        runDisabled={launchDisabled}
        runLabel={`${t("studio.cellRun")}: ${t("studio.finetuneTitle")}`}
        stopLabel={t("studio.cellStop")}
        collapsed={collapsedCells.includes("finetune")}
        onToggleCollapse={() => toggleStudioCell("finetune")}
        collapseLabel={t("studio.cellCollapse")}
        expandLabel={t("studio.cellExpand")}
        collapsedTitle={t("studio.finetuneTitle")}
      >
        <div className="d5-toolbar">
          <div className="d5-inline-head">
            <h2 id="unsloth-ft-title">{t("studio.finetuneTitle")}</h2>
            <InfoPopover label={t("studio.infoPopoverLabel")} text={t("studio.finetuneSubtitle")} />
          </div>
          <div className="d5-actions">
            <button
              type="button"
              className="secondary-action"
              disabled={notebookExportDisabled}
              onClick={() => void handleExportNotebook()}
            >
              {t("studio.exportIpynb")}
            </button>
            <button
              type="button"
              className="secondary-action"
              aria-expanded={showFinetuneCode}
              onClick={() => setShowFinetuneCode((prev) => !prev)}
            >
              {showFinetuneCode ? t("studio.hideCode") : t("studio.showCode")}
            </button>
          </div>
        </div>
        <div className="studio-workflow-strip" data-testid="studio-workflow-strip" aria-label={t("studio.workflowTitle")}>
          <span className="studio-workflow-step">{t("studio.workflowStep1")}</span>
          <span className="studio-workflow-arrow" aria-hidden="true">→</span>
          <span className="studio-workflow-step">{t("studio.workflowStep2")}</span>
          <span className="studio-workflow-arrow" aria-hidden="true">→</span>
          <span className="studio-workflow-step is-active">{t("studio.workflowStep3")}</span>
          <span className="studio-workflow-arrow" aria-hidden="true">→</span>
          <span className="studio-workflow-step">{t("studio.workflowStep4")}</span>
          <InfoPopover label={t("studio.workflowTitle")} text={t("studio.workflowHint")} />
        </div>
        {showFinetuneCode && (
          <div className="colab-code-preview-box">
            <div className="colab-code-preview-bar">
              <span>{t("studio.configPreviewTitle")}</span>
              <div className="colab-console-actions">
                <button type="button" className="bottom-panel-btn" onClick={copyFinetunePreset}>
                  {t("studio.copyPreset")}
                </button>
                <button
                  type="button"
                  className="bottom-panel-btn"
                  onClick={() => {
                    setPresetJsonDraft(finetunePresetJson);
                    setPresetImportError(null);
                    setPresetImportOpen((prev) => !prev);
                  }}
                >
                  {t("studio.importPreset")}
                </button>
              </div>
            </div>
            <pre className="colab-code-preview">{finetunePresetJson}</pre>
            {presetImportOpen && (
              <div className="colab-preset-import">
                <textarea
                  rows={4}
                  value={presetJsonDraft}
                  onChange={(e) => setPresetJsonDraft(e.currentTarget.value)}
                  aria-label={t("studio.importPreset")}
                />
                {presetImportError && <div className="action-error" role="alert">{presetImportError}</div>}
                <div className="d5-actions">
                  <button type="button" className="primary-action" disabled={busy} onClick={applyFinetunePreset}>
                    {t("studio.applyPreset")}
                  </button>
                </div>
              </div>
            )}
          </div>
        )}
        {!usesPreferencePairs && overview?.datasets.length === 0 && (
          <div className="studio-empty-guide" role="status">
            <strong>{t("studio.noDatasetTitle")}</strong>
            <p>{t("studio.noDatasetBody")}</p>
            <a className="secondary-action" href="#/sources">{t("studio.goToImport")}</a>
          </div>
        )}
        <div className="studio-form-grid" role="group" aria-label={t("studio.pro.basic")}>
          {!usesPreferencePairs && <label className="studio-field">
            <span>{t("studio.dataset")}</span>
            <select
              value={manifestId}
              onChange={(e) => setManifestId(e.currentTarget.value)}
              disabled={busy}
            >
              <option value="">{t("studio.chooseDataset")}</option>
              {(overview?.datasets ?? []).map((ds) => (
                <option key={ds.manifestArtifactId} value={ds.manifestArtifactId}>
                  {ds.displayName ?? ds.datasetId ?? ds.manifestArtifactId} ({ds.counts?.accepted ?? 0})
                </option>
              ))}
            </select>
          </label>}
          <label className="studio-field">
            <span>{t("studio.baseModel")}</span>
            <select
              value={customModelSelected ? "__custom__" : baseModel}
              onChange={(e) => {
                const chosen = e.currentTarget.value;
                if (chosen === "__custom__") {
                  setCustomModelSelected(true);
                } else {
                  setCustomModelSelected(false);
                  setBaseModel(chosen);
                }
              }}
              disabled={busy}
            >
              {MODEL_PRESETS.map((preset) => (
                <option key={preset.id} value={preset.id}>{t(preset.labelKey)}</option>
              ))}
              <option value="__custom__">{t("studio.modelPresetCustom")}</option>
            </select>
          </label>
          {customModelSelected && (
            <label className="studio-field">
              <span>{t("studio.baseModel")}</span>
              <input
                type="text"
                value={baseModel}
                onChange={(e) => setBaseModel(e.currentTarget.value)}
                disabled={busy}
              />
            </label>
          )}
          <label className="studio-field">
            <span>{t("studio.trainingObjective")}</span>
            <select
              value={effectiveTrainingObjective}
              onChange={(e) => setTrainingObjective(e.currentTarget.value as StudioTrainingObjective)}
              disabled={busy || seq2seq}
            >
              <option value="sft">SFT</option>
              <option value="dpo" disabled={mlxTraining}>DPO</option>
              <option value="orpo" disabled={mlxTraining}>ORPO</option>
            </select>
            {seq2seq && <small className="d5-subcopy">{t("studio.seq2seqSftOnly")}</small>}
          </label>
          {isPreferenceTraining && (
            <>
              <div className="studio-field">
                <label className="studio-field">
                  <span>{t("studio.preferenceBeta")}</span>
                  <input type="number" min={0.01} max={5} step="any" value={beta}
                    onChange={(e) => setBeta(e.currentTarget.value)} disabled={busy}
                    aria-invalid={!validBeta} aria-describedby={betaHintId} />
                </label>
                <small id={betaHintId} className="d5-subcopy" hidden={validBeta}>{t("studio.preferenceBetaRange")}</small>
              </div>
              <label className="studio-field">
                <span>{t("studio.preferenceSource")}</span>
                <select value={preferenceSource} disabled={busy}
                  onChange={(e) => setPreferenceSource(e.currentTarget.value as StudioPreferenceSource)}>
                  <option value="pairs">{t("studio.preferencePairs")}</option>
                  <option value="dataset">{t("studio.preferenceDataset")}</option>
                </select>
              </label>
              <label className="studio-field">
                <span>{t("studio.pairTraitFilter")}</span>
                <input value={pairTraitFilter} maxLength={128} disabled={busy}
                  onChange={(e) => setPairTraitFilter(e.currentTarget.value)} />
              </label>
            </>
          )}
          <label className="studio-field">
            <span>{t("studio.epochs")}</span>
            <input type="number" min={1} max={20} step={1} value={epochs}
              onChange={(e) => setEpochs(e.currentTarget.value)} disabled={busy} aria-invalid={!validEpochs} />
          </label>
        </div>
        {mlxTraining && <p className="d5-subcopy" role={unsupportedMlxTraining ? "alert" : undefined}>{t("studio.mlxTrainingLimits")}</p>}
        {(!validEpochs || !validLoraRank) && <p className="d5-subcopy" role="alert">{t("studio.trainingIntegerInputs")}</p>}
        {usesPreferencePairs && (
          <>
            {!trainingDataReady && <p className="d5-subcopy">{t("studio.preferencePairsMissing")}</p>}
            <div className="d5-actions">
              <button type="button" className="secondary-action" disabled={busy} onClick={exportPreferencePairs}>
                {t("studio.preferenceExport")}
              </button>
            </div>
            {qaResult && (
              <div className="studio-path" role="status">
                <span className="d5-badge">{t("studio.preferenceQaSummary", { valid: qaResult.valid_count, dropped: qaResult.dropped_count })}</span>
                <div>SHA-256 <code>{qaResult.sha256}</code></div>
                <div><code>{qaResult.path}</code></div>
                {qaWarnings.map(([key, count]) => count > 0 &&
                  <div className="d5-subcopy" key={key}>{t(key, { count })}</div>)}
                {qaResult.valid_count === 0 && <div className="d5-subcopy">{t("studio.preferenceQaEmpty")}</div>}
              </div>
            )}
          </>
        )}
        <details className="d5-advanced">
          <summary>{t("studio.advancedOptions")}</summary>
          <div className="studio-form-grid studio-advanced-grid">
            <label className="studio-field">
              <span>{t("studio.resumeFromCheckpoint")}</span>
              <input value={resumeFromCheckpoint} maxLength={1024} disabled={busy || (mlxTraining && !resumeFromCheckpoint)}
                onChange={(e) => setResumeFromCheckpoint(e.currentTarget.value)} />
            </label>
            <label className="studio-field">
              <span>{t("studio.loraRank")}</span>
              <select value={loraR} onChange={(e) => setLoraR(e.currentTarget.value)} disabled={busy}>
                {!LORA_RANKS.includes(loraR) && <option value={loraR}>{loraR ? `r=${loraR}` : "—"}</option>}
                {LORA_RANKS.map((r) => <option key={r} value={r}>r={r}</option>)}
              </select>
            </label>
            <label className="studio-field">
              <span>{t("studio.learningRate")}</span>
              <input type="text" value={learningRate} onChange={(e) => setLearningRate(e.currentTarget.value)} disabled={busy} />
            </label>
            <label className="studio-field">
              <span>{t("studio.lisaLayers")}</span>
              <select value={lisaLayers} onChange={(e) => setLisaLayers(e.currentTarget.value)} disabled={busy}>
                {["0", "1", "2", "4", "8", "16"].map((k) => (
                  <option key={k} value={k}>
                    {k === "0" ? t("studio.noneOption") : `${k} layers`}
                  </option>
                ))}
              </select>
              <small className="d5-subcopy">{t("studio.lisaLayersHint")}</small>
            </label>
            <label className="studio-field">
              <span>{t("studio.vaccineVector")}</span>
              <select value={vaccineVectorId} onChange={(e) => setVaccineVectorId(e.currentTarget.value)} disabled={busy}>
                <option value="">{t("studio.noneOption")}</option>
                {(overview?.vectors ?? []).map((v) => (
                  <option key={v.vector_id} value={v.vector_id}>{v.trait} ({v.vector_id})</option>
                ))}
              </select>
            </label>
          </div>
        </details>
        <div className="d5-actions">
          <button type="button" className="secondary-action" aria-expanded={proOpen} aria-controls={proPanelId}
            onClick={() => setProOpen(!proOpen)}>
            {t("studio.pro.advanced")}
          </button>
        </div>
        <section id={proPanelId} hidden={!proOpen}>
          {proOpen && <div className="studio-stack">
            <div className="studio-form-grid studio-advanced-grid">
              {(Object.keys(PRO_SELECT_FIELDS) as Array<keyof typeof PRO_SELECT_FIELDS>).map((key) => (
                <label className="studio-field" key={key}>
                  <span>{t(`studio.pro.${key}`)}</span>
                  <select value={proOverrides[key] ?? ""} disabled={busy || workingOnPreset}
                    onChange={(e) => setProValue(key, (e.currentTarget.value || undefined) as ProTrainingConfig[typeof key])}>
                    <option value="">{t("studio.pro.runtimeDefault")}</option>
                    {PRO_SELECT_FIELDS[key].map((choice) => <option key={choice} value={choice}>{choice}</option>)}
                  </select>
                </label>
              ))}
              {PRO_NUMBER_FIELDS.map(({ key, ...bounds }) => (
                <label className="studio-field" key={key}>
                  <span>{t(`studio.pro.${key}`)}</span>
                  <input type="number" {...bounds} value={proOverrides[key] ?? ""} disabled={busy || workingOnPreset}
                    placeholder={t("studio.pro.runtimeDefault")}
                    onChange={(e) => setProValue(key, e.currentTarget.value ? e.currentTarget.valueAsNumber : undefined)} />
                </label>
              ))}
              <label className="studio-field">
                <span>{t("studio.pro.target_modules")}</span>
                <input value={targetModules} disabled={busy || workingOnPreset} placeholder="q_proj, v_proj"
                  onChange={(e) => changeTargetModules(e.currentTarget.value)} />
                <small className="d5-subcopy">{t("studio.pro.targetModulesHint", { presets: TARGET_MODULE_PRESETS.join(", ") })}</small>
              </label>
              <label className="studio-field">
                <span>{t("studio.pro.packing")}</span>
                <select value={proOverrides.packing === undefined ? "" : String(proOverrides.packing)} disabled={busy || workingOnPreset}
                  onChange={(e) => setProValue("packing", e.currentTarget.value ? e.currentTarget.value === "true" : undefined)}>
                  <option value="">{t("studio.pro.runtimeDefault")}</option>
                  <option value="true">{t("studio.pro.enabled")}</option>
                  <option value="false">{t("studio.pro.disabled")}</option>
                </select>
              </label>
            </div>
            <div className="studio-stack" role="group" aria-labelledby={vramEstimatorId}>
              <strong id={vramEstimatorId}>{t("studio.pro.vramEstimator")}</strong>
              <div className="studio-form-grid">
                <label className="studio-field">
                  <span>{t("studio.pro.estimatorContextLength")}</span>
                  <input type="number" min={1} step={1} value={estimatorContextLength}
                    onChange={(e) => setEstimatorContextLength(e.currentTarget.value)} />
                </label>
                <label className="studio-field">
                  <span>{t("studio.pro.availableVram")}</span>
                  <input type="number" min={0} step="any" value={availableVram} onChange={(e) => setAvailableVram(e.currentTarget.value)} />
                </label>
              </div>
              <div className="d5-actions">
                <button type="button" className="secondary-action" disabled={!canEstimate || estimatingVram}
                  onClick={() => void estimateVram()}>
                  {estimatingVram ? t("common.loading") : t("studio.pro.estimateVram")}
                </button>
                <span className="d5-badge" role="status">
                  {t("studio.pro.vramStatus", { status: t(`studio.pro.vram.${estimate?.status ?? "unknown"}`) })}
                  {estimate?.min_gb != null && estimate.max_gb != null && ` · ${estimate.min_gb}–${estimate.max_gb} GiB`}
                </span>
              </div>
              <small className="d5-subcopy">{t("studio.pro.vramHint")}</small>
            </div>
            <div className="d5-actions">
              <button type="button" className="secondary-action" disabled={busy || workingOnPreset}
                onClick={() => void exportProTrainingPreset()}>{t("studio.pro.exportPreset")}</button>
              <button type="button" className="secondary-action" disabled={busy || workingOnPreset}
                aria-expanded={proPresetDraft !== null}
                onClick={() => { setProPresetDraft((draft) => draft === null ? "" : null); setProPresetError(null); }}>
                {t("studio.pro.importPreset")}
              </button>
            </div>
            {proPresetError && <div className="action-error" role="alert">{proPresetError}</div>}
            {proPresetDraft !== null && (
              <div className="colab-preset-import">
                <textarea rows={5} aria-label={t("studio.pro.presetJson")} value={proPresetDraft}
                  disabled={busy || workingOnPreset} onChange={(e) => setProPresetDraft(e.currentTarget.value)} />
                <div className="d5-actions">
                  <button type="button" className="primary-action" disabled={busy || workingOnPreset || !proPresetDraft.trim()}
                    onClick={() => void importProTrainingPreset()}>{t("studio.applyPreset")}</button>
                </div>
              </div>
            )}
          </div>}
        </section>
        <div className="d5-actions">
          <button
            type="button"
            className="primary-action"
            disabled={launchDisabled}
            onClick={launchFinetune}
          >
            {t("studio.launchFinetune")}
          </button>
          {((overview?.vectors.length ?? 0) > 0 || hasCompletedFinetune) && (
            <a className="secondary-action" href="#/eval">{t("studio.openEvalLab")}</a>
          )}
        </div>
        <div className="d5-actions">
          <button type="button" className="secondary-action" aria-expanded={whisperOpen} aria-controls={whisperPanelId}
            onClick={() => setWhisperOpen(!whisperOpen)}>
            {t("studio.whisper.title")}
          </button>
          <span className="d5-badge">{t("studio.whisper.cudaPreview")}</span>
        </div>
        <section id={whisperPanelId} hidden={!whisperOpen}>
          {whisperOpen && <div className="studio-stack">
            <p className="d5-subcopy">{t("studio.whisper.hint")}</p>
            {mlxTraining && <p className="action-error" role="alert">{t("studio.whisper.mlxUnsupported")}</p>}
            <div className="studio-form-grid">
              <label className="studio-field">
                <span>{t("studio.whisper.bundleId")}</span>
                <input value={whisperBundle} maxLength={256} disabled={busy}
                  onChange={(e) => setWhisperBundle(e.currentTarget.value)} />
              </label>
              <label className="studio-field">
                <span>{t("studio.whisper.baseModel")}</span>
                <input value={whisperModel} maxLength={256} disabled={busy}
                  onChange={(e) => setWhisperModel(e.currentTarget.value)} />
              </label>
              <label className="studio-field">
                <span>{t("studio.whisper.language")}</span>
                <input value={whisperLanguage} maxLength={64} placeholder="vi" disabled={busy}
                  onChange={(e) => setWhisperLanguage(e.currentTarget.value)} />
              </label>
              <label className="studio-field">
                <span>{t("studio.whisper.task")}</span>
                <select value={whisperTask} disabled={busy}
                  onChange={(e) => setWhisperTask(e.currentTarget.value === "translate" ? "translate" : "transcribe")}>
                  <option value="transcribe">{t("studio.whisper.transcribe")}</option>
                  <option value="translate">{t("studio.whisper.translate")}</option>
                </select>
              </label>
              <label className="studio-field">
                <span>{t("studio.whisper.maxDuration")}</span>
                <input type="number" min={1} step={1} value={whisperDuration} disabled={busy}
                  onChange={(e) => setWhisperDuration(e.currentTarget.value)} />
              </label>
            </div>
            <div className="d5-actions">
              <button type="button" className="primary-action" disabled={whisperLaunchDisabled}
                onClick={launchWhisper}>{t("studio.whisper.launch")}</button>
            </div>
          </div>}
        </section>
      </ColabCell>
      )}

      {(activeCell === "all" || activeCell === "steering") && (
      <ColabCell
        index={3}
        status={(overview?.vectors.length ?? 0) > 0 ? "done" : pairs.length > 0 ? "active" : "idle"}
        ariaLabelledBy="steering-extract-title"
        onRun={extractSteeringVector}
        runDisabled={busy || !gpuPowerOn || pairs.length === 0 || !traitName.trim()}
        runLabel={`${t("studio.cellRun")}: ${t("studio.steeringTitle")}`}
        collapsed={collapsedCells.includes("steering")}
        onToggleCollapse={() => toggleStudioCell("steering")}
        collapseLabel={t("studio.cellCollapse")}
        expandLabel={t("studio.cellExpand")}
        collapsedTitle={t("studio.steeringTitle")}
      >
        <details className="d5-advanced studio-optional-panel" open={pairs.length > 0}>
          <summary>{t("studio.optionalSteeringSummary")}</summary>
        <div className="d5-toolbar">
          <div>
            <h2 id="steering-extract-title">{t("studio.steeringTitle")}</h2>
            <p className="d5-subcopy">{t("studio.steeringSubtitle")}</p>
          </div>
          <span className="d5-badge">{t("studio.pairsCount", { count: pairs.length })}</span>
        </div>
        <div className="studio-form-grid">
          <label className="studio-field">
            <span>{t("studio.trait")}</span>
            <input type="text" value={traitName} onChange={(e) => setTraitName(e.currentTarget.value)} disabled={busy} />
          </label>
          <label className="studio-field">
            <span>{t("studio.layerDepth", { value: layerFraction })}</span>
            <input
              type="range"
              min="0.2"
              max="0.9"
              step="0.05"
              value={layerFraction}
              onChange={(e) => setLayerFraction(e.currentTarget.value)}
              disabled={busy}
            />
          </label>
        </div>

        <div className="studio-form-grid">
          <label className="studio-field studio-span-full">
            <span>{t("studio.prompt")}</span>
            <input type="text" value={pairPrompt} onChange={(e) => setPairPrompt(e.currentTarget.value)} disabled={busy} />
          </label>
          <label className="studio-field">
            <span>{t("studio.positiveResponse")}</span>
            <textarea rows={3} value={positiveResp} onChange={(e) => setPositiveResp(e.currentTarget.value)} disabled={busy} />
          </label>
          <label className="studio-field">
            <span>{t("studio.negativeResponse")}</span>
            <textarea rows={3} value={negativeResp} onChange={(e) => setNegativeResp(e.currentTarget.value)} disabled={busy} />
          </label>
        </div>

        <div className="d5-actions">
          <button
            type="button"
            className="secondary-action"
            disabled={busy || !traitName.trim() || !pairPrompt.trim() || !positiveResp.trim() || !negativeResp.trim()}
            onClick={() => void runBusy(async () => {
              await desktopIpc.studioPairsAdd(traitName.trim(), pairPrompt.trim(), positiveResp.trim(), negativeResp.trim());
              setPairPrompt("");
              setPositiveResp("");
              setNegativeResp("");
              setNotice(t("studio.pairAdded"));
            }, true)}
          >
            {t("studio.addPair")}
          </button>
          <button
            type="button"
            className="secondary-action"
            disabled={busy || !manifestId || !traitName.trim()}
            onClick={() => void runBusy(async () => {
              const res = await desktopIpc.studioPairsFromDataset(manifestId, traitName.trim());
              setNotice(t("studio.pairsImported", { count: res.imported_count }));
            }, true)}
          >
            {t("studio.importPairs")}
          </button>
          <button
            type="button"
            className="primary-action"
            disabled={busy || !gpuPowerOn || pairs.length === 0 || !traitName.trim()}
            onClick={extractSteeringVector}
          >
            {t("studio.extractVector")}
          </button>
        </div>

        {pairs.length > 0 && (
          <ul className="studio-pair-list">
            {pairs.slice(0, 8).map((pair) => (
              <li key={pair.pair_id} className="studio-pair-item">
                <div>
                  <strong>[{pair.trait}]</strong> {pair.prompt}
                  <div className="studio-pair-diff">
                    <span>+ {pair.positive_response}</span>
                    <span>− {pair.negative_response}</span>
                  </div>
                </div>
                <ConfirmActionButton
                  identity={JSON.stringify(pair)}
                  label={t("studio.delete")}
                  description={t("studio.confirmPairDelete", { target: pair.pair_id })}
                  className="text-action danger-action"
                  disabled={busy}
                  onConfirm={() => void runBusy(async () => {
                    await desktopIpc.studioPairsDelete(pair.pair_id);
                  }, true)}
                />
              </li>
            ))}
          </ul>
        )}
        </details>
      </ColabCell>
      )}

      {hasRuns && (activeCell === "all" || activeCell === "runs") && (
        <ColabCell
          index={4}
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
            <h2 id="studio-runs-title">{t("studio.recentRuns")}</h2>
            <div className="welcome-actions-row">
              {hasActiveRun && <span className="d5-badge">{t("studio.activeRunPolling")}</span>}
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
          <ul className="studio-run-list">
            {overview!.runs.slice(0, 8).map((run) => {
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
                        {run.kind === "finetune" && (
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
          <RunComparePanel runs={overview!.runs} />
        </ColabCell>
      )}
    </div>
  );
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
  const { t } = useI18n();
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
  const [confirmedStreamTarget, setConfirmedStreamTarget] = useState<string | null>(null);
  const streamTarget = JSON.stringify([streamSourcePath.trim(), streamMode, streamVectorId, streamAlpha, streamLayerScale, streamLayersText, streamSubmodules, streamOutputName.trim()]);
  const streamConfirmed = confirmedStreamTarget === streamTarget;
  useEffect(() => { setConfirmedStreamTarget(null); }, [streamTarget, ready]);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activeCell, setActiveCell] = useState<EvalCellTab>(() => {
    if (readQueryParamFromHash("vector") && !readQueryParamFromHash("run")) return "steering";
    return initialDraft.activeCell ?? "adapters";
  });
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

  const refreshSequence = useRef(0);
  const refreshEvalOverview = useCallback(async (preserveError = false) => {
    if (!mounted.current) return;
    const sequence = ++refreshSequence.current;
    const isCurrent = () => mounted.current && sequence === refreshSequence.current;
    try {
      const ov = await desktopIpc.studioOverview();
      if (!isCurrent()) return;
      setVectors(ov.vectors);
      setStudioRuns(ov.runs);
      const ftRuns = ov.runs.filter((run) => run.kind === "finetune");
      setFinetuneRuns(ftRuns);
      setExecutionMode(ov.colab.execution_mode);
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
      const selectable = ftRuns.filter((run) => Boolean(run.artifacts.adapter_zip_path));
      const hashRun = readQueryParamFromHash("run");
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
    return () => { refreshSequence.current += 1; };
  }, [ready, refreshEvalOverview]);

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
      const hashRun = readQueryParamFromHash("run");
      if (hashRun) {
        setSelectedRunId(hashRun);
        setExportRunId(hashRun);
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
  }, []);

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
  const selectableAdapters = useMemo(() => finetuneRuns.filter((run) => Boolean(run.artifacts.adapter_zip_path)), [finetuneRuns]);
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
    { id: "adapters", label: t("eval.cellAdapters") },
    { id: "surgery", label: t("eval.cellSurgery") },
    { id: "steering", label: t("eval.cellSteering") },
    { id: "export", label: t("eval.cellExport") },
    { id: "rubrics", label: t("eval.cellRubrics"), labelId: rubricsTabId },
    { id: "all", label: t("studio.cellAll") },
  ];
  const evalCellIds = ["adapters", "surgery", "steering", "export", "rubrics"];
  const allEvalCollapsed = evalCellIds.every((id) => collapsedCells.includes(id));

  function toggleEvalCell(id: string) {
    setCollapsedCells((prev) => (prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]));
  }

  function toggleCollapseAllEval() {
    setCollapsedCells(allEvalCollapsed ? [] : evalCellIds);
  }

  function clearEvalOutputs() {
    setClearNonce((nonce) => nonce + 1);
    setAdapterComparison(null);
    setComparison(null);
    setStreamResult(null);
    setExportResult(null);
    setErrorMsg(null);
  }

  return (
    <div className="studio-stack">
      <NotebookToolbar
        tabs={evalTabs}
        active={activeCell}
        onSelect={setActiveCell}
        ariaLabel={t("eval.cellsAria")}
        runtimeBadge={`${downloadedAdapters.length} adapters · ${vectors.length} vectors`}
        allCollapsed={allEvalCollapsed}
        onToggleCollapseAll={toggleCollapseAllEval}
        collapseAllLabel={t("studio.collapseAll")}
        expandAllLabel={t("studio.expandAll")}
        onClearOutputs={clearEvalOutputs}
        clearOutputsLabel={t("studio.clearOutputs")}
      />
      {errorMsg && <div className="action-error" role="alert">{errorMsg}</div>}
      {(activeCell === "all" || activeCell === "adapters") && (
      <>
      <ColabCell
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
        <h2 id="eval-adapters-title">{t("eval.adaptersTitle")}</h2>
        {downloadedAdapters.length === 0 ? (
          <p className="d5-subcopy">{t("eval.adaptersEmpty")}</p>
        ) : (
          <>
            <ul className="studio-run-list">
              {downloadedAdapters.map((run) => (
                <li key={run.run_id} className="studio-run-item">
                  <div className="studio-run-meta">
                    <div>
                      <code>{run.run_id}</code> · <strong>{run.base_model}</strong> · <span>{formatRunStatus(run.status, t)}</span>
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
                <div className="studio-form-grid">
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
                <label className="studio-field studio-span-full">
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
      </ColabCell>
      <WeightInspectorSection
        runs={finetuneRuns}
        selectedAdapterRunId={selectedRunId}
        droppedWeightPath={droppedWeightPath}
        onOverviewChanged={refreshEvalOverview}
        onAdapterEdited={setSelectedRunId}
        busy={busy}
      />
      </>
      )}
      {(activeCell === "all" || activeCell === "surgery") && (
      <ColabCell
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
        <div className="d5-toolbar">
          <div className="d5-inline-head">
            <h2 id="stream-surgery-title">{t("eval.streamSurgeryTitle")}</h2>
            <InfoPopover label={t("studio.infoPopoverLabel")} text={t("eval.streamSurgerySubtitle")} />
          </div>
          <span className="d5-badge">{t("studio.localReadySurgery")}</span>
        </div>
        <p className="d5-subcopy studio-boundary-note" data-testid="eval-surgery-boundary-note">
          {t("eval.surgeryBoundaryNote")}
        </p>
        <div className="studio-form-grid">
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
        <div className="wvi-submodules-block">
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
      </ColabCell>
      )}
      {(activeCell === "all" || activeCell === "steering") && (
      <>
      <ColabCell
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
        <h2 id="eval-controls-title">{t("eval.controlsTitle")}</h2>
        <div className="studio-form-grid">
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
        <label className="studio-field studio-span-full">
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
      </ColabCell>
      <VectorInspectorSection
        selectedVectorId={selectedVectorId}
        onOverviewChanged={refreshEvalOverview}
        onVectorCreated={setSelectedVectorId}
        busy={busy}
      />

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
      <ColabCell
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
      >
        <div className="d5-toolbar">
          <div className="d5-inline-head">
            <h2 id="eval-export-title">{t("eval.exportTitle")}</h2>
            <InfoPopover label={t("studio.infoPopoverLabel")} text={t("eval.exportSubtitle")} />
          </div>
        </div>
        <div className="studio-form-grid">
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

        <HuggingFaceHubPushPanel ready={ready} runs={studioRuns} vectors={vectors} />
      </ColabCell>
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
          <EvalLabV4Panel runs={studioRuns} busy={busy} clearNonce={clearNonce} evalHistoryNonce={evalHistoryNonce} />
        </ColabCell>
      </div>}
    </div>
  );
}
