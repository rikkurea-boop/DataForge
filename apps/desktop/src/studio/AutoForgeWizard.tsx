import { useEffect, useId, useMemo, useState, type CSSProperties, type ReactNode } from "react";
import { desktopIpc, type ProTrainingConfig, type StudioExecutionMode, type StudioTrainingObjective, type TrainingTargetFamily, type VramEstimateResult } from "../desktopIpc";
import {
  AUTOFORGE_EXPORT_FORMATS,
  HF_TASK_GROUPS,
  HF_TASKS,
  isExportFormatAllowed,
  type AutoForgeExportFormatId,
} from "./hfTasks";
import {
  formatAutoForgeCopy,
  getAutoForgeCopy,
  type AutoForgeLanguage,
  type AutoForgeStageId,
  type AutoForgeStageStatus,
  type AutoForgeStopReasonId,
} from "./autoForgeCopy";

/** Five interactive pipeline stages shown in AutoForge UI. `hardware_preflight` merges hardware check + GPU release; `gated_swap` stays in backend `model_swap.py` for explicit manual swaps. */
export const AUTOFORGE_STAGES: readonly AutoForgeStageId[] = [
  "dataset_audit",
  "hardware_preflight",
  "train",
  "export_gguf",
  "forge_impact_eval",
] as const;

const PRO_CONFIG_EXHAUSTIVENESS: Record<keyof ProTrainingConfig, true> = {
  lora_alpha: true,
  lora_dropout: true,
  target_modules: true,
  gradient_accumulation_steps: true,
  lr_scheduler_type: true,
  warmup_ratio: true,
  weight_decay: true,
  max_grad_norm: true,
  seed: true,
  optim: true,
  quantization_mode: true,
  gradient_checkpointing: true,
  neftune_noise_alpha: true,
  packing: true,
  eval_split_ratio: true,
  eval_steps: true,
  early_stopping_patience: true,
  load_best_model_at_end: true,
};

/** All 18 Pro hyperparameters mapped directly to `ProTrainingConfig`. */
export const AUTOFORGE_PRO_PARAM_KEYS = Object.keys(PRO_CONFIG_EXHAUSTIVENESS) as (keyof ProTrainingConfig)[];

const OPTIM_OPTIONS: readonly NonNullable<ProTrainingConfig["optim"]>[] = [
  "adamw_8bit",
  "paged_adamw_8bit",
  "adamw_torch",
  "adamw_torch_fused",
  "adafactor",
  "sgd",
];

const SCHEDULER_OPTIONS: readonly NonNullable<ProTrainingConfig["lr_scheduler_type"]>[] = [
  "linear",
  "cosine",
  "cosine_with_restarts",
  "polynomial",
  "constant",
  "constant_with_warmup",
];

const QUANT_OPTIONS: readonly NonNullable<ProTrainingConfig["quantization_mode"]>[] = ["none", "4bit", "8bit"];
const CHECKPOINTING_OPTIONS: readonly NonNullable<ProTrainingConfig["gradient_checkpointing"]>[] = [
  "off",
  "standard",
  "unsloth",
];

export interface AutoForgeStageState {
  status: AutoForgeStageStatus;
  reason?: string | null;
}

export interface AutoForgeImpactState {
  status: "PASS" | "FAIL" | "INCONCLUSIVE" | "UNVERIFIED";
  evidenceVerified: boolean;
  candidateSha256?: string | null;
  activeSha256?: string | null;
  previousSha256?: string | null;
}

export interface AutoForgeWizardProps {
  language: AutoForgeLanguage;
  projectId?: string | null;
  projectName?: string | null;
  datasetLabel?: string | null;
  trainingDataReady: boolean;
  baseModel: string;
  objective: StudioTrainingObjective;
  executionMode: StudioExecutionMode;
  gpuPowerOn: boolean;
  busy?: boolean;
  running?: boolean;
  invalidInputs?: boolean;
  unsupportedMlxOptions?: boolean;
  vramEstimate?: VramEstimateResult;
  budget?: { maxRuns: number; maxWallTimeS: number };
  proOverrides: ProTrainingConfig;
  onChangeProParam: <K extends keyof ProTrainingConfig>(key: K, value: ProTrainingConfig[K]) => void;
  onResetProOverrides?: () => void;
  stageStates?: Partial<Record<AutoForgeStageId, AutoForgeStageState>>;
  stopReason?: AutoForgeStopReasonId | string | null;
  impactState?: AutoForgeImpactState | null;
  onRunAutoForge?: () => void | Promise<void>;
  onCancelAutoForge?: () => void;
  onOpenForgeImpact?: () => void;
  simpleMode?: boolean;
  activeStage?: AutoForgeStageId | null;
  onSelectStage?: (stage: AutoForgeStageId | null) => void;
  renderStagePanel?: (stage: AutoForgeStageId) => ReactNode;
  targetFamily?: TrainingTargetFamily;
  onChangeTargetFamily?: (family: TrainingTargetFamily) => void;
  exportFormat?: AutoForgeExportFormatId;
  onChangeExportFormat?: (format: AutoForgeExportFormatId) => void;
  servingActive?: boolean;
  sameGpu?: boolean;
  releasingGpu?: boolean;
  onReleaseGpu?: () => void | Promise<void>;
  executionOutcome?: "plan_only" | "dry_run" | "candidate_only" | "promoted" | "blocked" | null;
}

/** Pure fail-closed preflight check deriving the first blocking stop reason. */
export function deriveAutoForgeStopReason(input: {
  projectId?: string | null;
  trainingDataReady: boolean;
  baseModel: string;
  gpuPowerOn: boolean;
  invalidInputs?: boolean;
  unsupportedMlxOptions?: boolean;
  vramEstimate?: VramEstimateResult;
  explicitStopReason?: string | null;
}): string | null {
  if (input.explicitStopReason) return input.explicitStopReason;
  if (!input.projectId?.trim()) return "missing_project_selection";
  if (!input.trainingDataReady) return "missing_dataset";
  if (!input.baseModel.trim()) return "missing_base_model";
  if (input.unsupportedMlxOptions) return "mlx_unsupported_options";
  if (input.invalidInputs) return "invalid_training_inputs";
  if (!input.gpuPowerOn) return "gpu_power_off";
  if (input.vramEstimate?.status === "exceeds") return "vram_exceeds_budget";
  return null;
}

function buildDefaultStages(
  previewed: boolean,
  blockingReason: string | null,
  running: boolean,
  launched: boolean,
): Record<AutoForgeStageId, AutoForgeStageState> {
  const base: Record<AutoForgeStageId, AutoForgeStageState> = {
    dataset_audit: { status: "pending" },
    hardware_preflight: { status: "pending" },
    train: { status: "pending" },
    export_gguf: { status: "unverified" },
    forge_impact_eval: { status: "unverified" },
  };

  if (running) {
    base.dataset_audit = { status: "planned" };
    base.hardware_preflight = { status: "planned" };
    base.train = { status: "running" };
    return base;
  }

  if (launched) {
    base.dataset_audit = { status: "planned" };
    base.hardware_preflight = { status: "planned" };
    base.train = { status: "pending" };
    return base;
  }

  if (!previewed) return base;

  if (blockingReason === "missing_project_selection" || blockingReason === "missing_dataset" || blockingReason === "missing_base_model" || blockingReason === "split_leakage_detected" || blockingReason === "invalid_split") {
    base.dataset_audit = { status: "blocked", reason: blockingReason };
    return base;
  }

  base.dataset_audit = { status: "planned" };

  if (blockingReason === "vram_exceeds_budget" || blockingReason === "hardware_insufficient" || blockingReason === "gpu_power_off" || blockingReason === "invalid_training_inputs" || blockingReason === "mlx_unsupported_options") {
    base.hardware_preflight = { status: "blocked", reason: blockingReason };
    return base;
  }

  base.hardware_preflight = { status: "planned" };
  base.train = { status: "planned" };
  return base;
}

function statusPalette(status: AutoForgeStageStatus): { border: string; color: string; bg: string } {
  switch (status) {
    case "passed":
      return { border: "rgba(34, 197, 94, 0.45)", color: "var(--success-strong, #1a6e34)", bg: "rgba(34, 197, 94, 0.1)" };
    case "running":
    case "planned":
      return { border: "var(--accent-border, rgba(15, 94, 168, 0.35))", color: "var(--accent-strong, #0b4a85)", bg: "var(--accent-soft, rgba(15, 94, 168, 0.1))" };
    case "blocked":
    case "failed":
    case "stopped":
      return { border: "rgba(220, 38, 38, 0.45)", color: "var(--danger-strong, #b3261e)", bg: "rgba(239, 68, 68, 0.1)" };
    case "unverified":
      return { border: "rgba(180, 120, 20, 0.42)", color: "var(--warning-strong, #8c5200)", bg: "var(--colab-amber-soft, rgba(140, 82, 0, 0.1))" };
    default:
      return { border: "rgba(148, 163, 184, 0.35)", color: "inherit", bg: "rgba(148, 163, 184, 0.08)" };
  }
}

const wrapBox: CSSProperties = {
  boxSizing: "border-box",
  maxWidth: "100%",
  minWidth: 0,
  overflowWrap: "anywhere",
};

const cardStyle: CSSProperties = {
  ...wrapBox,
  display: "flex",
  flexDirection: "column",
  gap: "14px",
};

const rowWrap: CSSProperties = {
  ...wrapBox,
  display: "flex",
  flexWrap: "wrap",
  alignItems: "center",
  justifyContent: "space-between",
  gap: "8px",
};

const buttonGroupStyle: CSSProperties = {
  ...wrapBox,
  display: "flex",
  flexWrap: "wrap",
  alignItems: "center",
  gap: "8px",
};

const gridStyle: CSSProperties = {
  ...wrapBox,
  display: "grid",
  gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 175px), 1fr))",
  gap: "10px",
  alignItems: "end",
};

const wrapButtonStyle: CSSProperties = {
  maxWidth: "100%",
  whiteSpace: "normal",
  textAlign: "center",
};

export function AutoForgeWizard({
  language,
  projectId,
  projectName,
  datasetLabel,
  trainingDataReady,
  baseModel,
  objective,
  executionMode,
  gpuPowerOn,
  busy = false,
  running = false,
  invalidInputs = false,
  unsupportedMlxOptions = false,
  vramEstimate,
  budget = { maxRuns: 3, maxWallTimeS: 7200 },
  proOverrides,
  onChangeProParam,
  onResetProOverrides,
  stageStates,
  stopReason,
  onRunAutoForge,
  onCancelAutoForge,
  simpleMode: _simpleMode = false,
  activeStage,
  onSelectStage,
  renderStagePanel,
  targetFamily,
  onChangeTargetFamily,
  exportFormat,
  onChangeExportFormat,
  servingActive = false,
  sameGpu = false,
  releasingGpu = false,
  onReleaseGpu,
  executionOutcome = null,
}: AutoForgeWizardProps) {
  const [taskQuery, setTaskQuery] = useState("");
  const [openPicker, setOpenPicker] = useState<"goal" | "export" | null>(null);
  const [selectedTaskId, setSelectedTaskId] = useState<string>(() => {
    if (targetFamily === "vlm") return "image-text-to-text";
    if (targetFamily === "whisper") return "automatic-speech-recognition";
    if (targetFamily === "text_seq2seq") return "translation";
    return "text-generation";
  });
  const [localExportFormat, setLocalExportFormat] = useState<AutoForgeExportFormatId>(exportFormat ?? "gguf_q4_k_m");
  const activeExportFormat = exportFormat ?? localExportFormat;
  const copy = useMemo(() => getAutoForgeCopy(language), [language]);
  const headingId = useId();
  const advancedPanelId = useId();
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [previewed, setPreviewed] = useState(false);
  const [launched, setLaunched] = useState(false);
  const [internalActiveStage, setInternalActiveStage] = useState<AutoForgeStageId | null>(null);
  const resolvedActiveStage = activeStage !== undefined ? activeStage : internalActiveStage;

  function handleStageClick(stageId: AutoForgeStageId) {
    const next = resolvedActiveStage === stageId ? null : stageId;
    if (activeStage === undefined) {
      setInternalActiveStage(next);
    }
    onSelectStage?.(next);
  }
  const [feedback, setFeedback] = useState<{ kind: "status" | "error"; text: string } | null>(null);
  const [targetModulesText, setTargetModulesText] = useState(() => {
    const raw = proOverrides.target_modules;
    if (Array.isArray(raw)) return raw.join(", ");
    return raw ?? "";
  });
  useEffect(() => {
    if (proOverrides.target_modules === undefined) {
      setTargetModulesText((prev) => (prev === "" ? prev : ""));
    }
  }, [proOverrides.target_modules]);

  const activeStopReason = deriveAutoForgeStopReason({
    projectId,
    trainingDataReady,
    baseModel,
    gpuPowerOn,
    invalidInputs,
    unsupportedMlxOptions,
    vramEstimate,
    explicitStopReason: stopReason,
  });

  const displayStopReason = stopReason ?? (previewed ? activeStopReason : null);
  const activeOverrideCount = Object.values(proOverrides).filter((value) => value !== undefined).length;

  const computedDefaultStages = buildDefaultStages(previewed, activeStopReason, running, launched);
  const resolvedStages: Record<AutoForgeStageId, AutoForgeStageState> = { ...computedDefaultStages };
  if (stageStates) {
    for (const stageId of AUTOFORGE_STAGES) {
      if (stageStates[stageId]) {
        resolvedStages[stageId] = stageStates[stageId]!;
      }
    }
  }

  const runBlocked = busy || running || Boolean(activeStopReason);

  const stopReasonText = displayStopReason
    ? (copy.stopReasons[displayStopReason as AutoForgeStopReasonId]
      ?? formatAutoForgeCopy(copy.unknownStopReason, { reason: displayStopReason }))
    : null;
  const localizedVramStatus = vramEstimate?.status
    ? (Object.prototype.hasOwnProperty.call(copy.vramStatusLabel, vramEstimate.status)
      ? copy.vramStatusLabel[vramEstimate.status]
      : vramEstimate.status)
    : null;

  function handlePreviewPlan() {
    setPreviewed(true);
    if (activeStopReason) {
      setFeedback({ kind: "error", text: copy.dryRunBlockedMsg });
    } else {
      setFeedback({ kind: "status", text: copy.dryRunReadyMsg });
    }
  }

  async function handleRunClick() {
    setPreviewed(true);
    if (activeStopReason) {
      setFeedback({ kind: "error", text: copy.dryRunBlockedMsg });
      return;
    }
    if (!onRunAutoForge) {
      setFeedback({ kind: "error", text: copy.stopReasons.no_train_executor });
      return;
    }
    try {
      await onRunAutoForge();
      setLaunched(true);
      setFeedback({ kind: "status", text: copy.launchSubmittedMsg });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setFeedback({
        kind: "error",
        text: formatAutoForgeCopy(copy.launchErrorMsg, { error: message }),
      });
    }
  }

  function renderProParamField(key: keyof ProTrainingConfig) {
    const label = copy.proParams[key];
    const disabled = busy || running;

    if (key === "optim") {
      return (
        <label key={key} className="studio-field" style={wrapBox}>
          <span>{label}</span>
          <select
            value={proOverrides.optim ?? ""}
            disabled={disabled}
            onChange={(e) =>
              onChangeProParam(
                "optim",
                (e.currentTarget.value || undefined) as ProTrainingConfig["optim"],
              )
            }
          >
            <option value="">{copy.runtimeDefaultOption}</option>
            {OPTIM_OPTIONS.map((opt) => (
              <option key={opt} value={opt}>{opt}</option>
            ))}
          </select>
        </label>
      );
    }

    if (key === "lr_scheduler_type") {
      return (
        <label key={key} className="studio-field" style={wrapBox}>
          <span>{label}</span>
          <select
            value={proOverrides.lr_scheduler_type ?? ""}
            disabled={disabled}
            onChange={(e) =>
              onChangeProParam(
                "lr_scheduler_type",
                (e.currentTarget.value || undefined) as ProTrainingConfig["lr_scheduler_type"],
              )
            }
          >
            <option value="">{copy.runtimeDefaultOption}</option>
            {SCHEDULER_OPTIONS.map((opt) => (
              <option key={opt} value={opt}>{opt}</option>
            ))}
          </select>
        </label>
      );
    }

    if (key === "quantization_mode") {
      return (
        <label key={key} className="studio-field" style={wrapBox}>
          <span>{label}</span>
          <select
            value={proOverrides.quantization_mode ?? ""}
            disabled={disabled}
            onChange={(e) =>
              onChangeProParam(
                "quantization_mode",
                (e.currentTarget.value || undefined) as ProTrainingConfig["quantization_mode"],
              )
            }
          >
            <option value="">{copy.runtimeDefaultOption}</option>
            {QUANT_OPTIONS.map((opt) => (
              <option key={opt} value={opt}>{opt}</option>
            ))}
          </select>
        </label>
      );
    }

    if (key === "gradient_checkpointing") {
      return (
        <label key={key} className="studio-field" style={wrapBox}>
          <span>{label}</span>
          <select
            value={proOverrides.gradient_checkpointing ?? ""}
            disabled={disabled}
            onChange={(e) =>
              onChangeProParam(
                "gradient_checkpointing",
                (e.currentTarget.value || undefined) as ProTrainingConfig["gradient_checkpointing"],
              )
            }
          >
            <option value="">{copy.runtimeDefaultOption}</option>
            {CHECKPOINTING_OPTIONS.map((opt) => (
              <option key={opt} value={opt}>{opt}</option>
            ))}
          </select>
        </label>
      );
    }

    if (key === "packing" || key === "load_best_model_at_end") {
      const value = proOverrides[key];
      return (
        <label key={key} className="studio-field" style={wrapBox}>
          <span>{label}</span>
          <select
            value={value === undefined ? "" : String(value)}
            disabled={disabled}
            onChange={(e) =>
              onChangeProParam(
                key,
                e.currentTarget.value === "" ? undefined : e.currentTarget.value === "true",
              )
            }
          >
            <option value="">{copy.runtimeDefaultOption}</option>
            <option value="true">{copy.enabledOption}</option>
            <option value="false">{copy.disabledOption}</option>
          </select>
        </label>
      );
    }

    if (key === "target_modules") {
      return (
        <div key={key} className="studio-field" style={wrapBox}>
          <label className="studio-field" style={wrapBox}>
            <span>{label}</span>
            <input
              type="text"
              value={targetModulesText}
              disabled={disabled}
              placeholder="auto"
              title={copy.targetModulesHint}
              onChange={(e) => {
                const raw = e.currentTarget.value;
                setTargetModulesText(raw);
                const trimmed = raw.trim();
                if (!trimmed) {
                  onChangeProParam("target_modules", undefined);
                } else if (
                  trimmed === "auto" ||
                  trimmed === "all_linear" ||
                  trimmed === "attention_only" ||
                  trimmed === "attention_mlp"
                ) {
                  onChangeProParam("target_modules", trimmed);
                } else {
                  onChangeProParam(
                    "target_modules",
                    trimmed.split(",").map((part) => part.trim()).filter(Boolean),
                  );
                }
              }}
            />
          </label>
        </div>
      );
    }

    const numericMeta: Record<string, { min?: number; max?: number; step: number | "any" }> = {
      lora_alpha: { min: 1, step: 1 },
      lora_dropout: { min: 0, max: 0.5, step: "any" },
      gradient_accumulation_steps: { min: 1, max: 128, step: 1 },
      warmup_ratio: { min: 0, max: 0.5, step: "any" },
      weight_decay: { min: 0, max: 0.3, step: "any" },
      max_grad_norm: { min: 0, max: 10, step: "any" },
      seed: { min: 0, max: 2147483647, step: 1 },
      neftune_noise_alpha: { min: 0, max: 20, step: "any" },
      eval_split_ratio: { min: 0, max: 0.5, step: "any" },
      eval_steps: { min: 1, step: 1 },
      early_stopping_patience: { min: 1, step: 1 },
    };
    const meta = numericMeta[key] ?? { step: "any" };
    const currentValue = proOverrides[key];

    return (
      <label key={key} className="studio-field" style={wrapBox}>
        <span>{label}</span>
        <input
          type="number"
          min={meta.min}
          max={meta.max}
          step={meta.step}
          disabled={disabled}
          value={typeof currentValue === "number" && Number.isFinite(currentValue) ? currentValue : ""}
          placeholder={copy.runtimeDefaultOption}
          onChange={(e) => {
            const raw = e.currentTarget.value;
            onChangeProParam(
              key,
              raw === "" ? undefined : (Number(raw) as ProTrainingConfig[typeof key]),
            );
          }}
        />
      </label>
    );
  }

  return (
    <section
      aria-labelledby={headingId}
      data-testid="autoforge-wizard"
      className="af3-wizard-root"
      style={cardStyle}
    >
      <div style={rowWrap}>
        <div style={{ ...wrapBox, flex: "1 1 240px" }}>
          <h3 id={headingId} style={{ margin: 0, fontSize: "1rem", overflowWrap: "anywhere" }}>
            {copy.title}
          </h3>
        </div>
      </div>

      {/* One Plan Summary */}
      <div
        role="region"
        aria-label={copy.planSectionTitle}
        className="af3-plan-summary"
      >
        <div style={{ ...rowWrap, marginBottom: "8px" }}>
          <strong style={{ fontSize: "0.85rem" }}>{copy.planSectionTitle}</strong>
          <small className="d5-subcopy" style={wrapBox}>
            {formatAutoForgeCopy(copy.budgetValue, {
              runs: budget.maxRuns,
              minutes: Math.max(1, Math.round(budget.maxWallTimeS / 60)),
            })}
          </small>
        </div>
        <dl
          style={{
            ...gridStyle,
            margin: 0,
            fontSize: "0.84rem",
          }}
        >
          <div style={wrapBox}>
            <dt className="d5-subcopy">{copy.projectLabel}</dt>
            <dd style={{ ...wrapBox, margin: "2px 0 0", fontWeight: 600 }}>
              {projectName?.trim() || projectId?.trim() || copy.projectMissing}
            </dd>
          </div>
          <div style={wrapBox}>
            <dt className="d5-subcopy">{copy.goalLabel}</dt>
            <dd style={{ ...wrapBox, margin: "2px 0 0", fontWeight: 600 }}>
              {copy.goalOptions[objective]}
            </dd>
          </div>
          <div style={wrapBox}>
            <dt className="d5-subcopy">{copy.datasetLabel}</dt>
            <dd style={{ ...wrapBox, margin: "2px 0 0", fontWeight: 600 }}>
              {trainingDataReady ? (datasetLabel?.trim() || copy.datasetReadyLabel) : copy.datasetMissing}
            </dd>
          </div>
          <div style={wrapBox}>
            <dt className="d5-subcopy">{copy.baseModelLabel}</dt>
            <dd
              title={baseModel.trim() || copy.baseModelMissing}
              style={{ margin: "2px 0 0", fontWeight: 600, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
            >
              {baseModel.trim() ? (baseModel.trim().split("/").filter(Boolean).slice(-1)[0] ?? baseModel.trim()) : copy.baseModelMissing}
            </dd>
          </div>
          <div style={wrapBox}>
            <dt className="d5-subcopy">{copy.runtimeLabel}</dt>
            <dd style={{ ...wrapBox, margin: "2px 0 0", fontWeight: 600 }}>
              {copy.runtimeLabels[executionMode] ?? executionMode}
            </dd>
          </div>
          <div style={wrapBox}>
            <dt className="d5-subcopy">{copy.vramLabel}</dt>
            <dd style={{ ...wrapBox, margin: "2px 0 0", fontWeight: 600 }}>
              {vramEstimate?.min_gb != null && vramEstimate?.max_gb != null
                ? `${vramEstimate.min_gb}–${vramEstimate.max_gb} GiB (${localizedVramStatus})`
                : (localizedVramStatus ?? copy.vramUnknown)}
            </dd>
          </div>
        </dl>
        <AutoForgeSettingsFinderStrip baseModel={baseModel} language={language} />
      </div>

      {/* Primary Action Bar */}
      <div style={rowWrap}>
        <div style={buttonGroupStyle}>
          <button
            type="button"
            className="primary-action"
            style={wrapButtonStyle}
            disabled={runBlocked}
            onClick={() => void handleRunClick()}
          >
            {running ? copy.runningLabel : copy.runBtn}
          </button>
          <button
            type="button"
            className="secondary-action"
            style={wrapButtonStyle}
            disabled={busy || running}
            onClick={handlePreviewPlan}
          >
            {copy.dryRunBtn}
          </button>
          {running && onCancelAutoForge && (
            <button
              type="button"
              className="secondary-action"
              style={wrapButtonStyle}
              onClick={onCancelAutoForge}
            >
              {copy.cancelBtn}
            </button>
          )}
        </div>
        <div style={buttonGroupStyle}>
          {activeOverrideCount > 0 && (
            <span className="d5-badge">
              {formatAutoForgeCopy(copy.customOverridesCount, { count: activeOverrideCount })}
            </span>
          )}
          <button
            type="button"
            className="secondary-action"
            style={wrapButtonStyle}
            aria-expanded={advancedOpen}
            aria-controls={advancedPanelId}
            data-testid="autoforge-advanced-toggle"
            onClick={() => setAdvancedOpen((open) => !open)}
          >
            {formatAutoForgeCopy(copy.advancedToggleLabel, { count: AUTOFORGE_PRO_PARAM_KEYS.length })}
          </button>
        </div>
      </div>

      {/* Fail-closed gpu_release Banner when Local AI is active on same GPU */}
      {servingActive && sameGpu && (
        <div
          className="af-handoff-gpu-banner"
          role="alert"
          data-testid="autoforge-gpu-release-banner"
        >
          <span>
            {language === "vi"
              ? "Local AI (llama-server) đang dùng VRAM trên GPU này. Hãy giải phóng VRAM trước khi huấn luyện để tránh bị dừng (gpu_release_unconfirmed)."
              : "Local AI (llama-server) is using VRAM on this GPU. Free VRAM before training to prevent a stop (gpu_release_unconfirmed)."}
          </span>
          {onReleaseGpu && (
            <button
              type="button"
              className="secondary-action"
              disabled={releasingGpu || running}
              onClick={() => void onReleaseGpu()}
            >
              {releasingGpu
                ? (language === "vi" ? "Đang giải phóng…" : "Releasing…")
                : (language === "vi" ? "Giải phóng VRAM" : "Release VRAM")}
            </button>
          )}
        </div>
      )}

      {/* Honest plan_only outcome indicator */}
      {executionOutcome === "plan_only" && (
        <div className="af-handoff-plan-banner" role="status" data-testid="autoforge-plan-only-banner">
          {language === "vi"
            ? "Phiên này chỉ hỗ trợ lập kế hoạch (plan_only). Chưa có bộ thực thi để huấn luyện trên GPU."
            : "This session can only create a plan (plan_only). No GPU training executor is configured."}
        </div>
      )}

      {/* Hugging Face Tasks (6 groups · 47 tasks) & 9 Backend Export Formats */}
      {/* Interactive 3-Card Picker Bar (Prototype 1:1 — Goal / Model / Export) */}
      <div className="af3-picker-grid">
        <button
          type="button"
          className={`af3-picker-card${openPicker === "goal" ? " is-open" : ""}`}
          aria-expanded={openPicker === "goal"}
          onClick={() => setOpenPicker((p) => (p === "goal" ? null : "goal"))}
        >
          <span className="af3-picker-kicker">
            {language === "vi" ? "Mục tiêu huấn luyện" : "Training goal"}
          </span>
          <span className="af3-picker-value">
            {(() => {
              const cur = HF_TASKS.find((t) => t.id === selectedTaskId);
              return cur ? (language === "vi" ? cur.labelVi : cur.labelEn) : selectedTaskId;
            })()}
          </span>
          <span className="af3-picker-meta">
            {language === "vi" ? "6 nhóm · 47 tác vụ Hugging Face" : "6 groups · 47 Hugging Face tasks"}
          </span>
        </button>

        <button
          type="button"
          className="af3-picker-card"
          onClick={() => onSelectStage?.("dataset_audit")}
        >
          <span className="af3-picker-kicker">
            {language === "vi" ? "Chọn model" : "Base model"}
          </span>
          <span
            className="af3-picker-value"
            title={baseModel.trim() || undefined}
          >
            {baseModel.trim()
              ? (baseModel.trim().split("/").filter(Boolean).slice(-1)[0] ?? baseModel.trim())
              : (language === "vi" ? "Chưa chọn model" : "No model selected")}
          </span>
          <span className="af3-picker-meta">
            {baseModel.trim()
              ? (language === "vi" ? "Sẵn sàng huấn luyện" : "Ready for training")
              : (language === "vi" ? "Bắt buộc (missing_base_model)" : "Required (missing_base_model)")}
          </span>
        </button>

        <button
          type="button"
          className={`af3-picker-card${openPicker === "export" ? " is-open" : ""}`}
          aria-expanded={openPicker === "export"}
          onClick={() => setOpenPicker((p) => (p === "export" ? null : "export"))}
        >
          <span className="af3-picker-kicker">
            {language === "vi" ? "Định dạng xuất" : "Export format"}
          </span>
          <span className="af3-picker-value">
            {AUTOFORGE_EXPORT_FORMATS.find((f) => f.id === activeExportFormat)?.label ?? activeExportFormat}
          </span>
          <span className="af3-picker-meta">
            {language === "vi" ? "9 định dạng backend hỗ trợ" : "9 backend presets"}
          </span>
        </button>
      </div>

      {openPicker === "goal" && (
        <div className="af3-drawer" role="region" aria-label={language === "vi" ? "Chọn mục tiêu Hugging Face" : "Pick Hugging Face task"}>
          <input
            type="search"
            className="af3-task-search"
            placeholder={language === "vi" ? "Tìm tác vụ (vd: translation, whisper, vlm…)" : "Search tasks (e.g. translation, whisper, vlm…)"}
            value={taskQuery}
            onChange={(e) => setTaskQuery(e.currentTarget.value)}
          />
          <div className="af3-task-groups">
            {HF_TASK_GROUPS.map((group) => {
              const q = taskQuery.trim().toLowerCase();
              const items = HF_TASKS.filter((task) => {
                if (task.group !== group.id) return false;
                if (!q) return true;
                return (
                  task.id.toLowerCase().includes(q) ||
                  task.labelEn.toLowerCase().includes(q) ||
                  task.labelVi.toLowerCase().includes(q)
                );
              });
              if (items.length === 0) return null;
              return (
                <div key={group.id}>
                  <h4 className="af3-task-group-title">{language === "vi" ? group.labelVi : group.labelEn}</h4>
                  <div className="af3-task-list">
                    {items.map((task) => (
                      <button
                        key={task.id}
                        type="button"
                        disabled={!task.ready}
                        className={`af3-task-chip${selectedTaskId === task.id ? " is-selected" : ""}`}
                        onClick={() => {
                          setSelectedTaskId(task.id);
                          if (task.targetFamily) {
                            onChangeTargetFamily?.(task.targetFamily);
                            if (!isExportFormatAllowed(activeExportFormat, task.targetFamily)) {
                              setLocalExportFormat("merge_lora");
                              onChangeExportFormat?.("merge_lora");
                            }
                          }
                          setOpenPicker(null);
                        }}
                      >
                        <span>{language === "vi" ? task.labelVi : task.labelEn}</span>
                        <span className={`af3-pill${task.ready ? " is-ok" : ""}`}>
                          {task.ready
                            ? (language === "vi" ? "Sẵn sàng" : "Ready")
                            : (language === "vi" ? "Sắp có" : "Soon")}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {openPicker === "export" && (
        <div className="af3-drawer" role="region" aria-label={language === "vi" ? "Chọn định dạng xuất" : "Pick export format"}>
          <div className="af3-format-grid">
            {AUTOFORGE_EXPORT_FORMATS.map((fmt) => {
              const allowed = isExportFormatAllowed(fmt.id, targetFamily);
              return (
                <button
                  key={fmt.id}
                  type="button"
                  disabled={!allowed}
                  className={`af3-format-chip${activeExportFormat === fmt.id ? " is-selected" : ""}`}
                  onClick={() => {
                    setLocalExportFormat(fmt.id);
                    onChangeExportFormat?.(fmt.id);
                    setOpenPicker(null);
                  }}
                >
                  <div>{fmt.label}</div>
                  {!allowed && (
                    <small style={{ color: "var(--df-text-muted)" }}>
                      {language === "vi" ? "Chỉ LLM" : "LLM only"}
                    </small>
                  )}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Fail-closed Stop Reason Banner */}
      {stopReasonText && (
        <div
          className="action-error"
          role="alert"
          data-testid="autoforge-stop-banner"
          style={{
            ...wrapBox,
            display: "flex",
            flexDirection: "column",
            gap: "4px",
            padding: "10px 12px",
            borderRadius: "8px",
          }}
        >
          <strong>{copy.stopBannerTitle}</strong>
          <span style={wrapBox}>
            {stopReasonText} {displayStopReason && <code>({displayStopReason})</code>}
          </span>
        </div>
      )}

      {feedback && (
        <div
          role={feedback.kind === "error" ? "alert" : "status"}
          className={feedback.kind === "error" ? "action-error" : "source-result"}
          style={wrapBox}
        >
          {feedback.text}
        </div>
      )}

      {/* Collapsed 18 Pro Hyperparameters */}
      <div
        id={advancedPanelId}
        role="region"
        aria-label={copy.advancedRegionLabel}
        hidden={!advancedOpen}
        data-testid="autoforge-advanced-panel"
        style={{
          ...wrapBox,
          padding: advancedOpen ? "12px" : 0,
          borderRadius: "8px",
          border: advancedOpen ? "1px solid var(--border-subtle, rgba(148, 163, 184, 0.25))" : "none",
        }}
      >
        {advancedOpen && (
          <div style={{ ...wrapBox, display: "flex", flexDirection: "column", gap: "10px" }}>
            {onResetProOverrides && (
              <div style={{ ...rowWrap, justifyContent: "flex-end" }}>
                <button
                  type="button"
                  className="secondary-action"
                  style={wrapButtonStyle}
                  disabled={busy || running || activeOverrideCount === 0}
                  onClick={() => {
                    setTargetModulesText("");
                    onResetProOverrides();
                  }}
                >
                  {copy.resetOverridesBtn}
                </button>
              </div>
            )}
            <div style={gridStyle}>
              {AUTOFORGE_PRO_PARAM_KEYS.map((key) => renderProParamField(key))}
            </div>
          </div>
        )}
      </div>

      {/* Interactive 5-Stage AutoForge Tracker */}
      <div style={{ ...wrapBox, display: "flex", flexDirection: "column", gap: "8px" }}>
        <div style={rowWrap}>
          <strong style={{ fontSize: "0.86rem" }}>{copy.stagesHeading}</strong>
        </div>
        <ol className="autoforge-stage-grid">
          {AUTOFORGE_STAGES.map((stageId) => {
            const meta = copy.stages[stageId];
            const state = resolvedStages[stageId];
            const palette = statusPalette(state.status);
            const isActive = resolvedActiveStage === stageId;
            const interactive = Boolean(renderStagePanel || onSelectStage);
            return (
              <li
                key={stageId}
                data-stage={stageId}
                data-status={state.status}
                style={{ ...wrapBox, display: "flex" }}
              >
                <button
                  type="button"
                  data-testid={`autoforge-stage-${stageId}`}
                  aria-pressed={isActive}
                  className={`autoforge-stage-card${isActive ? " is-active" : ""}${interactive ? " is-interactive" : ""}`}
                  onClick={() => handleStageClick(stageId)}
                  style={{
                    ...wrapBox,
                    width: "100%",
                    display: "flex",
                    flexDirection: "column",
                    alignItems: "stretch",
                    textAlign: "left",
                    gap: "4px",
                    padding: "10px 12px",
                    borderRadius: "8px",
                    border: `1px solid ${isActive ? "var(--accent-strong, #0b4a85)" : palette.border}`,
                    background: palette.bg,
                    color: "inherit",
                    cursor: interactive ? "pointer" : "default",
                    boxShadow: isActive ? "0 0 0 2px var(--accent-soft, rgba(15, 94, 168, 0.22))" : "none",
                  }}
                >
                  <div
                    style={{
                      ...wrapBox,
                      display: "flex",
                      flexWrap: "wrap",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: "6px",
                    }}
                  >
                    <span style={{ ...wrapBox, flex: "1 1 115px", fontWeight: 600, fontSize: "0.82rem", overflowWrap: "normal" }}>
                      {meta.label}
                    </span>
                    <span
                      className="d5-badge"
                      style={{
                        color: palette.color,
                        borderColor: palette.border,
                        fontSize: "0.72rem",
                        flexShrink: 0,
                        whiteSpace: "nowrap",
                      }}
                    >
                      {copy.statusLabel[state.status]}
                    </span>
                  </div>
                  <small className="d5-subcopy" style={{ ...wrapBox, fontSize: "0.75rem" }}>
                    {meta.description}
                  </small>
                  {state.reason && (
                    <code style={{ ...wrapBox, fontSize: "0.72rem", color: palette.color }}>
                      {state.reason}
                    </code>
                  )}
                  {interactive && isActive && (
                    <span
                      className="d5-subcopy"
                      style={{
                        marginTop: "auto",
                        paddingTop: "2px",
                        fontSize: "0.72rem",
                        fontWeight: 600,
                        color: "var(--accent-strong, #0b4a85)",
                      }}
                    >
                      {copy.activeStageBadge} ▾
                    </span>
                  )}
                </button>
              </li>
            );
          })}
        </ol>

        {resolvedActiveStage && renderStagePanel && (
          <section
            role="region"
            aria-label={copy.stages[resolvedActiveStage].label}
            data-testid={`autoforge-stage-panel-${resolvedActiveStage}`}
            className="autoforge-inline-panel" 
          >
            {renderStagePanel(resolvedActiveStage)}
          </section>
        )}
      </div>
    </section>
  );
}

function AutoForgeSettingsFinderStrip({ baseModel, language }: { baseModel: string; language: AutoForgeLanguage }) {
  const [busy, setBusy] = useState(false);
  const [summary, setSummary] = useState<string | null>(null);
  const isVi = language === "vi";
  async function runRecommend() {
    setBusy(true);
    try {
      const [sf, qp] = await Promise.allSettled([
        desktopIpc.benchmarkSettingsFinder({ model_id: baseModel.trim() || undefined }),
        desktopIpc.benchmarkQuantPlan({ model_id: baseModel.trim() || undefined }),
      ]);
      const sfVal = sf.status === "fulfilled" ? sf.value : null;
      const qpVal = qp.status === "fulfilled" ? qp.value : null;
      const parts: string[] = [];
      if (sfVal) parts.push(`settings_finder: ${JSON.stringify(sfVal).slice(0, 140)}`);
      if (qpVal) parts.push(`quant_plan: ${JSON.stringify(qpVal).slice(0, 140)}`);
      setSummary(parts.join(" · ") || (isVi ? "Đã kiểm tra cấu hình." : "Checked configuration."));
    } catch (err) {
      setSummary(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }
  return (
    <div style={{ marginTop: 10, display: "flex", flexDirection: "column", gap: 6 }}>
      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <button
          type="button"
          className="secondary-action"
          disabled={busy}
          onClick={() => void runRecommend()}
        >
          {busy
            ? (isVi ? "Đang tính cấu hình tối ưu…" : "Finding optimal settings…")
            : (isVi ? "Gợi ý cấu hình tối ưu (Settings Finder + Quant Plan)" : "Recommend Optimal Settings (Settings Finder + Quant Plan)")}
        </button>
      </div>
      {summary && (
        <small className="d5-subcopy" style={{ wordBreak: "break-word" }}>{summary}</small>
      )}
    </div>
  );
}
