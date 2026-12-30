import type {
  StudioBakeMode,
  StudioExportFormat,
  StudioPreferenceSource,
  StudioStreamSurgeryMode,
  StudioTrainingObjective,
} from "./desktopIpc";

export type StudioCellTab = "all" | "runtime" | "models" | "convert" | "finetune" | "steering" | "runs";
export const evalCellIds = ["behavior", "adapters", "surgery", "steering", "export", "rubrics"] as const;
export type EvalCellTab = "all" | typeof evalCellIds[number];

export type StudioDraft = {
  activeCell?: StudioCellTab;
  gpuPowerOn?: boolean;
  preferredGpuTarget?: string;
  collapsedCells?: string[];
  baseModel?: string;
  manifestId?: string;
  customModelSelected?: boolean;
  epochs?: string;
  loraR?: string;
  learningRate?: string;
  trainingObjective?: StudioTrainingObjective;
  beta?: string;
  preferenceSource?: StudioPreferenceSource;
  pairTraitFilter?: string;
  resumeFromCheckpoint?: string;
  colabGpuFallbackOrder?: string[];
  lisaLayers?: string;
  vaccineVectorId?: string;
  traitName?: string;
  layerFraction?: string;
  pairPrompt?: string;
  positiveResp?: string;
  negativeResp?: string;
};

export type EvalDraft = {
  selectedRunId?: string;
  selectedVectorId?: string;
  exportRunId?: string;
  exportVectorId?: string;
  streamVectorId?: string;
  activeCell?: EvalCellTab;
  collapsedCells?: string[];
  adapterPrompt?: string;
  adapterBatchMode?: boolean;
  prompt?: string;
  steeringBatchMode?: boolean;
  alpha?: string;
  bakeMode?: StudioBakeMode;
  exportFormat?: StudioExportFormat;
  exportBakeMode?: StudioBakeMode;
  exportOutputName?: string;
  streamSourcePath?: string;
  streamMode?: StudioStreamSurgeryMode;
  streamAlpha?: string;
  streamLayerScale?: string;
  streamLayersText?: string;
  streamOutputName?: string;
};

const STUDIO_PREFIX = "dataforge.desktop.studioDraft.v1:";
const EVAL_PREFIX = "dataforge.desktop.evalDraft.v1:";
const memoryFallback = new Map<string, string>();
const pendingDrafts = new Map<string, { partial: object; timer: ReturnType<typeof setTimeout> }>();

function readRaw(key: string): string | null {
  if (memoryFallback.has(key)) return memoryFallback.get(key)!;
  try {
    return window.sessionStorage.getItem(key);
  } catch {
    return memoryFallback.get(key) ?? null;
  }
}

function writeRaw(key: string, value: string): void {
  if (readRaw(key) === value) return;
  memoryFallback.set(key, value);
  try {
    window.sessionStorage.setItem(key, value);
  } catch {
    // Session memory fallback stays active if sessionStorage is restricted.
  }
}

function removeByPrefix(prefix: string, wsKey?: string): void {
  for (const [key, pending] of pendingDrafts) {
    if (wsKey ? key === `${prefix}${wsKey}` : key.startsWith(prefix)) {
      clearTimeout(pending.timer);
      pendingDrafts.delete(key);
    }
  }
  if (wsKey) {
    const exact = `${prefix}${wsKey}`;
    memoryFallback.delete(exact);
    try {
      window.sessionStorage.removeItem(exact);
    } catch {
      // Ignore storage access errors.
    }
    return;
  }
  for (const k of [...memoryFallback.keys()]) {
    if (k.startsWith(prefix)) memoryFallback.delete(k);
  }
  try {
    const keys: string[] = [];
    for (let i = 0; i < window.sessionStorage.length; i += 1) {
      const key = window.sessionStorage.key(i);
      if (key && key.startsWith(prefix)) keys.push(key);
    }
    for (const key of keys) window.sessionStorage.removeItem(key);
  } catch {
    // Ignore storage access errors.
  }
}

function loadJson(key: string): object {
  const raw = readRaw(key);
  if (!raw) return {};
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

function readDraft(key: string): object {
  return { ...loadJson(key), ...pendingDrafts.get(key)?.partial };
}

function flushDraft(key: string): void {
  const pending = pendingDrafts.get(key);
  if (!pending) return;
  clearTimeout(pending.timer);
  pendingDrafts.delete(key);
  writeRaw(key, JSON.stringify({ ...loadJson(key), ...pending.partial }));
}

function saveDraft(key: string, partial: object, debounce: boolean): void {
  const pending = pendingDrafts.get(key);
  if (pending) clearTimeout(pending.timer);
  const merged = { ...pending?.partial, ...partial };
  if (debounce) {
    pendingDrafts.set(key, {
      partial: merged,
      timer: setTimeout(() => flushDraft(key), 250),
    });
  } else {
    pendingDrafts.delete(key);
    writeRaw(key, JSON.stringify({ ...loadJson(key), ...merged }));
  }
}

export function loadStudioDraft(wsKey: string): StudioDraft {
  return readDraft(`${STUDIO_PREFIX}${wsKey}`);
}

export function saveStudioDraft(wsKey: string, partial: Partial<StudioDraft>, debounce = false): void {
  saveDraft(`${STUDIO_PREFIX}${wsKey}`, partial, debounce);
}

export function flushStudioDraft(wsKey: string): void {
  flushDraft(`${STUDIO_PREFIX}${wsKey}`);
}

export function loadEvalDraft(wsKey: string): EvalDraft {
  const draft: EvalDraft = readDraft(`${EVAL_PREFIX}${wsKey}`);
  if (draft.activeCell && draft.activeCell !== "all" && !evalCellIds.includes(draft.activeCell)) {
    draft.activeCell = "adapters";
  }
  if (Array.isArray(draft.collapsedCells)) {
    draft.collapsedCells = draft.collapsedCells.filter(id => evalCellIds.some(cell => cell === id));
  }
  return draft;
}

export function saveEvalDraft(wsKey: string, partial: Partial<EvalDraft>, debounce = false): void {
  saveDraft(`${EVAL_PREFIX}${wsKey}`, partial, debounce);
}

export function flushEvalDraft(wsKey: string): void {
  flushDraft(`${EVAL_PREFIX}${wsKey}`);
}

export function clearStudioDrafts(wsKey?: string): void {
  removeByPrefix(STUDIO_PREFIX, wsKey);
  removeByPrefix(EVAL_PREFIX, wsKey);
}
