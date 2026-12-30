import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { FormatSpecDesigner } from './FormatSpecDesigner';
import { convertLearnRecipe, convertRecipes } from './converterIpc';
import {
  DEFAULT_CONVERSION_OPTIONS,
  FALLBACK_CONVERSION_PRESETS,
  type CompressionRecipe,
  type ConversionJob,
  type ConversionOptions,
  type ConversionPreset,
  type ConversionRequest,
  type ConverterLocale,
  type LearnRecipeResponse,
  type ModelInspection,
  type PreflightReport,
  type VerificationStatus,
  type VerificationSummary,
} from './modelConverterTypes';

export interface ModelConverterPanelProps {
  simpleMode?: boolean;
  locale?: ConverterLocale;
  defaultSourcePath?: string;
  presets?: readonly ConversionPreset[];
  onInspect?: (sourcePath: string) => Promise<ModelInspection>;
  onPreflight?: (request: ConversionRequest) => Promise<PreflightReport>;
  onRun?: (request: ConversionRequest) => Promise<ConversionJob>;
  onVerify?: (outputPath: string, jobId?: string) => Promise<VerificationSummary>;
  onListRecipes?: () => Promise<CompressionRecipe[]>;
  onLearnRecipe?: (
    sourcePath: string,
    recipeId?: string,
    name?: string
  ) => Promise<LearnRecipeResponse>;
}

interface CopyTable {
  title: string;
  sourcePlaceholder: string;
  baseModelPlaceholder: string;
  inspect: string;
  inspecting: string;
  presets: string;
  recipe: string;
  recipeNone: string;
  recipeBuiltinGroup: string;
  recipeLearnedGroup: string;
  learnFromModel: string;
  learnSourcePlaceholder: string;
  learn: string;
  learning: string;
  rulesUnit: string;
  advancedOptions: string;
  imatrix: string;
  groupSize: string;
  numExperts: string;
  topK: string;
  allowLossy: string;
  disk: string;
  ram: string;
  ready: string;
  blocked: string;
  checking: string;
  convert: string;
  converting: string;
  result: string;
  outputPath: string;
  outputSize: string;
  verification: string;
  verify: string;
  verifying: string;
  unknownError: string;
  ipcUnavailable: string;
}

const COPY: Record<ConverterLocale, CopyTable> = {
  vi: {
    title: 'Chuyển đổi Model',
    sourcePlaceholder: '/đường/dẫn/tới/model',
    baseModelPlaceholder: 'Base model (/đường/dẫn/base-model)',
    inspect: 'Kiểm tra',
    inspecting: 'Đang kiểm tra...',
    presets: 'Preset',
    recipe: 'Công thức nén',
    recipeNone: 'Không dùng',
    recipeBuiltinGroup: 'Built-in SOTA',
    recipeLearnedGroup: 'Đã học',
    learnFromModel: 'Học công thức',
    learnSourcePlaceholder: '/đường/dẫn/model-mẫu',
    learn: 'Học',
    learning: 'Đang học...',
    rulesUnit: 'rules',
    advancedOptions: 'Tùy chọn chuyên sâu',
    imatrix: 'imatrix',
    groupSize: 'group_size',
    numExperts: 'num_experts',
    topK: 'top_k',
    allowLossy: 'allow_lossy',
    disk: 'Disk',
    ram: 'RAM',
    ready: 'Sẵn sàng',
    blocked: 'Chưa sẵn sàng',
    checking: 'Đang kiểm tra...',
    convert: 'Chuyển đổi',
    converting: 'Đang chuyển đổi...',
    result: 'Kết quả',
    outputPath: 'Output',
    outputSize: 'Kích thước',
    verification: 'Kiểm chứng',
    verify: 'Kiểm chứng lại',
    verifying: 'Đang kiểm chứng...',
    unknownError: 'Đã xảy ra lỗi không xác định',
    ipcUnavailable: 'desktopIpc chưa sẵn sàng',
  },
  en: {
    title: 'Model Converter',
    sourcePlaceholder: '/path/to/source/model',
    baseModelPlaceholder: 'Base model path',
    inspect: 'Inspect',
    inspecting: 'Inspecting...',
    presets: 'Presets',
    recipe: 'Recipe',
    recipeNone: 'None',
    recipeBuiltinGroup: 'Built-in SOTA',
    recipeLearnedGroup: 'Learned',
    learnFromModel: 'Learn from Model',
    learnSourcePlaceholder: '/path/to/reference/model',
    learn: 'Learn',
    learning: 'Learning...',
    rulesUnit: 'rules',
    advancedOptions: 'Advanced Options',
    imatrix: 'imatrix',
    groupSize: 'group_size',
    numExperts: 'num_experts',
    topK: 'top_k',
    allowLossy: 'allow_lossy',
    disk: 'Disk',
    ram: 'RAM',
    ready: 'Ready',
    blocked: 'Not Ready',
    checking: 'Checking...',
    convert: 'Convert',
    converting: 'Converting...',
    result: 'Result',
    outputPath: 'Output',
    outputSize: 'Size',
    verification: 'Verification',
    verify: 'Re-verify',
    verifying: 'Verifying...',
    unknownError: 'Unknown error occurred',
    ipcUnavailable: 'desktopIpc is unavailable',
  },
};

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  const units = ['KB', 'MB', 'GB', 'TB'];
  let value = bytes / 1024;
  let unitIndex = 0;
  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024;
    unitIndex += 1;
  }
  return `${value.toFixed(value >= 100 ? 0 : value >= 10 ? 1 : 2)} ${units[unitIndex]}`;
}

function getErrorMessage(error: unknown, fallback: string): string {
  if (error instanceof Error && error.message) return error.message;
  if (typeof error === 'string' && error.trim().length > 0) return error;
  return fallback;
}

async function defaultInspect(sourcePath: string, ipcErr: string): Promise<ModelInspection> {
  const ipc = window.desktopIpc;
  if (ipc?.converter?.inspectModel) {
    return ipc.converter.inspectModel(sourcePath);
  }
  if (ipc?.invoke) {
    return ipc.invoke<ModelInspection>('converter:inspect', { source_path: sourcePath });
  }
  throw new Error(ipcErr);
}

async function defaultPreflight(
  request: ConversionRequest,
  ipcErr: string
): Promise<PreflightReport> {
  const ipc = window.desktopIpc;
  if (ipc?.converter?.preflightConversion) {
    return ipc.converter.preflightConversion(request);
  }
  if (ipc?.invoke) {
    return ipc.invoke<PreflightReport>('converter:preflight', request);
  }
  throw new Error(ipcErr);
}

async function defaultRun(request: ConversionRequest, ipcErr: string): Promise<ConversionJob> {
  const ipc = window.desktopIpc;
  if (ipc?.converter?.runConversion) {
    return ipc.converter.runConversion(request);
  }
  if (ipc?.invoke) {
    return ipc.invoke<ConversionJob>('converter:run', request);
  }
  throw new Error(ipcErr);
}

async function defaultVerify(
  outputPath: string,
  jobId: string | undefined,
  ipcErr: string
): Promise<VerificationSummary> {
  const ipc = window.desktopIpc;
  if (ipc?.converter?.verifyConversion) {
    return ipc.converter.verifyConversion(outputPath, jobId);
  }
  if (ipc?.invoke) {
    return ipc.invoke<VerificationSummary>('converter:verify', {
      output_path: outputPath,
      job_id: jobId,
    });
  }
  throw new Error(ipcErr);
}

async function defaultListRecipes(): Promise<CompressionRecipe[]> {
  const ipc = window.desktopIpc;
  if (ipc?.converter?.listRecipes) {
    return ipc.converter.listRecipes();
  }
  return convertRecipes();
}

async function defaultLearnRecipe(
  sourcePath: string,
  recipeId?: string,
  name?: string
): Promise<LearnRecipeResponse> {
  const ipc = window.desktopIpc;
  if (ipc?.converter?.learnRecipe) {
    return ipc.converter.learnRecipe(sourcePath, recipeId, name);
  }
  return convertLearnRecipe(sourcePath, recipeId, name);
}

function formatRecipeBadge(recipe: CompressionRecipe, rulesUnit: string): string {
  const quant = recipe.base_quantization || recipe.target_format.toUpperCase();
  const count = Array.isArray(recipe.rules) ? recipe.rules.length : 0;
  return `${quant} · ${count} ${rulesUnit}`;
}

function getVerificationTone(status: VerificationStatus): React.CSSProperties {
  if (status === 'PASS') {
    return {
      backgroundColor: 'var(--diff-ins-bg, rgba(26, 110, 52, 0.14))',
      color: 'var(--success-strong, #1a6e34)',
      borderColor: 'var(--success-strong, #1a6e34)',
    };
  }
  if (status === 'WARN') {
    return {
      backgroundColor: 'var(--colab-amber-soft, rgba(140, 82, 0, 0.10))',
      color: 'var(--warning-strong, #8c5200)',
      borderColor: 'var(--warning-strong, #8c5200)',
    };
  }
  return {
    backgroundColor: 'var(--diff-del-bg, rgba(179, 38, 30, 0.14))',
    color: 'var(--danger-strong, #b3261e)',
    borderColor: 'var(--danger-strong, #b3261e)',
  };
}

function getStatusTone(ok: boolean): React.CSSProperties {
  return ok
    ? {
        backgroundColor: 'var(--diff-ins-bg, rgba(26, 110, 52, 0.14))',
        color: 'var(--success-strong, #1a6e34)',
        borderColor: 'var(--success-strong, #1a6e34)',
      }
    : {
        backgroundColor: 'var(--diff-del-bg, rgba(179, 38, 30, 0.14))',
        color: 'var(--danger-strong, #b3261e)',
        borderColor: 'var(--danger-strong, #b3261e)',
      };
}

const styles: Record<string, React.CSSProperties> = {
  root: {
    boxSizing: 'border-box',
    maxWidth: '100%',
    minWidth: 0,
    display: 'flex',
    flexDirection: 'column',
    gap: 12,
    padding: 14,
    borderRadius: 10,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--line, #c8c2b6)',
    backgroundColor: 'var(--surface-elevated, #ffffff)',
    color: 'var(--text-primary, #1d1b18)',
    fontSize: 13,
  },
  header: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
  },
  title: {
    margin: 0,
    fontSize: 15,
    fontWeight: 600,
    letterSpacing: '-0.01em',
    color: 'var(--text-primary, #1d1b18)',
  },
  row: {
    display: 'flex',
    alignItems: 'center',
    gap: 8,
    minWidth: 0,
  },
  input: {
    boxSizing: 'border-box',
    flex: 1,
    minWidth: 0,
    height: 34,
    padding: '0 10px',
    borderRadius: 6,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--line, #c8c2b6)',
    backgroundColor: 'var(--surface, #fcfbf7)',
    color: 'var(--text-primary, #1d1b18)',
    fontSize: 13,
    outline: 'none',
  },
  button: {
    height: 34,
    padding: '0 12px',
    borderRadius: 6,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--line-strong, #9c9484)',
    backgroundColor: 'var(--surface-subtle, #f3f0e8)',
    color: 'var(--text-primary, #1d1b18)',
    fontSize: 12,
    fontWeight: 500,
    cursor: 'pointer',
    whiteSpace: 'nowrap',
  },
  primaryButton: {
    height: 36,
    padding: '0 16px',
    borderRadius: 6,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--primary-bg, #1d1b18)',
    backgroundColor: 'var(--primary-bg, #1d1b18)',
    color: 'var(--primary-fg, #f6f4ee)',
    fontSize: 13,
    fontWeight: 600,
    cursor: 'pointer',
    width: '100%',
  },
  disabledButton: {
    opacity: 0.5,
    cursor: 'not-allowed',
  },
  badgeRow: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 6,
  },
  badge: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 4,
    padding: '2px 8px',
    borderRadius: 999,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--line-strong, #9c9484)',
    backgroundColor: 'var(--surface-subtle, #f3f0e8)',
    color: 'var(--text-primary, #1d1b18)',
    fontSize: 12,
    fontWeight: 600,
    whiteSpace: 'nowrap',
  },
  presetGrid: {
    display: 'grid',
    gridTemplateColumns: 'repeat(auto-fill, minmax(128px, 1fr))',
    gap: 8,
  },
  presetButton: {
    height: 36,
    padding: '0 10px',
    borderRadius: 6,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--line, #c8c2b6)',
    backgroundColor: 'var(--surface-subtle, #f3f0e8)',
    color: 'var(--text-primary, #1d1b18)',
    fontSize: 12,
    fontWeight: 600,
    cursor: 'pointer',
    textAlign: 'center',
  },
  presetButtonActive: {
    borderColor: 'var(--accent, #0f5ea8)',
    backgroundColor: 'var(--accent-soft, rgba(15, 94, 168, 0.10))',
    color: 'var(--accent-strong, #0b4a85)',
  },
  advancedBox: {
    display: 'grid',
    gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))',
    gap: 8,
    padding: 10,
    borderRadius: 8,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--line-soft, #dcd6ca)',
    backgroundColor: 'var(--surface, #fcfbf7)',
  },
  field: {
    display: 'flex',
    flexDirection: 'column',
    gap: 4,
  },
  label: {
    fontSize: 12,
    fontWeight: 600,
    color: 'var(--text-secondary, #3a362f)',
  },
  compactInput: {
    boxSizing: 'border-box',
    height: 30,
    padding: '0 8px',
    borderRadius: 6,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--line, #c8c2b6)',
    backgroundColor: 'var(--surface, #fcfbf7)',
    color: 'var(--text-primary, #1d1b18)',
    fontSize: 12,
  },
  checkboxLabel: {
    display: 'flex',
    alignItems: 'center',
    gap: 6,
    height: 30,
    fontSize: 12,
    fontWeight: 500,
    color: 'var(--text-primary, #1d1b18)',
    cursor: 'pointer',
  },
  resultCard: {
    display: 'flex',
    flexDirection: 'column',
    gap: 8,
    padding: 12,
    borderRadius: 8,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--line, #c8c2b6)',
    backgroundColor: 'var(--surface, #fcfbf7)',
  },
  resultRow: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
  },
  codeText: {
    fontFamily: 'var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace)',
    fontSize: 12,
    color: 'var(--text-primary, #1d1b18)',
    wordBreak: 'break-all',
  },
  errorBanner: {
    padding: '8px 10px',
    borderRadius: 6,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--danger-strong, #b3261e)',
    backgroundColor: 'var(--diff-del-bg, rgba(179, 38, 30, 0.14))',
    color: 'var(--danger-strong, #b3261e)',
    fontSize: 12,
  },
  issueList: {
    display: 'flex',
    flexDirection: 'column',
    gap: 4,
  },
  issueError: {
    padding: '6px 10px',
    borderRadius: 6,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--danger-strong, #b3261e)',
    backgroundColor: 'var(--diff-del-bg, rgba(179, 38, 30, 0.14))',
    color: 'var(--danger-strong, #b3261e)',
    fontSize: 12,
  },
  issueWarn: {
    padding: '6px 10px',
    borderRadius: 6,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--warning-strong, #8c5200)',
    backgroundColor: 'var(--colab-amber-soft, rgba(140, 82, 0, 0.10))',
    color: 'var(--warning-strong, #8c5200)',
    fontSize: 12,
  },
};

export const ModelConverterPanel: React.FC<ModelConverterPanelProps> = ({
  simpleMode = true,
  locale = 'vi',
  defaultSourcePath = '',
  presets = FALLBACK_CONVERSION_PRESETS,
  onInspect,
  onPreflight,
  onRun,
  onVerify,
  onListRecipes,
  onLearnRecipe,
}) => {
  const t = COPY[locale];

  const visiblePresets = useMemo(
    () => (simpleMode ? presets.filter((p) => !p.advanced_only) : [...presets]),
    [presets, simpleMode]
  );

  const [sourcePath, setSourcePath] = useState<string>(defaultSourcePath);
  const [selectedPresetId, setSelectedPresetId] = useState<string>(
    visiblePresets[0]?.id ?? FALLBACK_CONVERSION_PRESETS[0].id
  );
  const [options, setOptions] = useState<ConversionOptions>(DEFAULT_CONVERSION_OPTIONS);
  const [recipes, setRecipes] = useState<CompressionRecipe[]>([]);
  const [showLearnRow, setShowLearnRow] = useState<boolean>(!simpleMode);
  const [learnSourcePath, setLearnSourcePath] = useState<string>('');
  const [isLearningRecipe, setIsLearningRecipe] = useState<boolean>(false);

  const [inspection, setInspection] = useState<ModelInspection | null>(null);
  const [preflight, setPreflight] = useState<PreflightReport | null>(null);
  const [job, setJob] = useState<ConversionJob | null>(null);
  const [verification, setVerification] = useState<VerificationSummary | null>(null);

  const [isInspecting, setIsInspecting] = useState<boolean>(false);
  const [isPreflighting, setIsPreflighting] = useState<boolean>(false);
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [isVerifying, setIsVerifying] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const hasManualSourceEditRef = useRef<boolean>(false);
  const prevDefaultSourcePathRef = useRef<string>(defaultSourcePath);
  const preflightSeqRef = useRef<number>(0);
  const inspectSeqRef = useRef<number>(0);

  useEffect(() => {
    if (prevDefaultSourcePathRef.current === defaultSourcePath) return;
    prevDefaultSourcePathRef.current = defaultSourcePath;
    if (hasManualSourceEditRef.current) return;
    preflightSeqRef.current += 1;
    inspectSeqRef.current += 1;
    setSourcePath(defaultSourcePath);
    setInspection(null);
    setPreflight(null);
    setJob(null);
    setVerification(null);
    setErrorMessage(null);
    setIsPreflighting(false);
  }, [defaultSourcePath]);

  useEffect(() => {
    if (!visiblePresets.some((p) => p.id === selectedPresetId) && visiblePresets.length > 0) {
      setSelectedPresetId(visiblePresets[0].id);
    }
  }, [visiblePresets, selectedPresetId]);

  useEffect(() => {
    let active = true;
    const loadRecipes = async () => {
      try {
        const list = onListRecipes ? await onListRecipes() : await defaultListRecipes();
        if (active && Array.isArray(list)) {
          setRecipes(list);
        }
      } catch {
        // Non-blocking: recipe list remains optional
      }
    };
    void loadRecipes();
    return () => {
      active = false;
    };
  }, [onListRecipes]);

  const builtinRecipes = useMemo(() => recipes.filter((r) => r.builtin), [recipes]);
  const learnedRecipes = useMemo(() => recipes.filter((r) => !r.builtin), [recipes]);
  const selectedRecipe = useMemo<CompressionRecipe | undefined>(
    () => recipes.find((r) => r.id === options.recipe_id),
    [recipes, options.recipe_id]
  );

  const selectedPreset = useMemo<ConversionPreset | undefined>(
    () => visiblePresets.find((p) => p.id === selectedPresetId) ?? visiblePresets[0],
    [visiblePresets, selectedPresetId]
  );

  const buildRequest = useCallback(
    (preset: ConversionPreset, path: string, currentOptions: ConversionOptions): ConversionRequest => ({
      source_path: path.trim(),
      preset_id: preset.id,
      target_format: preset.target_format,
      quantization: preset.quantization,
      options: simpleMode
        ? {
            ...DEFAULT_CONVERSION_OPTIONS,
            allow_lossy: preset.default_lossy,
            base_model_path: preset.requires_lora ? currentOptions.base_model_path : '',
            recipe_id: currentOptions.recipe_id || '',
          }
        : currentOptions,
    }),
    [simpleMode]
  );

  const runPreflightCheck = useCallback(
    async (path: string, preset: ConversionPreset, currentOptions: ConversionOptions) => {
      if (!path.trim()) return;
      const seq = ++preflightSeqRef.current;
      setIsPreflighting(true);
      setErrorMessage(null);
      try {
        const req = buildRequest(preset, path, currentOptions);
        const report = onPreflight
          ? await onPreflight(req)
          : await defaultPreflight(req, t.ipcUnavailable);
        if (seq !== preflightSeqRef.current) return;
        setPreflight(report);
      } catch (err) {
        if (seq !== preflightSeqRef.current) return;
        setPreflight(null);
        setErrorMessage(getErrorMessage(err, t.unknownError));
      } finally {
        if (seq === preflightSeqRef.current) {
          setIsPreflighting(false);
        }
      }
    },
    [buildRequest, onPreflight, t.ipcUnavailable, t.unknownError]
  );

  const handleSourcePathChange = useCallback((nextPath: string) => {
    hasManualSourceEditRef.current = true;
    preflightSeqRef.current += 1;
    inspectSeqRef.current += 1;
    setSourcePath(nextPath);
    setInspection(null);
    setPreflight(null);
    setJob(null);
    setVerification(null);
    setErrorMessage(null);
    setIsPreflighting(false);
  }, []);

  const handleInspect = useCallback(async () => {
    const trimmed = sourcePath.trim();
    if (!trimmed) return;
    const seq = ++inspectSeqRef.current;
    setIsInspecting(true);
    setErrorMessage(null);
    try {
      const result = onInspect
        ? await onInspect(trimmed)
        : await defaultInspect(trimmed, t.ipcUnavailable);
      if (seq !== inspectSeqRef.current) return;
      setInspection(result);
      if (selectedPreset) {
        await runPreflightCheck(trimmed, selectedPreset, options);
      }
    } catch (err) {
      if (seq !== inspectSeqRef.current) return;
      setInspection(null);
      setPreflight(null);
      setErrorMessage(getErrorMessage(err, t.unknownError));
    } finally {
      if (seq === inspectSeqRef.current) {
        setIsInspecting(false);
      }
    }
  }, [
    onInspect,
    options,
    runPreflightCheck,
    selectedPreset,
    sourcePath,
    t.ipcUnavailable,
    t.unknownError,
  ]);

  const handleSelectPreset = useCallback(
    (preset: ConversionPreset) => {
      setSelectedPresetId(preset.id);
      const nextOptions: ConversionOptions = {
        ...options,
        allow_lossy: preset.default_lossy,
      };
      setOptions(nextOptions);
      if (sourcePath.trim() && inspection) {
        void runPreflightCheck(sourcePath, preset, nextOptions);
      }
    },
    [inspection, options, runPreflightCheck, sourcePath]
  );

  const updateOptionsAndPreflight = useCallback(
    (patch: Partial<ConversionOptions>) => {
      const nextExperts =
        patch.num_experts !== undefined
          ? Math.max(2, Math.min(64, patch.num_experts))
          : options.num_experts;
      const candidateTopK = patch.top_k !== undefined ? patch.top_k : options.top_k;
      const nextTopK = Math.max(1, Math.min(nextExperts, candidateTopK));
      const nextOptions: ConversionOptions = {
        ...options,
        ...patch,
        num_experts: nextExperts,
        top_k: nextTopK,
      };
      setOptions(nextOptions);
      if (sourcePath.trim() && inspection && selectedPreset) {
        void runPreflightCheck(sourcePath, selectedPreset, nextOptions);
      }
    },
    [inspection, options, runPreflightCheck, selectedPreset, sourcePath]
  );

  const handleLearnRecipe = useCallback(async () => {
    const trimmed = learnSourcePath.trim();
    if (!trimmed) return;
    setIsLearningRecipe(true);
    setErrorMessage(null);
    try {
      const learned = onLearnRecipe
        ? await onLearnRecipe(trimmed)
        : await defaultLearnRecipe(trimmed);
      const refreshed = onListRecipes ? await onListRecipes() : await defaultListRecipes();
      const merged = Array.isArray(refreshed) ? [...refreshed] : [];
      if (learned.recipe && !merged.some((r) => r.id === learned.recipe.id)) {
        merged.push(learned.recipe);
      }
      setRecipes(merged);
      if (learned.recipe?.id) {
        updateOptionsAndPreflight({ recipe_id: learned.recipe.id });
      }
      setLearnSourcePath('');
    } catch (err) {
      setErrorMessage(getErrorMessage(err, t.unknownError));
    } finally {
      setIsLearningRecipe(false);
    }
  }, [
    learnSourcePath,
    onLearnRecipe,
    onListRecipes,
    t.unknownError,
    updateOptionsAndPreflight,
  ]);

  const handleVerify = useCallback(
    async (outputPath: string, jobId?: string) => {
      if (!outputPath.trim()) return;
      setIsVerifying(true);
      setErrorMessage(null);
      try {
        const summary = onVerify
          ? await onVerify(outputPath, jobId)
          : await defaultVerify(outputPath, jobId, t.ipcUnavailable);
        setVerification(summary);
      } catch (err) {
        setErrorMessage(getErrorMessage(err, t.unknownError));
      } finally {
        setIsVerifying(false);
      }
    },
    [onVerify, t.ipcUnavailable, t.unknownError]
  );

  const handleConvert = useCallback(async () => {
    if (!selectedPreset || !sourcePath.trim()) return;
    setIsRunning(true);
    setErrorMessage(null);
    setVerification(null);
    try {
      const req = buildRequest(selectedPreset, sourcePath, options);
      const createdJob = onRun ? await onRun(req) : await defaultRun(req, t.ipcUnavailable);
      setJob(createdJob);
      if (createdJob.status === 'completed' && createdJob.output_path) {
        await handleVerify(createdJob.output_path, createdJob.job_id);
      } else if (createdJob.error) {
        setErrorMessage(createdJob.error);
      }
    } catch (err) {
      setErrorMessage(getErrorMessage(err, t.unknownError));
    } finally {
      setIsRunning(false);
    }
  }, [
    buildRequest,
    handleVerify,
    onRun,
    options,
    selectedPreset,
    sourcePath,
    t.ipcUnavailable,
    t.unknownError,
  ]);

  const canConvert =
    sourcePath.trim().length > 0 &&
    Boolean(selectedPreset) &&
    !isRunning &&
    !isInspecting &&
    !isPreflighting &&
    (preflight ? preflight.ready : true);

  return (
    <section style={styles.root} aria-label={t.title}>
      <div style={styles.header}>
        <h2 style={styles.title}>{t.title}</h2>
      </div>

      <div style={styles.row}>
        <input
          type="text"
          value={sourcePath}
          onChange={(e) => handleSourcePathChange(e.target.value)}
          placeholder={t.sourcePlaceholder}
          style={styles.input}
          aria-label={t.sourcePlaceholder}
        />
        <button
          type="button"
          onClick={() => void handleInspect()}
          disabled={!sourcePath.trim() || isInspecting}
          style={{
            ...styles.button,
            ...(!sourcePath.trim() || isInspecting ? styles.disabledButton : {}),
          }}
        >
          {isInspecting ? t.inspecting : t.inspect}
        </button>
      </div>

      {inspection && (
        <div style={styles.badgeRow} data-testid="inspection-badges">
          <span style={styles.badge}>{inspection.format.toUpperCase()}</span>
          <span style={styles.badge}>{formatBytes(inspection.size_bytes)}</span>
          <span style={styles.badge}>{inspection.architecture}</span>
        </div>
      )}

      <div style={styles.presetGrid} role="group" aria-label={t.presets}>
        {visiblePresets.map((preset) => {
          const active = preset.id === selectedPreset?.id;
          return (
            <button
              key={preset.id}
              type="button"
              onClick={() => handleSelectPreset(preset)}
              aria-pressed={active}
              style={{
                ...styles.presetButton,
                ...(active ? styles.presetButtonActive : {}),
              }}
            >
              {preset.label}
            </button>
          );
        })}
      </div>

      {selectedPreset?.requires_lora && (
        <div style={styles.row}>
          <input
            type="text"
            value={options.base_model_path ?? ''}
            onChange={(e) => updateOptionsAndPreflight({ base_model_path: e.target.value })}
            placeholder={t.baseModelPlaceholder}
            aria-label={t.baseModelPlaceholder}
            data-testid="base-model-path-input"
            style={styles.compactInput}
          />
        </div>
      )}

      <div style={styles.row} data-testid="recipe-selector-row">
        <label htmlFor="mc-recipe-select" style={styles.label}>
          {t.recipe}
        </label>
        <select
          id="mc-recipe-select"
          aria-label={t.recipe}
          value={options.recipe_id ?? ''}
          onChange={(e) => updateOptionsAndPreflight({ recipe_id: e.target.value })}
          style={{ ...styles.compactInput, flex: 1 }}
        >
          <option value="">{t.recipeNone}</option>
          {builtinRecipes.length > 0 && (
            <optgroup label={t.recipeBuiltinGroup}>
              {builtinRecipes.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name}
                </option>
              ))}
            </optgroup>
          )}
          {learnedRecipes.length > 0 && (
            <optgroup label={t.recipeLearnedGroup}>
              {learnedRecipes.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name}
                </option>
              ))}
            </optgroup>
          )}
        </select>
        {selectedRecipe && (
          <span style={styles.badge} data-testid="recipe-summary-badge">
            {formatRecipeBadge(selectedRecipe, t.rulesUnit)}
          </span>
        )}
        <button
          type="button"
          onClick={() => setShowLearnRow((prev) => !prev)}
          style={{ ...styles.button, height: 30, fontSize: 12 }}
          data-testid="toggle-learn-recipe-btn"
        >
          {t.learnFromModel}
        </button>
      </div>

      {showLearnRow && (
        <div style={styles.row} data-testid="learn-recipe-row">
          <input
            type="text"
            value={learnSourcePath}
            onChange={(e) => setLearnSourcePath(e.target.value)}
            placeholder={t.learnSourcePlaceholder}
            aria-label={t.learnFromModel}
            data-testid="learn-recipe-input"
            style={{ ...styles.compactInput, flex: 1 }}
          />
          <button
            type="button"
            onClick={() => void handleLearnRecipe()}
            disabled={!learnSourcePath.trim() || isLearningRecipe}
            data-testid="learn-recipe-submit"
            style={{
              ...styles.button,
              height: 30,
              fontSize: 12,
              ...(!learnSourcePath.trim() || isLearningRecipe ? styles.disabledButton : {}),
            }}
          >
            {isLearningRecipe ? t.learning : t.learn}
          </button>
        </div>
      )}

      {!simpleMode && (
        <div style={styles.advancedBox} aria-label={t.advancedOptions}>
          <label style={styles.checkboxLabel}>
            <input
              type="checkbox"
              checked={options.imatrix}
              onChange={(e) => updateOptionsAndPreflight({ imatrix: e.target.checked })}
            />
            <span>{t.imatrix}</span>
          </label>

          <label style={styles.checkboxLabel}>
            <input
              type="checkbox"
              checked={options.allow_lossy}
              onChange={(e) => updateOptionsAndPreflight({ allow_lossy: e.target.checked })}
            />
            <span>{t.allowLossy}</span>
          </label>

          <div style={styles.field}>
            <label htmlFor="mc-group-size" style={styles.label}>
              {t.groupSize}
            </label>
            <select
              id="mc-group-size"
              value={options.group_size}
              onChange={(e) =>
                updateOptionsAndPreflight({
                  group_size: Number(e.target.value) as 32 | 64 | 128,
                })
              }
              style={styles.compactInput}
            >
              <option value={32}>32</option>
              <option value={64}>64</option>
              <option value={128}>128</option>
            </select>
          </div>

          <div style={styles.field}>
            <label htmlFor="mc-num-experts" style={styles.label}>
              {t.numExperts}
            </label>
            <input
              id="mc-num-experts"
              type="number"
              min={2}
              max={64}
              value={options.num_experts}
              onChange={(e) =>
                updateOptionsAndPreflight({
                  num_experts: Math.max(2, Number(e.target.value) || 2),
                })
              }
              style={styles.compactInput}
            />
          </div>

          <div style={styles.field}>
            <label htmlFor="mc-top-k" style={styles.label}>
              {t.topK}
            </label>
            <input
              id="mc-top-k"
              type="number"
              min={1}
              max={options.num_experts}
              value={options.top_k}
              onChange={(e) =>
                updateOptionsAndPreflight({
                  top_k: Math.max(1, Number(e.target.value) || 1),
                })
              }
              style={styles.compactInput}
            />
          </div>
        </div>
      )}

      {(isPreflighting || preflight) && (
        <div style={styles.issueList} data-testid="preflight-section">
          <div style={styles.badgeRow} data-testid="preflight-badges">
            {isPreflighting ? (
              <span style={styles.badge}>{t.checking}</span>
            ) : (
              preflight && (
                <>
                  <span style={{ ...styles.badge, ...getStatusTone(preflight.disk_ok) }}>
                    {t.disk}: {formatBytes(preflight.disk_free_bytes)} /{' '}
                    {formatBytes(preflight.disk_required_bytes)}
                  </span>
                  <span style={{ ...styles.badge, ...getStatusTone(preflight.ram_ok) }}>
                    {t.ram}: {formatBytes(preflight.ram_available_bytes)} /{' '}
                    {formatBytes(preflight.ram_required_bytes)}
                  </span>
                  <span style={{ ...styles.badge, ...getStatusTone(preflight.ready) }}>
                    {preflight.ready ? t.ready : t.blocked}
                  </span>
                </>
              )
            )}
          </div>

          {!isPreflighting && preflight && preflight.errors.length > 0 && (
            <div style={styles.issueList} data-testid="preflight-errors" role="alert">
              {preflight.errors.map((err, idx) => (
                <div key={`err-${idx}`} style={styles.issueError}>
                  {err}
                </div>
              ))}
            </div>
          )}

          {!isPreflighting && preflight && preflight.warnings.length > 0 && (
            <div style={styles.issueList} data-testid="preflight-warnings">
              {preflight.warnings.map((warn, idx) => (
                <div key={`warn-${idx}`} style={styles.issueWarn}>
                  {warn}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {errorMessage && (
        <div style={styles.errorBanner} role="alert">
          {errorMessage}
        </div>
      )}

      <button
        type="button"
        onClick={() => void handleConvert()}
        disabled={!canConvert}
        style={{
          ...styles.primaryButton,
          ...(!canConvert ? styles.disabledButton : {}),
        }}
      >
        {isRunning ? t.converting : t.convert}
      </button>

      {job && (
        <div style={styles.resultCard} data-testid="conversion-result">
          <div style={styles.resultRow}>
            <strong>{t.result}</strong>
            <div style={styles.badgeRow}>
              {(job.metadata?.needs_healing || job.needs_healing) && (
                <span
                  data-testid="needs-healing-badge"
                  style={{
                    ...styles.badge,
                    ...getVerificationTone('WARN'),
                  }}
                >
                  NEEDS_HEALING
                </span>
              )}
              {(job.metadata?.quality_verdict || job.quality_verdict) && (
                <span style={styles.badge} data-testid="quality-verdict-badge">
                  {job.metadata?.quality_verdict ?? job.quality_verdict}
                </span>
              )}
              {verification ? (
                <span
                  style={{
                    ...styles.badge,
                    ...getVerificationTone(verification.status),
                  }}
                >
                  {verification.status}
                </span>
              ) : (
                <button
                  type="button"
                  onClick={() => void handleVerify(job.output_path, job.job_id)}
                  disabled={isVerifying || !job.output_path}
                  style={{
                    ...styles.button,
                    height: 26,
                    fontSize: 12,
                    ...(isVerifying || !job.output_path ? styles.disabledButton : {}),
                  }}
                >
                  {isVerifying ? t.verifying : t.verify}
                </button>
              )}
            </div>
          </div>

          <div style={styles.resultRow}>
            <span>{t.outputPath}</span>
            <span style={styles.codeText}>{job.output_path}</span>
          </div>

          <div style={styles.resultRow}>
            <span>{t.outputSize}</span>
            <span style={styles.badge}>{formatBytes(job.output_size_bytes)}</span>
          </div>

          {verification && verification.issues.length > 0 && (
            <div style={styles.issueList} data-testid="verification-issues">
              {verification.issues.map((issue, idx) => (
                <div
                  key={`verify-issue-${idx}`}
                  style={verification.status === 'WARN' ? styles.issueWarn : styles.issueError}
                >
                  {issue}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      <FormatSpecDesigner lang={locale === 'en' ? 'en' : 'vi'} sourcePath={sourcePath} />
    </section>
  );
};

export default ModelConverterPanel;