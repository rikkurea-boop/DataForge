import { useId, useMemo, useState, type CSSProperties } from "react";
import {
  getMergeStackCopy,
  type ForgeImpactVerdictId,
  type MergeMethodId,
  type MergeStackLocale,
} from "./mergeStackCopy";

export const MERGE_STACK_METHODS: readonly MergeMethodId[] = [
  "tsv_m",
  "iso_c",
  "ties",
  "dare",
  "laser",
] as const;

export interface MergeStackStepModel {
  step_id: string;
  method: MergeMethodId;
  enabled: boolean;
  target_tensors: string[];
  alpha: number;
  scale: number;
  k_per_task: number | null;
  density: number;
  drop_rate: number;
  seed: number;
  keep_ratio: number;
  target_rank: number | null;
}

export interface TensorDiffMetricsJson {
  tensor_name: string;
  before_frobenius_norm: number;
  after_frobenius_norm: number;
  delta_frobenius_norm: number;
  relative_change: number;
  effective_rank_before: number;
  effective_rank_after: number;
  max_abs_diff: number;
}

export interface SurgeryCheckResultJson {
  allowed: boolean;
  tensor_name: string;
  model_family: string;
  operation: string;
  matched_rule: string | null;
  reason: string;
}

export interface MergeStackPreviewJson {
  schema: string;
  family: string;
  cumulative_diffs: TensorDiffMetricsJson[];
  blocked_tensors: SurgeryCheckResultJson[];
  before_digest: string;
  after_digest: string;
  has_policy_blocks: boolean;
}

export interface StackSnapshotSummary {
  snapshot_id: string;
  stack_id: string;
  created_at: string;
  actor: string;
  content_digest: string;
  tensor_names: string[];
}

export type ExportGateReasonCode =
  | "EXPORT_ALLOWED"
  | "IMPACT_FAIL"
  | "IMPACT_STALE"
  | "IMPACT_INCONCLUSIVE"
  | "IMPACT_MISSING"
  | "DIGEST_MISMATCH"
  | "CURRENT_DIGEST_MISSING"
  | "EVALUATED_DIGEST_MISSING";

export interface ExportGateEvaluation {
  allowed: boolean;
  reasonCode: ExportGateReasonCode;
}

export interface MergeStackPanelProps {
  locale: MergeStackLocale;
  stackId: string;
  family?: string;
  steps?: MergeStackStepModel[];
  preview?: MergeStackPreviewJson | null;
  impactVerdict?: ForgeImpactVerdictId;
  currentDigest?: string;
  evaluatedDigest?: string | null;
  snapshots?: StackSnapshotSummary[];
  busy?: boolean;
  onStepsChange?: (nextSteps: MergeStackStepModel[]) => void;
  onPreview?: (steps: MergeStackStepModel[]) => void;
  onExportGguf?: (stackId: string, digest: string) => void;
  onUndoSnapshot?: (snapshotId: string) => void;
}

export function evaluateExportGateClient(
  impactVerdict: ForgeImpactVerdictId,
  currentDigest?: string | null,
  evaluatedDigest?: string | null,
): ExportGateEvaluation {
  const cleanCurrent = currentDigest?.trim() ?? "";
  const cleanEvaluated = evaluatedDigest?.trim() ?? "";
  if (!cleanCurrent) {
    return { allowed: false, reasonCode: "CURRENT_DIGEST_MISSING" };
  }
  if (impactVerdict !== "PASS") {
    const map: Record<Exclude<ForgeImpactVerdictId, "PASS">, ExportGateReasonCode> = {
      FAIL: "IMPACT_FAIL",
      STALE: "IMPACT_STALE",
      INCONCLUSIVE: "IMPACT_INCONCLUSIVE",
      MISSING: "IMPACT_MISSING",
    };
    return { allowed: false, reasonCode: map[impactVerdict] };
  }
  if (!cleanEvaluated) {
    return { allowed: false, reasonCode: "EVALUATED_DIGEST_MISSING" };
  }
  if (cleanEvaluated !== cleanCurrent) {
    return { allowed: false, reasonCode: "DIGEST_MISMATCH" };
  }
  return { allowed: true, reasonCode: "EXPORT_ALLOWED" };
}

function createDefaultStep(method: MergeMethodId, existingSteps: readonly MergeStackStepModel[]): MergeStackStepModel {
  const existingIds = new Set(existingSteps.map((step) => step.step_id));
  let seq = existingSteps.length + 1;
  while (existingIds.has(`step-${seq}-${method}`)) {
    seq += 1;
  }
  return {
    step_id: `step-${seq}-${method}`,
    method,
    enabled: true,
    target_tensors: [],
    alpha: 1.0,
    scale: 1.0,
    k_per_task: method === "tsv_m" ? 2 : null,
    density: 0.5,
    drop_rate: 0.3,
    seed: 0,
    keep_ratio: 0.8,
    target_rank: method === "laser" ? 8 : null,
  };
}

function shortDigest(value?: string | null): string {
  const trimmed = value?.trim();
  if (!trimmed) return "—";
  const bare = trimmed.startsWith("sha256:") ? trimmed.slice(7) : trimmed;
  return bare.length > 12 ? `${bare.slice(0, 12)}…` : bare;
}

function formatNum(value: number, digits = 3): string {
  return Number.isFinite(value) ? value.toFixed(digits) : "—";
}

function formatPercent(value: number): string {
  return Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "—";
}

function verdictPalette(verdict: ForgeImpactVerdictId): { border: string; color: string; bg: string } {
  switch (verdict) {
    case "PASS":
      return {
        border: "var(--success-strong, #1a6e34)",
        color: "var(--success-strong, #1a6e34)",
        bg: "var(--diff-ins-bg, rgba(26, 110, 52, 0.14))",
      };
    case "FAIL":
      return {
        border: "var(--danger-strong, #b3261e)",
        color: "var(--danger-strong, #b3261e)",
        bg: "var(--diff-del-bg, rgba(179, 38, 30, 0.14))",
      };
    case "STALE":
    case "INCONCLUSIVE":
      return {
        border: "var(--warning-strong, #8c5200)",
        color: "var(--warning-strong, #8c5200)",
        bg: "var(--colab-amber-soft, rgba(140, 82, 0, 0.10))",
      };
    default:
      return {
        border: "var(--line-strong, #9c9484)",
        color: "var(--text-secondary, #3a362f)",
        bg: "var(--surface-subtle, #f3f0e8)",
      };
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
  gap: "12px",
  padding: "14px",
  borderRadius: "10px",
  border: "1px solid var(--line, #c8c2b6)",
  background: "var(--surface-elevated, #ffffff)",
  color: "var(--text-primary, #1d1b18)",
};

const rowWrap: CSSProperties = {
  ...wrapBox,
  display: "flex",
  flexWrap: "wrap",
  alignItems: "center",
  justifyContent: "space-between",
  gap: "8px",
};

const pillBase: CSSProperties = {
  display: "inline-flex",
  alignItems: "center",
  gap: "4px",
  padding: "2px 8px",
  borderRadius: "999px",
  fontSize: "12px",
  fontWeight: 600,
  border: "1px solid var(--line-strong, #9c9484)",
  background: "var(--surface-subtle, #f3f0e8)",
  color: "var(--text-primary, #1d1b18)",
  whiteSpace: "nowrap",
};

const buttonStyle: CSSProperties = {
  padding: "5px 10px",
  borderRadius: "6px",
  border: "1px solid var(--line-strong, #9c9484)",
  background: "var(--surface-subtle, #f3f0e8)",
  color: "var(--text-primary, #1d1b18)",
  fontSize: "12px",
  fontWeight: 500,
  cursor: "pointer",
};

const inputStyle: CSSProperties = {
  boxSizing: "border-box",
  width: "100%",
  minWidth: 0,
  padding: "4px 8px",
  borderRadius: "6px",
  border: "1px solid var(--line, #c8c2b6)",
  background: "var(--surface, #fcfbf7)",
  color: "var(--text-primary, #1d1b18)",
  fontSize: "12px",
};

const thTdBase: CSSProperties = {
  padding: "6px 8px",
  borderBottom: "1px solid var(--line-soft, #dcd6ca)",
  textAlign: "left",
  fontSize: "12px",
  verticalAlign: "middle",
  whiteSpace: "nowrap",
};

export function MergeStackPanel({
  locale,
  stackId,
  family = "llm",
  steps: controlledSteps,
  preview = null,
  impactVerdict = "MISSING",
  currentDigest,
  evaluatedDigest = null,
  snapshots = [],
  busy = false,
  onStepsChange,
  onPreview,
  onExportGguf,
  onUndoSnapshot,
}: MergeStackPanelProps) {
  const copy = useMemo(() => getMergeStackCopy(locale), [locale]);
  const panelId = useId();
  const [localSteps, setLocalSteps] = useState<MergeStackStepModel[]>(() => controlledSteps ?? []);
  const [newMethod, setNewMethod] = useState<MergeMethodId>("tsv_m");
  const [confirmSnapshotId, setConfirmSnapshotId] = useState<string | null>(null);

  const activeSteps = controlledSteps ?? localSteps;
  const effectiveDigest = currentDigest ?? preview?.after_digest ?? "";
  const gate = useMemo(
    () => evaluateExportGateClient(impactVerdict, effectiveDigest, evaluatedDigest),
    [impactVerdict, effectiveDigest, evaluatedDigest],
  );
  const verdictStyle = verdictPalette(impactVerdict);

  const blockedByTensor = useMemo(() => {
    const map = new Map<string, SurgeryCheckResultJson>();
    for (const item of preview?.blocked_tensors ?? []) {
      map.set(item.tensor_name, item);
    }
    return map;
  }, [preview]);

  function commitSteps(next: MergeStackStepModel[]) {
    if (!controlledSteps) {
      setLocalSteps(next);
    }
    onStepsChange?.(next);
  }

  function addStep() {
    commitSteps([...activeSteps, createDefaultStep(newMethod, activeSteps)]);
  }

  function updateStep(index: number, patch: Partial<MergeStackStepModel>) {
    const next = activeSteps.map((step, i) => (i === index ? { ...step, ...patch } : step));
    commitSteps(next);
  }

  function removeStep(index: number) {
    commitSteps(activeSteps.filter((_, i) => i !== index));
  }

  function moveStep(index: number, delta: -1 | 1) {
    const target = index + delta;
    if (target < 0 || target >= activeSteps.length) return;
    const next = [...activeSteps];
    const [item] = next.splice(index, 1);
    next.splice(target, 0, item);
    commitSteps(next);
  }

  const diffRows = preview?.cumulative_diffs ?? [];
  const blockedOnlyRows = (preview?.blocked_tensors ?? []).filter(
    (item) => !diffRows.some((d) => d.tensor_name === item.tensor_name),
  );

  return (
    <section
      aria-label={copy.regionLabel}
      data-testid="merge-stack-panel"
      style={{ ...wrapBox, display: "flex", flexDirection: "column", gap: "14px" }}
    >
      {/* Header */}
      <div style={cardStyle}>
        <div style={rowWrap}>
          <div style={{ ...wrapBox, display: "flex", flexDirection: "column", gap: "4px" }}>
            <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "8px" }}>
              <h2 style={{ margin: 0, fontSize: "16px", fontWeight: 700 }}>{copy.title}</h2>
              <span style={pillBase}>{copy.stackBadge}</span>
              <span style={pillBase}>{`${copy.familyLabel}: ${family}`}</span>
            </div>
            <p style={{ margin: 0, fontSize: "12px", opacity: 0.8 }}>{copy.subtitle}</p>
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "8px" }}>
            <label htmlFor={`${panelId}-add-method`} style={{ fontSize: "12px", opacity: 0.85 }}>
              {copy.addStepHeading}
            </label>
            <select
              id={`${panelId}-add-method`}
              data-testid="merge-stack-add-method"
              value={newMethod}
              disabled={busy}
              onChange={(ev) => setNewMethod(ev.target.value as MergeMethodId)}
              style={{ ...inputStyle, width: "auto" }}
            >
              {MERGE_STACK_METHODS.map((method) => (
                <option key={method} value={method}>
                  {copy.methods[method].label}
                </option>
              ))}
            </select>
            <button
              type="button"
              data-testid="merge-stack-add-step"
              disabled={busy}
              onClick={addStep}
              style={buttonStyle}
            >
              {copy.addStepButton}
            </button>
          </div>
        </div>

        {/* Ordered steps */}
        {activeSteps.length === 0 ? (
          <p data-testid="merge-stack-empty" style={{ margin: 0, fontSize: "12px", opacity: 0.75 }}>
            {copy.emptySteps}
          </p>
        ) : (
          <div style={{ ...wrapBox, display: "flex", flexDirection: "column", gap: "10px" }}>
            {activeSteps.map((step, index) => {
              const stepKey = `${panelId}-step-${index}`;
              return (
                <div
                  key={step.step_id}
                  data-testid={`merge-stack-step-${step.step_id}`}
                  style={{
                    ...wrapBox,
                    display: "flex",
                    flexDirection: "column",
                    gap: "8px",
                    padding: "10px",
                    borderRadius: "8px",
                    border: "1px solid var(--line, #c8c2b6)",
                    opacity: step.enabled ? 1 : 0.62,
                  }}
                >
                  <div style={rowWrap}>
                    <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "8px" }}>
                      <span style={{ ...pillBase, fontFamily: "monospace" }}>#{index + 1}</span>
                      <strong style={{ fontSize: "13px" }}>{copy.methods[step.method].label}</strong>
                      <span style={{ fontSize: "11px", opacity: 0.75 }}>
                        {copy.methods[step.method].description}
                      </span>
                    </div>
                    <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "6px" }}>
                      <button
                        type="button"
                        data-testid={`merge-stack-toggle-${step.step_id}`}
                        aria-pressed={step.enabled}
                        disabled={busy}
                        onClick={() => updateStep(index, { enabled: !step.enabled })}
                        style={buttonStyle}
                      >
                        {step.enabled ? copy.stepEnabledLabel : copy.stepDisabledLabel}
                      </button>
                      <button
                        type="button"
                        data-testid={`merge-stack-up-${step.step_id}`}
                        aria-label={`${copy.moveUpLabel} #${index + 1}`}
                        disabled={busy || index === 0}
                        onClick={() => moveStep(index, -1)}
                        style={{ ...buttonStyle, opacity: index === 0 ? 0.45 : 1 }}
                      >
                        ↑
                      </button>
                      <button
                        type="button"
                        data-testid={`merge-stack-down-${step.step_id}`}
                        aria-label={`${copy.moveDownLabel} #${index + 1}`}
                        disabled={busy || index === activeSteps.length - 1}
                        onClick={() => moveStep(index, 1)}
                        style={{ ...buttonStyle, opacity: index === activeSteps.length - 1 ? 0.45 : 1 }}
                      >
                        ↓
                      </button>
                      <button
                        type="button"
                        data-testid={`merge-stack-remove-${step.step_id}`}
                        aria-label={`${copy.removeStepLabel} #${index + 1}`}
                        disabled={busy}
                        onClick={() => removeStep(index)}
                        style={buttonStyle}
                      >
                        ×
                      </button>
                    </div>
                  </div>

                  {/* Parameters grid (wrapping responsive) */}
                  <div
                    style={{
                      ...wrapBox,
                      display: "grid",
                      gridTemplateColumns: "repeat(auto-fit, minmax(115px, 1fr))",
                      gap: "8px",
                    }}
                  >
                    <label htmlFor={`${stepKey}-alpha`} style={{ display: "flex", flexDirection: "column", gap: "2px", fontSize: "11px" }}>
                      {copy.params.alpha}
                      <input
                        id={`${stepKey}-alpha`}
                        type="number"
                        step="0.05"
                        value={step.alpha}
                        disabled={busy}
                        onChange={(ev) => updateStep(index, { alpha: Number(ev.target.value) })}
                        style={inputStyle}
                      />
                    </label>
                    <label htmlFor={`${stepKey}-scale`} style={{ display: "flex", flexDirection: "column", gap: "2px", fontSize: "11px" }}>
                      {copy.params.scale}
                      <input
                        id={`${stepKey}-scale`}
                        type="number"
                        step="0.05"
                        value={step.scale}
                        disabled={busy}
                        onChange={(ev) => updateStep(index, { scale: Number(ev.target.value) })}
                        style={inputStyle}
                      />
                    </label>
                    {step.method === "tsv_m" && (
                      <label htmlFor={`${stepKey}-k`} style={{ display: "flex", flexDirection: "column", gap: "2px", fontSize: "11px" }}>
                        {copy.params.k_per_task}
                        <input
                          id={`${stepKey}-k`}
                          type="number"
                          min="1"
                          step="1"
                          value={step.k_per_task ?? ""}
                          disabled={busy}
                          onChange={(ev) =>
                            updateStep(index, {
                              k_per_task: ev.target.value ? Math.max(1, Math.round(Number(ev.target.value))) : null,
                            })
                          }
                          style={inputStyle}
                        />
                      </label>
                    )}
                    {step.method === "ties" && (
                      <label htmlFor={`${stepKey}-density`} style={{ display: "flex", flexDirection: "column", gap: "2px", fontSize: "11px" }}>
                        {copy.params.density}
                        <input
                          id={`${stepKey}-density`}
                          type="number"
                          min="0"
                          max="1"
                          step="0.05"
                          value={step.density}
                          disabled={busy}
                          onChange={(ev) => updateStep(index, { density: Number(ev.target.value) })}
                          style={inputStyle}
                        />
                      </label>
                    )}
                    {step.method === "dare" && (
                      <>
                        <label htmlFor={`${stepKey}-drop`} style={{ display: "flex", flexDirection: "column", gap: "2px", fontSize: "11px" }}>
                          {copy.params.drop_rate}
                          <input
                            id={`${stepKey}-drop`}
                            type="number"
                            min="0"
                            max="0.99"
                            step="0.05"
                            value={step.drop_rate}
                            disabled={busy}
                            onChange={(ev) => updateStep(index, { drop_rate: Number(ev.target.value) })}
                            style={inputStyle}
                          />
                        </label>
                        <label htmlFor={`${stepKey}-seed`} style={{ display: "flex", flexDirection: "column", gap: "2px", fontSize: "11px" }}>
                          {copy.params.seed}
                          <input
                            id={`${stepKey}-seed`}
                            type="number"
                            step="1"
                            value={step.seed}
                            disabled={busy}
                            onChange={(ev) => updateStep(index, { seed: Math.round(Number(ev.target.value) || 0) })}
                            style={inputStyle}
                          />
                        </label>
                      </>
                    )}
                    {step.method === "laser" && (
                      <>
                        <label htmlFor={`${stepKey}-keep`} style={{ display: "flex", flexDirection: "column", gap: "2px", fontSize: "11px" }}>
                          {copy.params.keep_ratio}
                          <input
                            id={`${stepKey}-keep`}
                            type="number"
                            min="0"
                            max="1"
                            step="0.05"
                            value={step.keep_ratio}
                            disabled={busy}
                            onChange={(ev) => updateStep(index, { keep_ratio: Number(ev.target.value) })}
                            style={inputStyle}
                          />
                        </label>
                        <label htmlFor={`${stepKey}-rank`} style={{ display: "flex", flexDirection: "column", gap: "2px", fontSize: "11px" }}>
                          {copy.params.target_rank}
                          <input
                            id={`${stepKey}-rank`}
                            type="number"
                            min="0"
                            step="1"
                            value={step.target_rank ?? ""}
                            disabled={busy}
                            onChange={(ev) =>
                              updateStep(index, {
                                target_rank: ev.target.value === "" ? null : Math.max(0, Math.round(Number(ev.target.value))),
                              })
                            }
                            style={inputStyle}
                          />
                        </label>
                      </>
                    )}
                  </div>

                  <label htmlFor={`${stepKey}-targets`} style={{ display: "flex", flexDirection: "column", gap: "2px", fontSize: "11px" }}>
                    <span>{copy.targetsLabel}</span>
                    <input
                      id={`${stepKey}-targets`}
                      type="text"
                      placeholder={copy.targetsPlaceholder}
                      value={step.target_tensors.join(", ")}
                      disabled={busy}
                      onChange={(ev) =>
                        updateStep(index, {
                          target_tensors: ev.target.value
                            .split(",")
                            .map((s) => s.trim())
                            .filter(Boolean),
                        })
                      }
                      style={inputStyle}
                    />
                    <span style={{ opacity: 0.65 }}>{copy.targetsHint}</span>
                  </label>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Preview Diff (Norm / Rank) + Policy Blocks */}
      <div style={cardStyle}>
        <div style={rowWrap}>
          <div style={{ display: "flex", flexDirection: "column", gap: "2px" }}>
            <h3 style={{ margin: 0, fontSize: "14px", fontWeight: 600 }}>{copy.previewTitle}</h3>
            <span style={{ fontSize: "12px", opacity: 0.78 }}>{copy.previewSubtitle}</span>
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "8px" }}>
            <span style={{ fontSize: "12px", fontFamily: "monospace", opacity: 0.85 }}>
              {`${copy.digestLabel}: ${shortDigest(effectiveDigest)}`}
            </span>
            {onPreview && (
              <button
                type="button"
                data-testid="merge-stack-preview-btn"
                disabled={busy}
                onClick={() => onPreview(activeSteps)}
                style={buttonStyle}
              >
                {copy.previewButton}
              </button>
            )}
          </div>
        </div>

        {preview?.has_policy_blocks && preview.blocked_tensors.length > 0 && (
          <div
            role="alert"
            data-testid="merge-stack-policy-alert"
            style={{
              ...wrapBox,
              padding: "10px",
              borderRadius: "8px",
              border: "1px solid var(--danger-strong, #b3261e)",
              background: "var(--diff-del-bg, rgba(179, 38, 30, 0.14))",
              color: "var(--text-primary, #1d1b18)",
              fontSize: "12px",
              display: "flex",
              flexDirection: "column",
              gap: "6px",
            }}
          >
            <strong>{copy.policyAlertTitle}</strong>
            <span>{copy.policyAlertBody}</span>
            <div style={{ display: "flex", flexWrap: "wrap", gap: "6px" }}>
              {preview.blocked_tensors.map((item) => (
                <span
                  key={`${item.tensor_name}-${item.matched_rule ?? "blocked"}`}
                  data-testid={`policy-blocked-badge-${item.tensor_name}`}
                  style={{
                    ...pillBase,
                    borderColor: "var(--danger-strong, #b3261e)",
                    color: "var(--danger-strong, #b3261e)",
                    background: "var(--surface-elevated, #ffffff)",
                  }}
                >
                  {`${copy.policyBlockedBadge}: ${item.tensor_name} (${item.matched_rule ?? item.operation})`}
                </span>
              ))}
            </div>
          </div>
        )}

        {diffRows.length === 0 && blockedOnlyRows.length === 0 ? (
          <p style={{ margin: 0, fontSize: "12px", opacity: 0.75 }}>{copy.noPreviewData}</p>
        ) : (
          <div data-testid="merge-stack-diff-scroll" style={{ width: "100%", maxWidth: "100%", overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", minWidth: "680px" }}>
              <thead>
                <tr>
                  <th style={thTdBase}>{copy.diffColumns.tensor}</th>
                  <th style={thTdBase}>{copy.diffColumns.normBefore}</th>
                  <th style={thTdBase}>{copy.diffColumns.normAfter}</th>
                  <th style={thTdBase}>{copy.diffColumns.deltaNorm}</th>
                  <th style={thTdBase}>{copy.diffColumns.relativeChange}</th>
                  <th style={thTdBase}>{copy.diffColumns.rankBefore}</th>
                  <th style={thTdBase}>{copy.diffColumns.rankAfter}</th>
                  <th style={thTdBase}>{copy.diffColumns.maxAbsDiff}</th>
                  <th style={thTdBase}>{copy.diffColumns.status}</th>
                </tr>
              </thead>
              <tbody>
                {diffRows.map((row) => {
                  const blocked = blockedByTensor.get(row.tensor_name);
                  return (
                    <tr key={row.tensor_name}>
                      <td style={{ ...thTdBase, fontFamily: "monospace", whiteSpace: "nowrap", overflowWrap: "normal" }}>{row.tensor_name}</td>
                      <td style={thTdBase}>{formatNum(row.before_frobenius_norm)}</td>
                      <td style={thTdBase}>{formatNum(row.after_frobenius_norm)}</td>
                      <td style={thTdBase}>{formatNum(row.delta_frobenius_norm)}</td>
                      <td style={thTdBase}>{formatPercent(row.relative_change)}</td>
                      <td style={thTdBase}>{formatNum(row.effective_rank_before, 2)}</td>
                      <td style={thTdBase}>{formatNum(row.effective_rank_after, 2)}</td>
                      <td style={thTdBase}>{formatNum(row.max_abs_diff, 4)}</td>
                      <td style={thTdBase}>
                        <span
                          style={{
                            ...pillBase,
                            borderColor: blocked ? "var(--danger-strong, #b3261e)" : "var(--success-strong, #1a6e34)",
                            color: blocked ? "var(--danger-strong, #b3261e)" : "var(--success-strong, #1a6e34)",
                            background: blocked ? "var(--diff-del-bg, rgba(179, 38, 30, 0.14))" : "var(--diff-ins-bg, rgba(26, 110, 52, 0.14))",
                          }}
                        >
                          {blocked ? copy.policyBlockedBadge : copy.policyAllowedBadge}
                        </span>
                      </td>
                    </tr>
                  );
                })}
                {blockedOnlyRows.map((blocked) => (
                  <tr key={`blocked-${blocked.tensor_name}`}>
                    <td style={{ ...thTdBase, fontFamily: "monospace", whiteSpace: "nowrap", overflowWrap: "normal" }}>{blocked.tensor_name}</td>
                    <td style={thTdBase}>—</td>
                    <td style={thTdBase}>—</td>
                    <td style={thTdBase}>—</td>
                    <td style={thTdBase}>—</td>
                    <td style={thTdBase}>—</td>
                    <td style={thTdBase}>—</td>
                    <td style={thTdBase}>—</td>
                    <td style={thTdBase}>
                      <span
                        style={{
                          ...pillBase,
                          borderColor: "var(--danger-strong, #b3261e)",
                          color: "var(--danger-strong, #b3261e)",
                          background: "var(--diff-del-bg, rgba(179, 38, 30, 0.14))",
                        }}
                      >
                        {`${copy.policyBlockedBadge} (${blocked.matched_rule ?? blocked.operation})`}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Forge Impact Export Gate */}
      <div
        role="status"
        data-testid="merge-stack-export-gate"
        style={{
          ...cardStyle,
          borderColor: verdictStyle.border,
          background: verdictStyle.bg,
        }}
      >
        <div style={rowWrap}>
          <div style={{ ...wrapBox, display: "flex", flexDirection: "column", gap: "4px" }}>
            <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "8px" }}>
              <h3 style={{ margin: 0, fontSize: "14px", fontWeight: 600 }}>{copy.gateTitle}</h3>
              <span
                data-testid="merge-stack-verdict-badge"
                style={{
                  ...pillBase,
                  borderColor: verdictStyle.border,
                  color: verdictStyle.color,
                }}
              >
                {`${copy.gateVerdictLabel}: ${copy.verdicts[impactVerdict]}`}
              </span>
              <span style={pillBase}>
                {effectiveDigest && evaluatedDigest && effectiveDigest.trim() === evaluatedDigest.trim()
                  ? copy.gateDigestMatch
                  : copy.gateDigestMismatch}
              </span>
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: "12px", fontSize: "11px", fontFamily: "monospace", opacity: 0.88 }}>
              <span>{`${copy.gateCurrentDigestLabel}: ${shortDigest(effectiveDigest)}`}</span>
              <span>{`${copy.gateEvaluatedDigestLabel}: ${shortDigest(evaluatedDigest)}`}</span>
            </div>
            <span data-testid="merge-stack-gate-reason" style={{ fontSize: "12px" }}>
              {copy.gateReasons[gate.reasonCode]}
            </span>
          </div>
          <button
            type="button"
            data-testid="merge-stack-export-gguf"
            disabled={busy || !gate.allowed}
            aria-disabled={busy || !gate.allowed}
            onClick={() => {
              if (gate.allowed) onExportGguf?.(stackId, effectiveDigest);
            }}
            style={{
              ...buttonStyle,
              fontWeight: 600,
              opacity: busy || !gate.allowed ? 0.45 : 1,
              cursor: busy || !gate.allowed ? "not-allowed" : "pointer",
              borderColor: gate.allowed ? "var(--success-strong, #1a6e34)" : undefined,
              background: gate.allowed ? "var(--success-strong, #1a6e34)" : undefined,
              color: gate.allowed ? "#ffffff" : undefined,
            }}
          >
            {copy.gateExportButton}
          </button>
        </div>
      </div>

      {/* Undo Snapshots */}
      <div style={cardStyle}>
        <h3 style={{ margin: 0, fontSize: "14px", fontWeight: 600 }}>{copy.snapshotsTitle}</h3>
        {snapshots.length === 0 ? (
          <p data-testid="merge-stack-snapshots-empty" style={{ margin: 0, fontSize: "12px", opacity: 0.75 }}>
            {copy.snapshotsEmpty}
          </p>
        ) : (
          <div style={{ ...wrapBox, display: "flex", flexDirection: "column", gap: "8px" }}>
            {snapshots.map((snap) => {
              const confirming = confirmSnapshotId === snap.snapshot_id;
              return (
                <div
                  key={snap.snapshot_id}
                  data-testid={`merge-stack-snapshot-${snap.snapshot_id}`}
                  style={{
                    ...wrapBox,
                    display: "flex",
                    flexDirection: "column",
                    gap: "6px",
                    padding: "8px 10px",
                    borderRadius: "8px",
                    border: "1px solid var(--line, #c8c2b6)",
                  }}
                >
                  <div style={rowWrap}>
                    <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "8px", fontSize: "12px" }}>
                      <strong style={{ fontFamily: "monospace" }}>{snap.snapshot_id}</strong>
                      <span style={{ ...pillBase, fontFamily: "monospace" }}>
                        {`${copy.snapshotHashLabel}: ${shortDigest(snap.content_digest)}`}
                      </span>
                      <span style={{ opacity: 0.8 }}>{`${copy.snapshotActorLabel}: ${snap.actor}`}</span>
                      <span style={{ opacity: 0.7 }}>{snap.created_at}</span>
                    </div>
                    {!confirming ? (
                      <button
                        type="button"
                        data-testid={`merge-stack-undo-btn-${snap.snapshot_id}`}
                        disabled={busy}
                        onClick={() => setConfirmSnapshotId(snap.snapshot_id)}
                        style={buttonStyle}
                      >
                        {copy.undoButton}
                      </button>
                    ) : (
                      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "6px" }}>
                        <span style={{ fontSize: "12px" }}>{copy.confirmUndoPrompt}</span>
                        <button
                          type="button"
                          data-testid={`merge-stack-confirm-undo-${snap.snapshot_id}`}
                          disabled={busy}
                          onClick={() => {
                            onUndoSnapshot?.(snap.snapshot_id);
                            setConfirmSnapshotId(null);
                          }}
                          style={{
                            ...buttonStyle,
                            borderColor: "var(--danger-strong, #b3261e)",
                            color: "var(--danger-strong, #b3261e)",
                            background: "var(--diff-del-bg, rgba(179, 38, 30, 0.14))",
                          }}
                        >
                          {copy.confirmUndoButton}
                        </button>
                        <button
                          type="button"
                          data-testid={`merge-stack-cancel-undo-${snap.snapshot_id}`}
                          disabled={busy}
                          onClick={() => setConfirmSnapshotId(null)}
                          style={buttonStyle}
                        >
                          {copy.cancelButton}
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
