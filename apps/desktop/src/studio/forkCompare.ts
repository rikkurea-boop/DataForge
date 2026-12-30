import type { ForkMilestone } from "./ForkHistoryDrawer";

export const FORK_ZOOM_MIN = 0.5;
export const FORK_ZOOM_MAX = 2.0;
export const FORK_ZOOM_STEP = 0.2;

export function clampForkZoom(value: number): number {
  if (!Number.isFinite(value)) return 1;
  const clamped = Math.min(FORK_ZOOM_MAX, Math.max(FORK_ZOOM_MIN, value));
  return Math.round(clamped * 100) / 100;
}

export interface ForkConfigDiffRow {
  key: string;
  valueA: string;
  valueB: string;
  changed: boolean;
}

export interface ForkComparisonModel {
  a: ForkMilestone;
  b: ForkMilestone;
  parentA: string | null;
  parentB: string | null;
  sameDataset: boolean | null;
  sameEval: boolean | null;
  configRows: ForkConfigDiffRow[];
  changedConfigCount: number;
}

function formatConfigValue(value: unknown): string {
  if (value === undefined || value === null || value === "") return "—";
  if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

export function buildForkComparison(a: ForkMilestone, b: ForkMilestone): ForkComparisonModel {
  const parentA = a.parent_checkpoint_id ?? a.forked_from_checkpoint_id ?? null;
  const parentB = b.parent_checkpoint_id ?? b.forked_from_checkpoint_id ?? null;
  const digest = (m: ForkMilestone) => /^[a-f0-9]{64}$/i.test(m.dataset_sha256 ?? "")
    ? m.dataset_sha256?.toLowerCase() : undefined;
  const left = digest(a), right = digest(b);
  const sameDataset = left && right ? left === right : null;
  const scoreA = a.eval_summary?.trim(), scoreB = b.eval_summary?.trim();
  const sameEval = scoreA && scoreB && a.evidence_present && b.evidence_present ? scoreA === scoreB : null;

  const cfgA = a.config_summary ?? {};
  const cfgB = b.config_summary ?? {};
  const keys = Array.from(new Set([...Object.keys(cfgA), ...Object.keys(cfgB)])).sort((x, y) =>
    x.localeCompare(y),
  );

  const configRows: ForkConfigDiffRow[] = keys.map((key) => {
    const valueA = formatConfigValue(cfgA[key]);
    const valueB = formatConfigValue(cfgB[key]);
    return { key, valueA, valueB, changed: JSON.stringify(cfgA[key]) !== JSON.stringify(cfgB[key]) };
  });

  const changedConfigCount = configRows.filter((row) => row.changed).length;

  return {
    a,
    b,
    parentA,
    parentB,
    sameDataset,
    sameEval,
    configRows,
    changedConfigCount,
  };
}
