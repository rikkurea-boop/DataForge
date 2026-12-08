import type { ReactNode } from "react";
import { DesktopIpcError } from "../desktopIpc";
import type { TranslationKey } from "../i18n";

export function ColabCell({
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

export function NotebookToolbar<T extends string>({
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

export function readQueryParamFromHash(name: string): string {
  const hash = window.location.hash;
  const qIdx = hash.indexOf("?");
  if (qIdx < 0) return "";
  return new URLSearchParams(hash.slice(qIdx + 1)).get(name) ?? "";
}

export function formatStudioError(err: unknown, t: (key: TranslationKey) => string): string {
  if (!(err instanceof DesktopIpcError)) return t("common.error.action");
  if (err.diagnostic.code === "DF812") return t("studio.errorTargetMissing");
  if (err.diagnostic.code === "DF099") return t("studio.errorColabRuntime");
  return `${t("common.error.action")} (${err.diagnostic.code})`;
}

export function formatRunStatus(status: string, t: (key: TranslationKey) => string): string {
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
