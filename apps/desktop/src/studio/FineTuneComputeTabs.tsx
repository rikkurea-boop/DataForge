import { useId } from "react";
import type { StudioExecutionMode } from "../desktopIpc";
import { useI18n } from "../i18n";

interface FineTuneComputeTabsProps {
  executionMode: StudioExecutionMode;
  onChangeExecutionMode: (mode: StudioExecutionMode) => void;
  sshTarget?: string;
  colabConnected: boolean;
  colabGpu: string;
  configOpen: boolean;
  onOpenSshConfig: () => void;
  onOpenColabConfig: () => void;
  onOpenLocalConfig?: () => void;
  localConfigOpen?: boolean;
  disabled?: boolean;
}

export function FineTuneComputeTabs({
  executionMode, onChangeExecutionMode, sshTarget, colabConnected, colabGpu,
  configOpen, onOpenSshConfig, onOpenColabConfig, onOpenLocalConfig, localConfigOpen, disabled,
}: FineTuneComputeTabsProps) {
  const { t } = useI18n();
  const id = useId();
  const isMlx = executionMode === "local_mlx";
  const isLocal = executionMode === "local" || isMlx;
  const isSsh = executionMode === "ssh_remote";
  const activeIndex = isLocal ? 0 : isSsh ? 1 : 2;
  const tabs = [
    { title: t("studio.ft.tabLocal"), subtitle: t("studio.ft.tabLocalSub"), mode: isMlx ? "local_mlx" : "local" },
    { title: t("studio.ft.tabSsh"), subtitle: t("studio.ft.tabSshSub"), mode: "ssh_remote" },
    { title: t("studio.ft.tabColab"), subtitle: t("studio.ft.tabColabSub"), mode: !isLocal && !isSsh
      ? executionMode : colabConnected ? "colab_api" : "notebook_fallback" },
  ] as const;
  const status = isLocal
    ? t("studio.ft.statusLocal", { mode: isMlx ? "Apple MLX" : "PyTorch" })
    : isSsh
      ? sshTarget ? t("studio.ft.statusSshReady", { host: sshTarget }) : t("studio.ft.statusSshSetup")
      : colabConnected ? t("studio.ft.statusColabReady", { gpu: colabGpu }) : t("studio.ft.statusColabSetup");
  const action = isLocal
    ? () => onChangeExecutionMode(isMlx ? "local" : "local_mlx")
    : isSsh ? onOpenSshConfig : onOpenColabConfig;
  const actionLabel = isLocal
    ? t(isMlx ? "studio.ft.useLocalTorch" : "studio.ft.useMlx")
    : t(isSsh ? "studio.ft.openSshConfig" : "studio.ft.openColabConfig");

  return (
    <div className="ft-compute-wrap">
      <div className="ft-compute-tabs" role="tablist" aria-label={t("studio.ft.computeTabsLabel")}>
        {tabs.map(({ title, subtitle, mode }, index) => (
          <button key={title} id={`${id}-${index}`} type="button" role="tab"
            className={`ft-compute-tab${activeIndex === index ? " is-active" : ""}`}
            aria-label={title} aria-describedby={`${id}-subtitle-${index}`}
            aria-selected={activeIndex === index} aria-controls={id}
            tabIndex={activeIndex === index ? 0 : -1} disabled={disabled}
            onClick={() => onChangeExecutionMode(mode)}
            onKeyDown={(event) => {
              let next: number;
              switch (event.key) {
                case "ArrowLeft": next = (index + tabs.length - 1) % tabs.length; break;
                case "ArrowRight": next = (index + 1) % tabs.length; break;
                case "Home": next = 0; break;
                case "End": next = tabs.length - 1; break;
                default: return;
              }
              event.preventDefault();
              onChangeExecutionMode(tabs[next].mode);
              document.getElementById(`${id}-${next}`)?.focus();
            }}>
            <strong>{title}</strong>
            <small id={`${id}-subtitle-${index}`}>{subtitle}</small>
          </button>
        ))}
      </div>
      <div className="ft-compute-status" id={id} role="tabpanel" aria-labelledby={`${id}-${activeIndex}`}>
        <span aria-live="polite">{status}</span>
        {(isLocal || isSsh || colabConnected) && (
          <div className="d5-actions">
            <button type="button" className="secondary-action" disabled={disabled}
              aria-expanded={isLocal ? undefined : configOpen} onClick={action}>
              {actionLabel}
            </button>
            {isLocal && onOpenLocalConfig && (
              <button type="button" className="secondary-action" disabled={disabled}
                aria-expanded={localConfigOpen} onClick={onOpenLocalConfig}>
                {t("studio.localProbeBtn")}
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
