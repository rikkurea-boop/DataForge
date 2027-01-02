import { memo, useEffect, useMemo, useRef, useState } from "react";
import type {
  StudioActiveRuntime,
  StudioColabExecCellResult,
  StudioColabSpec,
  StudioExecutionMode,
  StudioLocalDevicePreference,
  StudioLocalProbeResult,
  StudioRun,
  StudioSshProbeResult,
} from "./desktopIpc";
import { useI18n } from "./i18n";
import { isActiveStudioStatus } from "./runStatus";
import { pushToast } from "./workbenchBus";
import { CLI_REDACTED, hasSensitiveCliText, redactSensitiveText } from "./cliRedaction";

export type GpuTargetOption = {
  key: string;
  label: string;
  mode: StudioExecutionMode;
  specId?: string;
  localDevice?: StudioLocalDevicePreference;
  vramGb?: number;
};

type CurveMetric = "loss" | "learning_rate" | "vram_used_gb";

function PowerIcon({ size = 15 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path d="M8 1.75v5.5" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" />
      <path
        d="M4.45 3.65a5.5 5.5 0 1 0 7.1 0"
        stroke="currentColor"
        strokeWidth="1.65"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function buildGpuTargetOptions(
  localProbe: StudioLocalProbeResult | null,
  specs: StudioColabSpec[],
  executionMode?: StudioExecutionMode,
  sshProbe?: StudioSshProbeResult | null,
  sshTarget?: string,
): GpuTargetOption[] {
  if (executionMode === "kaggle_api") {
    return [
      {
        key: "kaggle:gpu_t4_x2",
        label: "Kaggle · GPU T4 ×2 (14.5 GB usable / GPU)",
        mode: "kaggle_api",
        specId: "gpu_t4_x2",
        vramGb: 14.5,
      },
      {
        key: "kaggle:gpu_p100",
        label: "Kaggle · GPU P100 (16 GB)",
        mode: "kaggle_api",
        specId: "gpu_p100",
        vramGb: 15,
      },
    ];
  }
  if (executionMode === "ssh_remote") {
    return [{
      key: "ssh_remote",
      label: sshProbe?.gpu_name
        ? `SSH · ${sshProbe.gpu_name}${sshProbe.gpu_vram_gb ? ` (${sshProbe.gpu_vram_gb} GB)` : ""}`
        : `SSH · ${sshTarget || "Remote GPU"}`,
      mode: "ssh_remote",
      vramGb: sshProbe?.gpu_vram_gb || undefined,
    }];
  }

  const options: GpuTargetOption[] = [];
  if (executionMode === "local" || executionMode === "local_mlx") {
    if (localProbe?.cuda_available || localProbe?.configured_local_device === "cuda") {
      const cudaLabel = localProbe.cuda_device_name
        ? `Local · CUDA (${localProbe.cuda_device_name}${localProbe.cuda_vram_gb > 0 ? `, ${localProbe.cuda_vram_gb} GB` : ""})`
        : "Local · CUDA GPU";
      options.push({
        key: "local:cuda",
        label: cudaLabel,
        mode: "local",
        localDevice: "cuda",
        vramGb: localProbe.cuda_vram_gb > 0 ? localProbe.cuda_vram_gb : undefined,
      });
    }
    const memHint = localProbe?.effective_memory_gb ? ` · ${localProbe.effective_memory_gb} GB unified` : "";
    if (localProbe?.mps_available || localProbe?.os === "Darwin" || localProbe?.configured_local_device === "mps") {
      options.push({
        key: "local:mps",
        label: `Local · Apple MPS${memHint}`,
        mode: "local",
        localDevice: "mps",
        vramGb: localProbe?.effective_memory_gb,
      });
    }
    if (
      localProbe?.apple_silicon ||
      localProbe?.mlx_available ||
      localProbe?.mlx_ready ||
      localProbe?.os === "Darwin" ||
      localProbe?.execution_mode === "local_mlx"
    ) {
      options.push({
        key: "local_mlx:mlx",
        label: `Local · Apple Silicon MLX${memHint}`,
        mode: "local_mlx",
        localDevice: "mps",
        vramGb: localProbe?.effective_memory_gb,
      });
    }
    return options.length > 0
      ? options
      : [{ key: "local:cpu", label: "Local · CPU", mode: "local", localDevice: "cpu" }];
  }

  const specList =
    specs.length > 0
      ? specs
      : [
          { spec_id: "gpu_t4", accelerator_type: "NVIDIA_TESLA_T4", vram_gb: 16, eligible: true },
          { spec_id: "gpu_l4", accelerator_type: "NVIDIA_L4", vram_gb: 24, eligible: true },
          { spec_id: "gpu_a100", accelerator_type: "NVIDIA_TESLA_A100", vram_gb: 40, eligible: true },
        ];
  for (const spec of specList) {
    if (spec.eligible === false) continue;
    const id = spec.spec_id ?? spec.acceleratorType ?? "";
    if (!id) continue;
    const rawName = spec.accelerator_type ?? spec.acceleratorType ?? id;
    const shapeTag = spec.shape === "SHAPE_HIGHMEM" ? " · High-RAM" : "";
    const vramTag = spec.vram_gb ? ` (${spec.vram_gb} GB)` : "";
    options.push({
      key: `colab:${id}`,
      label: `Colab · ${rawName}${shapeTag}${vramTag}`,
      mode: "colab_api",
      specId: id,
      vramGb: spec.vram_gb,
    });
  }
  return options;
}

export function defaultGpuTargetKey(
  options: GpuTargetOption[],
  executionMode: StudioExecutionMode,
  localDevice: StudioLocalDevicePreference,
  defaultSpec: string,
): string {
  if (executionMode === "kaggle_api") {
    const exactKaggle = options.find((opt) => opt.mode === "kaggle_api" && opt.specId === defaultSpec);
    return exactKaggle?.key ?? options[0]?.key ?? "kaggle:gpu_t4_x2";
  }
  if (executionMode === "ssh_remote") return "ssh_remote";
  if (executionMode === "local_mlx") {
    const exactMlx = options.find((opt) => opt.mode === "local_mlx");
    return exactMlx?.key ?? options[0]?.key ?? "local:cpu";
  }
  if (executionMode === "local") {
    const exactLocal = localDevice === "cpu"
      ? options.find((opt) => opt.localDevice === "cpu")
      : options.find((opt) => opt.mode === "local" && (opt.localDevice === localDevice || localDevice === "auto"));
    return exactLocal?.key ?? options[0]?.key ?? "local:cpu";
  }
  const exactColab = options.find((opt) => opt.mode === "colab_api" && opt.specId === defaultSpec);
  return exactColab?.key ?? options[0]?.key ?? "colab:gpu_t4";
}

function numFromEvents(events: Record<string, unknown>[], key: string): number | undefined {
  for (let i = events.length - 1; i >= 0; i -= 1) {
    const val = events[i]?.[key];
    if (typeof val === "number" && Number.isFinite(val)) return val;
  }
  return undefined;
}

function strFromEvents(events: Record<string, unknown>[], key: string): string | undefined {
  for (let i = events.length - 1; i >= 0; i -= 1) {
    const val = events[i]?.[key];
    if (typeof val === "string" && val.trim()) return val.trim();
  }
  return undefined;
}

function formatEta(seconds: number | undefined): string {
  if (seconds === undefined || !Number.isFinite(seconds) || seconds < 0) return "";
  const s = Math.round(seconds);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return rem > 0 ? `${m}m ${rem}s` : `${m}m`;
}

function formatRunEventLine(ev: Record<string, unknown>): string {
  const stage = String(ev.stage ?? "event");
  const keys = [
    "step",
    "total_steps",
    "epoch",
    "loss",
    "learning_rate",
    "grad_norm",
    "steps_per_sec",
    "eta_s",
    "vram_used_gb",
    "ram_used_gb",
    "export_format",
    "bake_mode",
    "layer_index",
    "prompt_count",
  ];
  const parts = keys
    .filter((k) => ev[k] !== undefined && ev[k] !== null)
    .map((k) => `${k}=${String(ev[k])}`);
  return redactSensitiveText(parts.length > 0 ? `[${stage}] ${parts.join(" · ")}` : `[${stage}]`);
}

export type ColabLiveTelemetry = {
  ram_used_gb?: number;
  ram_total_gb?: number;
  disk_free_gb?: number;
  disk_total_gb?: number;
  vram_used_gb?: number;
  vram_total_gb?: number;
  gpu_name?: string;
  vram_history?: number[];
};

export function ResourceMonitorStrip({
  executionMode,
  localDevice,
  defaultSpec,
  localProbe,
  specs,
  sshProbe,
  sshTarget,
  colabTelemetry,
  latestRun,
  gpuPowerOn,
  preferredGpuTarget,
  onChangePreferredGpuTarget,
  onToggleGpuPower,
  onReprobeLocal,
  busy = false,
  reprobeBusy = false,
}: {
  executionMode: StudioExecutionMode;
  localDevice: StudioLocalDevicePreference;
  defaultSpec: string;
  localProbe: StudioLocalProbeResult | null;
  specs: StudioColabSpec[];
  sshProbe?: StudioSshProbeResult | null;
  sshTarget?: string;
  colabTelemetry?: ColabLiveTelemetry | null;
  latestRun?: StudioRun | null;
  gpuPowerOn: boolean;
  preferredGpuTarget: string;
  onChangePreferredGpuTarget: (targetKey: string) => void;
  onToggleGpuPower: (nextOn: boolean) => void;
  onReprobeLocal?: () => void;
  busy?: boolean;
  reprobeBusy?: boolean;
}) {
  const { t } = useI18n();
  const options = useMemo(
    () => buildGpuTargetOptions(localProbe, specs, executionMode, sshProbe, sshTarget),
    [localProbe, specs, executionMode, sshProbe, sshTarget],
  );
  const effectiveTargetKey = useMemo(() => {
    if (preferredGpuTarget && options.some((opt) => opt.key === preferredGpuTarget)) {
      return preferredGpuTarget;
    }
    return defaultGpuTargetKey(options, executionMode, localDevice, defaultSpec);
  }, [preferredGpuTarget, options, executionMode, localDevice, defaultSpec]);

  const selectedTarget = useMemo(
    () => options.find((opt) => opt.key === effectiveTargetKey) ?? options[0],
    [options, effectiveTargetKey],
  );

  const runEvents = Array.isArray(latestRun?.events) ? latestRun.events : [];
  const isLocal = executionMode === "local" || executionMode === "local_mlx";
  const isSsh = executionMode === "ssh_remote";
  const isColabApi = executionMode === "colab_api";
  const ramUsedGb = numFromEvents(runEvents, "ram_used_gb") ?? (isColabApi ? colabTelemetry?.ram_used_gb : undefined);
  const ramTotalGb =
    numFromEvents(runEvents, "ram_total_gb") ??
    (isLocal ? localProbe?.system_ram_gb : isColabApi ? colabTelemetry?.ram_total_gb : undefined);
  const diskFreeGb =
    numFromEvents(runEvents, "disk_free_gb") ??
    (isLocal ? localProbe?.disk_free_gb : isSsh ? sshProbe?.disk_free_gb : isColabApi ? colabTelemetry?.disk_free_gb : undefined);
  const diskTotalGb = numFromEvents(runEvents, "disk_total_gb") ?? (isColabApi ? colabTelemetry?.disk_total_gb : undefined);

  const eventVramHistory = useMemo(
    () =>
      runEvents
        .map((ev) => ev.vram_used_gb)
        .filter((v): v is number => typeof v === "number" && Number.isFinite(v)),
    [runEvents],
  );
  const vramHistory =
    eventVramHistory.length > 0
      ? eventVramHistory
      : isColabApi && Array.isArray(colabTelemetry?.vram_history)
        ? colabTelemetry.vram_history
        : isColabApi && typeof colabTelemetry?.vram_used_gb === "number"
          ? [colabTelemetry.vram_used_gb]
          : [];
  const vramUsedGb = vramHistory.length > 0 ? vramHistory[vramHistory.length - 1] : undefined;
  const vramTotalGb =
    numFromEvents(runEvents, "vram_total_gb") ??
    (isSsh
      ? sshProbe?.gpu_vram_gb || undefined
      : isColabApi && colabTelemetry?.vram_total_gb
        ? colabTelemetry.vram_total_gb
        : isLocal && selectedTarget?.localDevice === "cuda" && localProbe?.cuda_vram_gb
          ? localProbe.cuda_vram_gb
          : selectedTarget?.vramGb);
  const gpuName =
    strFromEvents(runEvents, "gpu_name") ??
    (isSsh && sshProbe?.gpu_name
      ? sshProbe.gpu_name
      : isColabApi && colabTelemetry?.gpu_name
        ? colabTelemetry.gpu_name
        : selectedTarget?.label ?? defaultSpec);

  const ramPct =
    ramUsedGb !== undefined && ramTotalGb && ramTotalGb > 0
      ? Math.min(100, Math.round((ramUsedGb / ramTotalGb) * 100))
      : 0;
  const diskPct =
    diskFreeGb !== undefined && diskTotalGb && diskTotalGb > 0
      ? Math.min(100, Math.round(((diskTotalGb - diskFreeGb) / diskTotalGb) * 100))
      : 0;
  const vramPct =
    vramUsedGb !== undefined && vramTotalGb && vramTotalGb > 0
      ? Math.min(100, Math.round((vramUsedGb / vramTotalGb) * 100))
      : 0;
  const isRamIdle = ramUsedGb === undefined;
  const isGpuIdle = vramUsedGb === undefined;

  return (
    <section
      className="colab-resource-strip"
      aria-label={t("studio.resourceMonitorLabel")}
      data-testid="colab-resource-strip"
    >
      <div className="resource-meters-group">
        <div className={`resource-meter-card${isRamIdle ? " is-idle" : ""}`} data-idle={String(isRamIdle)}>
          <div className="resource-meter-head">
            <span className="resource-meter-name">{t("studio.ramLabel")}</span>
            <span className="resource-meter-val">
              {ramUsedGb !== undefined && ramTotalGb
                ? `${ramUsedGb.toFixed(1)} / ${ramTotalGb.toFixed(1)} GB`
                : ramTotalGb
                  ? t("studio.resourceReadyCap", { gb: ramTotalGb })
                  : "—"}
            </span>
          </div>
          <div className="resource-meter-track" aria-hidden="true">
            <div className="resource-meter-fill is-ram" style={{ width: `${ramPct}%` }} />
          </div>
        </div>

        <div className={`resource-meter-card${diskTotalGb === undefined ? " is-idle" : ""}`}>
          <div className="resource-meter-head">
            <span className="resource-meter-name">{t("studio.diskLabel")}</span>
            <span className="resource-meter-val">
              {diskFreeGb !== undefined
                ? t("studio.diskFree", { gb: diskFreeGb.toFixed(1) })
                : "—"}
            </span>
          </div>
          <div className="resource-meter-track" aria-hidden="true">
            <div className="resource-meter-fill is-disk" style={{ width: `${diskPct}%` }} />
          </div>
        </div>

        {onReprobeLocal && (
          <button
            type="button"
            className="resource-reprobe-btn"
            disabled={busy || reprobeBusy}
            title={t("studio.reprobeHardware")}
            onClick={onReprobeLocal}
          >
            ↻
          </button>
        )}
      </div>

      <div className="gpu-section-wrap">
        <label className="gpu-target-control">
          <span className="gpu-target-label">{t("studio.gpuTargetLabel")}</span>
          <select
            className="gpu-target-select"
            aria-label={t("studio.gpuTargetLabel")}
            value={effectiveTargetKey}
            disabled={busy}
            onChange={(e) => onChangePreferredGpuTarget(e.currentTarget.value)}
          >
            {options.map((opt) => (
              <option key={opt.key} value={opt.key}>
                {opt.label}
              </option>
            ))}
          </select>
        </label>

        <div className={`gpu-control-box ${gpuPowerOn ? "is-on" : "is-off"}${isGpuIdle ? " is-idle" : ""}`} data-testid="gpu-control-box" data-idle={String(isGpuIdle)}>
          {gpuPowerOn ? (
            <div className="gpu-live-row">
              <div className="gpu-chart-wrap" data-testid="gpu-telemetry-chart">
                <div className="resource-meter-head">
                  <span className="resource-meter-name">{t("studio.gpuLabel")} · {gpuName}</span>
                  <span className="resource-meter-val">
                    {vramUsedGb !== undefined && vramTotalGb
                      ? `${vramUsedGb.toFixed(2)} / ${vramTotalGb.toFixed(1)} GB`
                      : vramTotalGb
                        ? t("studio.gpuReadyCap", { gb: vramTotalGb })
                        : "ON"}
                  </span>
                </div>
                <div className="gpu-visual-row">
                  <div className="resource-meter-track gpu-vram-track" aria-hidden="true">
                    <div className="resource-meter-fill is-gpu" style={{ width: `${vramPct}%` }} />
                  </div>
                  <svg
                    className="gpu-sparkline-svg"
                    viewBox="0 0 72 20"
                    width="72"
                    height="20"
                    aria-label="GPU telemetry sparkline"
                  >
                    {vramHistory.length >= 2 ? (
                      <polyline
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="1.8"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        points={vramHistory
                          .slice(-16)
                          .map((val, idx, arr) => {
                            const maxV = vramTotalGb && vramTotalGb > 0 ? vramTotalGb : Math.max(...arr, 1);
                            const x = arr.length === 1 ? 36 : (idx / (arr.length - 1)) * 68 + 2;
                            const y = 17 - Math.min(1, Math.max(0, val / maxV)) * 14;
                            return `${x.toFixed(1)},${y.toFixed(1)}`;
                          })
                          .join(" ")}
                      />
                    ) : (
                      <polyline
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="1.6"
                        strokeDasharray="3 2"
                        points={isGpuIdle ? "2,16 70,16" : `2,15 24,15 48,${(15 - vramPct * 0.1).toFixed(1)} 70,${(15 - vramPct * 0.1).toFixed(1)}`}
                      />
                    )}
                  </svg>
                </div>
              </div>
              <button
                type="button"
                className="gpu-power-btn is-on"
                data-testid="gpu-power-toggle"
                aria-pressed={true}
                aria-label={t("studio.gpuPowerOff")}
                title={t("studio.gpuPowerOff")}
                disabled={busy}
                onClick={() => onToggleGpuPower(false)}
              >
                <PowerIcon />
              </button>
            </div>
          ) : (
            <div className="gpu-off-row" data-testid="gpu-off-indicator">
              <div className="gpu-off-copy">
                <span className="gpu-off-status">{t("studio.gpuOffStatus")}</span>
                {selectedTarget && (
                  <span className="gpu-off-target">
                    {t("studio.gpuTargetSelected", { target: selectedTarget.label })}
                  </span>
                )}
              </div>
              <button
                type="button"
                className="gpu-power-btn is-off"
                data-testid="gpu-power-toggle"
                aria-pressed={false}
                aria-label={t("studio.gpuPowerOn")}
                title={t("studio.gpuPowerOn")}
                disabled={busy}
                onClick={() => onToggleGpuPower(true)}
              >
                <PowerIcon />
              </button>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

export const LossCurveSvg = memo(function LossCurveSvg({
  events,
}: {
  events: Record<string, unknown>[];
}) {
  const { t } = useI18n();
  const [metric, setMetric] = useState<CurveMetric>("loss");

  const availableMetrics = useMemo(() => {
    const out: CurveMetric[] = [];
    if (events.some((ev) => typeof ev.loss === "number")) out.push("loss");
    if (events.some((ev) => typeof ev.learning_rate === "number")) out.push("learning_rate");
    if (events.some((ev) => typeof ev.vram_used_gb === "number")) out.push("vram_used_gb");
    return out;
  }, [events]);

  const activeMetric = availableMetrics.includes(metric) ? metric : (availableMetrics[0] ?? "loss");

  const points = useMemo(() => {
    return events
      .map((ev, idx) => {
        const val = ev[activeMetric];
        if (typeof val !== "number" || !Number.isFinite(val)) return null;
        const step = typeof ev.step === "number" && Number.isFinite(ev.step) ? ev.step : idx + 1;
        return { step, val };
      })
      .filter((p): p is { step: number; val: number } => p !== null);
  }, [events, activeMetric]);

  if (points.length === 0) return null;

  const w = 420;
  const h = 116;
  const padX = 12;
  const padY = 12;
  const vals = points.map((p) => p.val);
  const minVal = Math.min(...vals);
  const maxVal = Math.max(...vals);
  const range = maxVal - minVal || 1e-6;
  const latest = points[points.length - 1];
  const first = points[0];

  const coords = points.map((pt, i) => {
    const x =
      points.length === 1
        ? w / 2
        : padX + (i / (points.length - 1)) * (w - padX * 2);
    const normY = maxVal === minVal ? 0.5 : (pt.val - minVal) / range;
    const y = h - padY - normY * (h - padY * 2);
    return { x, y, step: pt.step, val: pt.val };
  });

  const linePoints = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const areaPoints =
    coords.length >= 2
      ? `${coords[0].x.toFixed(1)},${h - padY} ${linePoints} ${coords[coords.length - 1].x.toFixed(1)},${h - padY}`
      : "";

  const formatMetricVal = (v: number) => {
    if (activeMetric === "learning_rate") return v.toExponential(2);
    if (activeMetric === "vram_used_gb") return `${v.toFixed(2)} GB`;
    return v.toFixed(4);
  };

  return (
    <div className="loss-curve-card" data-testid="loss-curve-chart">
      <div className="loss-curve-head">
        <span className="loss-curve-title">{t("studio.lossCurveTitle")}</span>
        <div className="loss-curve-metrics">
          {availableMetrics.map((m) => (
            <button
              key={m}
              type="button"
              className={`loss-metric-tab${activeMetric === m ? " active" : ""}`}
              onClick={() => setMetric(m)}
            >
              {m === "loss" ? "Loss" : m === "learning_rate" ? "LR" : "VRAM"}
            </button>
          ))}
        </div>
        <div className="loss-curve-stats">
          <span>min {formatMetricVal(minVal)}</span>
          <strong>now {formatMetricVal(latest.val)}</strong>
          {points.length >= 2 && activeMetric === "loss" && (
            <span className={latest.val <= first.val ? "delta-good" : "delta-warn"}>
              {latest.val <= first.val ? "" : "+"}
              {(latest.val - first.val).toFixed(4)}
            </span>
          )}
        </div>
      </div>
      <svg
        className="loss-curve-svg"
        viewBox={`0 0 ${w} ${h}`}
        role="img"
        aria-label={`${t("studio.lossCurveTitle")}: ${formatMetricVal(latest.val)}`}
      >
        <line x1={padX} y1={padY} x2={w - padX} y2={padY} className="curve-grid-line" />
        <line x1={padX} y1={h / 2} x2={w - padX} y2={h / 2} className="curve-grid-line" />
        <line x1={padX} y1={h - padY} x2={w - padX} y2={h - padY} className="curve-grid-line" />
        {areaPoints && <polygon points={areaPoints} className="curve-area-fill" />}
        {coords.length >= 2 && <polyline points={linePoints} className="curve-line-path" />}
        <circle cx={coords[coords.length - 1].x} cy={coords[coords.length - 1].y} r="3.5" className="curve-dot-latest" />
      </svg>
    </div>
  );
});

const EMPTY_EVENTS: Record<string, unknown>[] = [];

export const RunLiveTelemetryPanel = memo(function RunLiveTelemetryPanel({
  run,
}: {
  run: StudioRun;
}) {
  const { t } = useI18n();
  const events = Array.isArray(run.events) ? run.events : EMPTY_EVENTS;
  const isActive = isActiveStudioStatus(run.status);
  const consoleRef = useRef<HTMLPreElement | null>(null);
  const [consoleExpanded, setConsoleExpanded] = useState(isActive);

  useEffect(() => {
    if (isActive && consoleRef.current) {
      consoleRef.current.scrollTop = consoleRef.current.scrollHeight;
    }
  }, [events.length, isActive]);

  const { step, totalSteps, epoch, loss, lr, sps, eta, hasCurve, consoleLines, batchWithheld } = useMemo(() => {
    const rawLines = events.map(formatRunEventLine);
    const hasSplitKey = /-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----/i.test(events.map((e) => JSON.stringify(e)).join("\n"));
    return {
      step: numFromEvents(events, "step"),
      totalSteps: numFromEvents(events, "total_steps"),
      epoch: numFromEvents(events, "epoch"),
      loss: numFromEvents(events, "loss"),
      lr: numFromEvents(events, "learning_rate"),
      sps: numFromEvents(events, "steps_per_sec"),
      eta: numFromEvents(events, "eta_s"),
      hasCurve: events.some(
        (ev) => typeof ev.loss === "number" || typeof ev.learning_rate === "number" || typeof ev.vram_used_gb === "number",
      ),
      consoleLines: hasSplitKey ? rawLines.map(() => CLI_REDACTED) : rawLines,
      batchWithheld: hasSplitKey,
    };
  }, [events]);

  if (events.length === 0 && !isActive) return null;
  const pct =
    step !== undefined && totalSteps && totalSteps > 0
      ? Math.min(100, Math.max(2, Math.round((step / totalSteps) * 100)))
      : undefined;

  const latestStage = batchWithheld
    ? CLI_REDACTED
    : redactSensitiveText(events.length > 0 ? String(events[events.length - 1]?.stage ?? "event") : "event");

  async function copyConsole() {
    const text = consoleLines.join("\n");
    try {
      if (!navigator.clipboard?.writeText) return;
      await navigator.clipboard.writeText(text);
      pushToast({ kind: "info", title: t("studio.logCopied") });
    } catch { /* Clipboard access can be denied by the webview. */ }
  }

  return (
    <div className="colab-live-panel" data-testid={`run-live-panel-${run.run_id}`}>
      {(step !== undefined || epoch !== undefined || lr !== undefined || sps !== undefined || eta !== undefined) && (
        <div className="colab-kpi-strip">
          {step !== undefined && (
            <span className="colab-kpi-pill">
              Step {step}{totalSteps ? `/${totalSteps}` : ""}
            </span>
          )}
          {epoch !== undefined && <span className="colab-kpi-pill">Epoch {epoch}</span>}
          {loss !== undefined && <span className="colab-kpi-pill">Loss {loss.toFixed(4)}</span>}
          {lr !== undefined && <span className="colab-kpi-pill">LR {lr.toExponential(1)}</span>}
          {sps !== undefined && <span className="colab-kpi-pill">{sps.toFixed(2)} step/s</span>}
          {eta !== undefined && <span className="colab-kpi-pill">ETA {formatEta(eta)}</span>}
        </div>
      )}

      {(pct !== undefined || isActive) && (
        <div className="colab-progress-track" aria-label={pct !== undefined ? `${pct}%` : run.status}>
          <div
            className={`colab-progress-fill${pct === undefined && isActive ? " is-indeterminate" : ""}`}
            style={pct !== undefined ? { width: `${pct}%` } : undefined}
          />
        </div>
      )}

      {hasCurve && <LossCurveSvg events={events} />}

      {consoleLines.length > 0 && (
        <div className="colab-console-wrap">
          <div className="colab-console-bar">
            <span className="colab-console-label">{t("studio.liveConsoleTitle")} ({consoleLines.length})</span>
            <button
              type="button"
              className="bottom-panel-btn"
              onClick={copyConsole}
            >
              {t("studio.copyLog")}
            </button>
          </div>
          <details
            className="studio-telemetry-details"
            open={consoleExpanded}
            onToggle={(e) => setConsoleExpanded(e.currentTarget.open)}
          >
            <summary>
              {t("studio.telemetrySummary", {
                count: events.length,
                latest: latestStage,
              })}
            </summary>
            <pre ref={consoleRef} className="colab-console">
              {consoleLines.map((line, idx) => (
                <div key={`${run.run_id}-line-${idx}`} className="colab-console-line">
                  {line}
                </div>
              ))}
            </pre>
          </details>
        </div>
      )}
    </div>
  );
});

export function RunComparePanel({ runs }: { runs: StudioRun[] }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [runAId, setRunAId] = useState(runs[0]?.run_id ?? "");
  const [runBId, setRunBId] = useState(runs[1]?.run_id ?? "");

  if (runs.length < 2) return null;

  const runA = runs.find((r) => r.run_id === runAId) ?? runs[0];
  const runB = runs.find((r) => r.run_id === runBId) ?? runs[1];

  return (
    <div className="run-compare-section">
      <button
        type="button"
        className="secondary-action run-compare-trigger"
        aria-expanded={open}
        onClick={() => setOpen((prev) => !prev)}
      >
        {t("studio.compareRuns")}
      </button>
      {open && (
        <div className="run-compare-card">
          <div className="studio-form-grid">
            <label className="studio-field">
              <span>{t("studio.runA")}</span>
              <select value={runA.run_id} onChange={(e) => setRunAId(e.currentTarget.value)}>
                {runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>{r.run_id} ({r.kind})</option>
                ))}
              </select>
            </label>
            <label className="studio-field">
              <span>{t("studio.runB")}</span>
              <select value={runB.run_id} onChange={(e) => setRunBId(e.currentTarget.value)}>
                {runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>{r.run_id} ({r.kind})</option>
                ))}
              </select>
            </label>
          </div>
          <table className="eval-batch-table run-compare-table">
            <thead>
              <tr>
                <th>Field</th>
                <th>{runA.run_id}</th>
                <th>{runB.run_id}</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Model</td>
                <td><code>{runA.base_model}</code></td>
                <td><code>{runB.base_model}</code></td>
              </tr>
              <tr>
                <td>Runtime</td>
                <td>{runA.execution_mode} · {runA.runtime_spec}</td>
                <td>{runB.execution_mode} · {runB.runtime_spec}</td>
              </tr>
              <tr>
                <td>Status</td>
                <td>{runA.status}</td>
                <td>{runB.status}</td>
              </tr>
              <tr>
                <td>{t("studio.historyData")}</td>
                {[runA, runB].map((run, i) => <td key={i}>{String(run.config_summary?.manifest_artifact_id ||
                  run.artifacts.sft_jsonl_path || run.config_summary?.dataset_digest || "—")}</td>)}
              </tr>
              {([["epochs", t("studio.epochs")], ["learning_rate", t("studio.learningRate")],
                ["lora_r", t("studio.loraRank")]] as const).map(([field, label]) =>
                <tr key={field}><td>{label}</td><td>{String(runA.config_summary?.[field] ?? "—")}</td>
                  <td>{String(runB.config_summary?.[field] ?? "—")}</td></tr>)}
              <tr>
                <td>Loss</td>
                <td>{String(runA.config_summary?.train_loss ?? numFromEvents(runA.events ?? [], "loss") ?? "—")}</td>
                <td>{String(runB.config_summary?.train_loss ?? numFromEvents(runB.events ?? [], "loss") ?? "—")}</td>
              </tr>
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

const SCRATCHPAD_SNIPPETS: ReadonlyArray<{ label: string; code: string }> = [
  {
    label: "GPU Check",
    code: "import subprocess\nprint(subprocess.getoutput('nvidia-smi') or 'No NVIDIA GPU detected')",
  },
  {
    label: "PyTorch / CUDA",
    code: "import torch\nmps = getattr(torch.backends, 'mps', None)\nprint('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'mps:', bool(mps and mps.is_available()))",
  },
  {
    label: "Apple MLX",
    code: "import mlx.core as mx, mlx_lm\nprint('mlx:', getattr(mx, '__version__', 'installed'), 'device:', mx.default_device(), 'mlx_lm:', getattr(mlx_lm, '__version__', 'installed'))",
  },
  {
    label: "Disk & RAM",
    code: "import os, shutil\nu = shutil.disk_usage('.')\nprint(f'Free disk: {u.free / (1024**3):.1f} GB | CPUs: {os.cpu_count()}')",
  },
];

export function ColabScratchpadPanel({
  code,
  onChangeCode,
  busy,
  activeRuntime,
  onRunCell,
}: {
  code: string;
  onChangeCode: (next: string) => void;
  busy?: boolean;
  activeRuntime?: StudioActiveRuntime | null;
  onRunCell: (cellCode: string, resetRuntime: boolean) => Promise<StudioColabExecCellResult>;
}) {
  const { t } = useI18n();
  const [running, setRunning] = useState(false);
  const [lastResult, setLastResult] = useState<StudioColabExecCellResult | null>(null);
  const [cellError, setCellError] = useState<string | null>(null);

  async function execute(resetRuntime: boolean) {
    if (!code.trim() || running || busy) return;
    setRunning(true);
    setCellError(null);
    try {
      const res = await onRunCell(code, resetRuntime);
      const splitSecret = /-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----/i.test(`${res.stdout}\n${res.stderr}`)
        || hasSensitiveCliText(`${res.stdout}\n${res.stderr}`, false);
      setLastResult(splitSecret
        ? { ...res, stdout: res.stdout ? CLI_REDACTED : "", stderr: res.stderr ? CLI_REDACTED : "" }
        : { ...res, stdout: redactSensitiveText(res.stdout), stderr: redactSensitiveText(res.stderr) });
    } catch (err) {
      setCellError(redactSensitiveText(err instanceof Error ? err.message : String(err)));
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="colab-scratchpad" data-testid="colab-scratchpad">
      <div className="d5-toolbar">
        <div>
          <strong>{t("studio.scratchpadTitle")}</strong>
          <p className="d5-subcopy">{t("studio.scratchpadHint")}</p>
        </div>
        <div className="colab-console-actions">
          {SCRATCHPAD_SNIPPETS.map((snippet) => (
            <button
              key={snippet.label}
              type="button"
              className="bottom-panel-btn"
              disabled={running || busy}
              onClick={() => onChangeCode(snippet.code)}
            >
              {snippet.label}
            </button>
          ))}
        </div>
      </div>

      <textarea
        className="colab-scratchpad-editor"
        aria-label={t("studio.scratchpadTitle")}
        rows={4}
        value={code}
        disabled={running}
        onChange={(e) => onChangeCode(e.currentTarget.value)}
        onKeyDown={(e) => {
          if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
            e.preventDefault();
            void execute(false);
          }
        }}
      />

      <div className="d5-actions">
        <button
          type="button"
          className="primary-action"
          disabled={running || busy || !code.trim()}
          onClick={() => void execute(false)}
        >
          {running ? t("studio.scratchpadRunning") : t("studio.scratchpadRun")}
        </button>
        {activeRuntime?.active && (
          <button
            type="button"
            className="secondary-action"
            disabled={running || busy || !code.trim()}
            onClick={() => void execute(true)}
          >
            {t("studio.scratchpadReset")}
          </button>
        )}
        {(lastResult || cellError) && (
          <button
            type="button"
            className="bottom-panel-btn"
            onClick={() => {
              setLastResult(null);
              setCellError(null);
            }}
          >
            {t("studio.scratchpadClear")}
          </button>
        )}
        {lastResult && (
          <span className="d5-badge">
            {lastResult.reused_runtime
              ? t("studio.scratchpadReused", {
                  spec: lastResult.runtime_spec,
                  ms: lastResult.duration_ms,
                })
              : t("studio.scratchpadFresh", {
                  spec: lastResult.runtime_spec,
                  ms: lastResult.duration_ms,
                })}
          </span>
        )}
      </div>

      {cellError && <div className="action-error">{cellError}</div>}
      {lastResult && (lastResult.stdout || lastResult.stderr) && (
        <pre className={`colab-scratchpad-output${lastResult.ok ? "" : " is-err"}`}>
          {[lastResult.stdout, lastResult.stderr].filter(Boolean).join("\n")}
        </pre>
      )}
    </div>
  );
}
