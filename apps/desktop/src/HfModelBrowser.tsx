import { useEffect, useState } from "react";
import { redactSensitiveText } from "./cliRedaction";
import {
  DesktopIpcError,
  desktopIpc,
  type StudioHfCatalogFile,
  type StudioHfGgufVariant,
  type StudioHfHardwareFit,
  type StudioHfPullResult,
  type StudioHfSearchItem,
  type StudioHfTreeResult,
} from "./desktopIpc";
import { hfBrowserStrings, type HfBrowserLabels } from "./hfBrowserStrings";
import { useI18n } from "./i18n";
import { pushToast } from "./workbenchBus";

export function formatHfError(error: unknown, fallback: string): string {
  if (error instanceof DesktopIpcError) {
    return redactSensitiveText(`${error.diagnostic.code}: ${error.diagnostic.summary}`);
  }
  if (error instanceof Error && error.message.trim()) return redactSensitiveText(error.message);
  return fallback;
}

export function formatBytesCompact(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

export type HfHardware = { vramMb?: number; ramMb?: number; unified?: boolean };

export function HfHardwareBar({ hardware, labels }: { hardware: HfHardware; labels: HfBrowserLabels }) {
  const { vramMb, ramMb, unified } = hardware;
  return (
    <div className="d5-actions">
      <strong>{labels.hardware}</strong>
      {ramMb && <span className="d5-badge">{unified ? labels.unified : labels.ram} {formatBytesCompact(ramMb * 1024 ** 2)}</span>}
      {vramMb && !unified && <span className="d5-badge">{labels.vram} {formatBytesCompact(vramMb * 1024 ** 2)}</span>}
      {!ramMb && !vramMb && <span className="d5-subcopy">{labels.hardwareUnknown}</span>}
    </div>
  );
}

function FitBadge({ fit, labels }: { fit: StudioHfHardwareFit; labels: HfBrowserLabels }) {
  return (
    <span
      className="d5-badge"
      title={fit.fit_tier !== "UNKNOWN" ? `${labels.estimatedMemory} ${formatBytesCompact(fit.estimated_memory_bytes)}` : undefined}
      data-fit-tier={fit.fit_tier}
    >
      {labels[fit.fit_tier]}
    </span>
  );
}

export function HfImpactImportButton({ path }: { path: string }) {
  const { language, t } = useI18n();
  const labels = hfBrowserStrings[language];
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function importArtifact() {
    setBusy(true);
    setError("");
    try {
      await desktopIpc.impactImportArtifact({ path });
      pushToast({ kind: "success", title: labels.imported });
    } catch (err) {
      setError(formatHfError(err, t("common.error.action")));
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <button type="button" className="secondary-action" disabled={busy} onClick={() => void importArtifact()}>
        {labels.importImpact}
      </button>
      {error && <span className="action-error" role="alert">{error}</span>}
    </>
  );
}

function CatalogFiles({ label, files, labels }: { label: string; files: StudioHfCatalogFile[]; labels: HfBrowserLabels }) {
  if (!files.length) return null;
  return (
    <details>
      <summary>{label} ({files.length})</summary>
      <ul>
        {files.map((file) => (
          <li key={file.path}>
            <code>{file.path}</code> · {file.size_bytes ? formatBytesCompact(file.size_bytes) : labels.diskSizeUnknown}
          </li>
        ))}
      </ul>
    </details>
  );
}

type Props = {
  item: StudioHfSearchItem;
  hardware: HfHardware;
  pulling: boolean;
  onPull: (variant: StudioHfGgufVariant) => Promise<StudioHfPullResult | undefined>;
  onClose: () => void;
};

export function HfModelBrowser({ item, hardware, pulling, onPull, onClose }: Props) {
  const { language, t } = useI18n();
  const labels = hfBrowserStrings[language];
  const [tree, setTree] = useState<StudioHfTreeResult | null>(null);
  const [error, setError] = useState("");
  const [pulled, setPulled] = useState<Record<string, string>>({});
  const { repo_id: repoId, sha: revision, kind } = item;

  useEffect(() => {
    let active = true;
    setError("");
    void (async () => {
      try {
        const next = await desktopIpc.hfModelTree({ repoId, revision, kind, ...hardware });
        if (!Array.isArray(next?.gguf_variants) || !next.safetensors_bundle) {
          throw new Error(t("common.error.action"));
        }
        if (active) setTree(next);
      } catch (err) {
        if (active) setError(formatHfError(err, t("common.error.action")));
      }
    })();
    return () => { active = false; };
  }, [repoId, revision, kind, hardware, t]);

  async function download(variant: StudioHfGgufVariant) {
    const result = await onPull(variant);
    const file = result?.files?.find(({ path }) => path === variant.path);
    if (file && result && !variant.shard_count) {
      const separator = result.local_dir.includes("\\") ? "\\" : "/";
      setPulled((previous) => ({
        ...previous,
        [variant.path]: [result.local_dir, ...file.path.split("/")].join(separator),
      }));
    }
  }

  const variants = tree?.gguf_variants.filter((variant) =>
    !variant.shard_count || /-00001-of-\d{5}\.gguf$/i.test(variant.path),
  );

  return (
    <section className="d5-panel hf-inspector" aria-label={labels.inspect}>
      <div className="hf-section-head">
        <strong><code>{repoId}</code></strong>
        <button type="button" className="secondary-action" onClick={onClose}>{labels.close}</button>
      </div>
      {error && <p className="action-error" role="alert">{error}</p>}
      {!tree && !error && <p className="d5-subcopy" role="status">{labels.loading}</p>}
      {tree && (
        <div className="hf-inspector-grid">
          <div className="hf-stack">
            <h4>{labels.quants}</h4>
            {!variants?.length && <p className="d5-subcopy">{labels.noGguf}</p>}
            {variants?.map((variant) => {
              const size = variant.variant_size_bytes ?? variant.size_bytes;
              return (
                <div key={variant.path} className="hf-variant">
                  <div className="d5-actions">
                    <strong>{variant.quant}</strong>
                    {variant.recommended && <span className="d5-badge">{labels.recommended}</span>}
                    <FitBadge fit={variant.hardware_fit} labels={labels} />
                  </div>
                  <div className="d5-subcopy">
                    <code>{variant.path}</code> · {size ? formatBytesCompact(size) : labels.diskSizeUnknown}
                    {" · "}{labels[variant.quality_tier]}
                    {variant.shard_count ? ` · ${variant.shard_count} ${labels.shards}` : ""}
                  </div>
                  <div className="d5-actions">
                    <button type="button" className="secondary-action" disabled={pulling} onClick={() => void download(variant)}>
                      {labels.downloadQuant}
                    </button>
                    {pulled[variant.path] && <HfImpactImportButton path={pulled[variant.path]} />}
                  </div>
                </div>
              );
            })}
          </div>
          <div className="hf-stack">
            <h4>{labels.files}</h4>
            {!!tree.safetensors_bundle.files.length && (
              <>
                <FitBadge fit={tree.safetensors_bundle.hardware_fit} labels={labels} />
                <CatalogFiles
                  label={tree.safetensors_bundle.is_lora_adapter ? labels.adapterBundle : labels.safeTensorsBundle}
                  files={tree.safetensors_bundle.files}
                  labels={labels}
                />
              </>
            )}
            <CatalogFiles label={labels.configFiles} files={tree.config_files} labels={labels} />
            <CatalogFiles label={labels.datasetFiles} files={tree.dataset_files} labels={labels} />
            {!tree.safetensors_bundle.files.length && !tree.config_files.length && !tree.dataset_files.length && (
              <p className="d5-subcopy">{labels.noFiles}</p>
            )}
            {!!tree.blocked_files.length && (
              <details>
                <summary>{labels.blockedFiles} ({tree.blocked_files.length})</summary>
                <ul>
                  {tree.blocked_files.map(({ path, reason }) => (
                    <li key={path}><code>{path}</code> · {labels[reason as keyof HfBrowserLabels] ?? reason}</li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
