import { useEffect, useMemo, useState, type ReactNode } from "react";
import { redactSensitiveText } from "./cliRedaction";
import {
  DesktopIpcError,
  desktopIpc,
  type StudioHfCatalogFile,
  type StudioHfHardwareFit,
  type StudioHfPullResult,
  type StudioHfPulledItem,
  type StudioHfSearchItem,
  type StudioHfTreeResult,
} from "./desktopIpc";
import { hfBrowserStrings, type HfBrowserLabels } from "./hfBrowserStrings";
import { useI18n } from "./i18n";
import { BRAND_META, detectModelBrand, isSafeAvatarDataUrl, OfficialBrandMark } from "./studio/modelLogos";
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

export function formatCompactCount(count: number): string {
  if (!Number.isFinite(count) || count < 0) return "0";
  if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(1)}M`;
  if (count >= 1_000) return `${(count / 1_000).toFixed(1)}K`;
  return count.toLocaleString();
}

export function ModelAvatar({
  repoId,
  family,
  avatarDataUrl,
  size = "md",
}: {
  repoId: string;
  family?: string;
  avatarDataUrl?: string;
  size?: "sm" | "md" | "lg";
}) {
  const brand = detectModelBrand(repoId, family);
  const meta = BRAND_META[brand];
  const [imgFailed, setImgFailed] = useState(false);
  useEffect(() => { setImgFailed(false); }, [avatarDataUrl]);
  const showPhoto = Boolean(!imgFailed && isSafeAvatarDataUrl(avatarDataUrl));
  const variant = showPhoto ? "photo" : brand === "generic" ? "generic" : "brand";

  return (
    <span
      aria-hidden="true"
      data-brand={brand}
      className={`hf-avatar hf-avatar-${size} hf-avatar-${variant}`}
      style={showPhoto ? undefined : { backgroundColor: meta.bg, color: meta.fg, borderColor: meta.border }}
    >
      {showPhoto
        ? <img src={avatarDataUrl} alt="" className="hf-avatar-img" onError={() => setImgFailed(true)} />
        : <OfficialBrandMark brand={brand} />}
    </span>
  );
}

export type HfHardware = { vramMb?: number; ramMb?: number; unified?: boolean };

export function HfHardwareBar({ hardware, labels }: { hardware: HfHardware; labels: HfBrowserLabels }) {
  const { vramMb, ramMb, unified } = hardware;
  return (
    <div className="d5-actions hf-hw-bar">
      {ramMb && (
        <span className="d5-badge" title={labels.hardware}>
          {unified ? labels.unified : labels.ram} {formatBytesCompact(ramMb * 1024 ** 2)}
        </span>
      )}
      {vramMb && !unified && (
        <span className="d5-badge" title={labels.hardware}>
          {labels.vram} {formatBytesCompact(vramMb * 1024 ** 2)}
        </span>
      )}
      {!ramMb && !vramMb && <span className="d5-subcopy">{labels.hardwareUnknown}</span>}
    </div>
  );
}

export function FitBadge({ fit, labels }: { fit: StudioHfHardwareFit; labels: HfBrowserLabels }) {
  return (
    <span
      className="hf-fit-pill"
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
    <details className="hf-file-group">
      <summary>{label} ({files.length})</summary>
      <ul className="hf-file-list">
        {files.map((file) => (
          <li key={file.path}>
            <code>{file.path}</code> · {file.size_bytes ? formatBytesCompact(file.size_bytes) : labels.diskSizeUnknown}
          </li>
        ))}
      </ul>
    </details>
  );
}

type DownloadOption = {
  key: string;
  kind: "gguf" | "safetensors" | "dataset" | "pinned_all";
  label: string;
  sizeBytes: number;
  path?: string;
  shardCount?: number;
  recommended?: boolean;
  fit?: StudioHfHardwareFit;
};

type Props = {
  item: StudioHfSearchItem;
  hardware: HfHardware;
  ready?: boolean;
  pulling: boolean;
  pulledEntry?: StudioHfPulledItem | null;
  onSelectBaseModel?: (modelIdOrPath: string) => void;
  onPull: (option: { path?: string }) => Promise<StudioHfPullResult | undefined>;
};

function safeHubUrl(repoId: string, kind: "model" | "dataset"): string {
  const segments = repoId.split("/").filter(Boolean).map((segment) => encodeURIComponent(segment));
  const prefix = kind === "dataset" ? "datasets/" : "";
  return `https://huggingface.co/${prefix}${segments.join("/")}`;
}

const README_PREVIEW_BLOCKS = 10;

type ReadmeBlock =
  | { kind: "heading"; text: string }
  | { kind: "list"; items: string[] }
  | { kind: "paragraph"; text: string };

function parseSafeReadme(markdown: string): ReadmeBlock[] {
  const cleaned = markdown
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/<\/?[a-zA-Z](?:[^>"']|"[^"]*"|'[^']*')*>/g, "")
    .replace(/\[!\[[^\]\n]*\]\((?:[^()\n]|\([^()\n]*\))*\)\]\((?:[^()\n]|\([^()\n]*\))*\)/g, "")
    .replace(/!\[[^\]\n]*\]\((?:[^()\n]|\([^()\n]*\))*\)/g, "");
  const blocks: ReadmeBlock[] = [];
  let previous: ReadmeBlock | undefined;
  let fenced = false;

  for (const rawLine of cleaned.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line.startsWith("```")) {
      fenced = !fenced;
      previous = undefined;
      continue;
    }
    if (!line) {
      previous = undefined;
      continue;
    }

    const heading = !fenced && line.match(/^#{1,4}\s+(.+)$/);
    const listItem = !fenced && line.match(/^(?:[-*+]|\d+\.)\s+(.+)$/);
    if (heading) {
      previous = { kind: "heading", text: heading[1] };
    } else if (listItem) {
      if (previous?.kind === "list") {
        previous.items.push(listItem[1]);
        continue;
      }
      previous = { kind: "list", items: [listItem[1]] };
    } else {
      if (previous?.kind === "paragraph") {
        previous.text += ` ${line}`;
        continue;
      }
      previous = { kind: "paragraph", text: line };
    }
    blocks.push(previous);
  }

  return blocks;
}

function renderInlineMarkdown(text: string): ReactNode[] {
  const plainLinks = text.replace(/\[([^\]\n]+)\]\((?:[^()\n]|\([^()\n]*\))*\)/g, "$1");
  const nodes: ReactNode[] = [];
  let offset = 0;
  for (const match of plainLinks.matchAll(/`([^`]+)`|\*\*([^*]+)\*\*/g)) {
    const index = match.index;
    if (index > offset) nodes.push(plainLinks.slice(offset, index));
    nodes.push(match[1] !== undefined
      ? <code key={index}>{match[1]}</code>
      : <strong key={index}>{match[2]}</strong>);
    offset = index + match[0].length;
  }
  if (offset < plainLinks.length) nodes.push(plainLinks.slice(offset));
  return nodes;
}

export function HfModelBrowser({
  item,
  hardware,
  ready = true,
  pulling,
  pulledEntry,
  onSelectBaseModel,
  onPull,
}: Props) {
  const { language, t } = useI18n();
  const labels = hfBrowserStrings[language];
  const [tree, setTree] = useState<StudioHfTreeResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [selectedKey, setSelectedKey] = useState("");
  const [readmeExpanded, setReadmeExpanded] = useState(false);
  const [pulledState, setPulledState] = useState<{ basePath?: string; impactPath?: string } | null>(null);
  const { repo_id: repoId, sha: revision, kind } = item;
  const hasValidSha = /^[0-9a-f]{40}$/.test(revision);

  useEffect(() => {
    setTree(null);
    setError("");
    setSelectedKey("");
    setReadmeExpanded(false);
    setPulledState(null);
    if (!ready || !hasValidSha) {
      setLoading(false);
      return;
    }
    let active = true;
    setLoading(true);
    void (async () => {
      try {
        const next = await desktopIpc.hfModelTree({
          repoId,
          revision,
          kind,
          ...(hardware.ramMb ? { ramMb: hardware.ramMb } : {}),
          ...(hardware.vramMb ? { vramMb: hardware.vramMb } : {}),
          ...(hardware.unified !== undefined ? { unified: hardware.unified } : {}),
        });
        if (!Array.isArray(next?.gguf_variants) || !next.safetensors_bundle) {
          throw new Error(t("common.error.action"));
        }
        if (active) setTree(next);
      } catch (err) {
        if (active) setError(formatHfError(err, t("common.error.action")));
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => { active = false; };
  }, [ready, repoId, revision, kind, hasValidSha, hardware.ramMb, hardware.vramMb, hardware.unified, t]);

  const readmeBlocks = useMemo(() => parseSafeReadme(tree?.readme_markdown ?? ""), [tree?.readme_markdown]);
  const visibleReadmeBlocks = readmeExpanded ? readmeBlocks : readmeBlocks.slice(0, README_PREVIEW_BLOCKS);

  const downloadOptions = useMemo<DownloadOption[]>(() => {
    const options: DownloadOption[] = [];
    if (tree) {
      const dedupedGguf = tree.gguf_variants
        .filter((variant) => !variant.shard_count || /-00001-of-\d{5}\.gguf$/i.test(variant.path))
        .sort((a, b) => {
          if (a.recommended !== b.recommended) return a.recommended ? -1 : 1;
          return (a.variant_size_bytes ?? a.size_bytes) - (b.variant_size_bytes ?? b.size_bytes);
        });
      for (const variant of dedupedGguf) {
        const sizeBytes = variant.variant_size_bytes ?? variant.size_bytes;
        const sizeText = sizeBytes ? formatBytesCompact(sizeBytes) : labels.diskSizeUnknown;
        const shardText = variant.shard_count ? ` · ${variant.shard_count} ${labels.shards}` : "";
        const recText = variant.recommended ? ` · ★ ${labels.recommended}` : "";
        options.push({
          key: `gguf:${variant.path}`,
          kind: "gguf",
          label: `GGUF · ${variant.quant} · ${labels[variant.quality_tier]} · ${sizeText}${recText}${shardText}`,
          sizeBytes,
          path: variant.path,
          shardCount: variant.shard_count,
          recommended: variant.recommended,
          fit: variant.hardware_fit,
        });
      }
      if (tree.safetensors_bundle.files.length > 0) {
        const bundleName = tree.safetensors_bundle.is_lora_adapter
          ? labels.adapterBundle
          : labels.safeTensorsBundle;
        const total = tree.safetensors_bundle.total_bytes;
        options.push({
          key: "bundle:safetensors",
          kind: "safetensors",
          label: `${bundleName} · ${tree.safetensors_bundle.files.length} ${labels.allSafeFiles} · ${formatBytesCompact(total)}`,
          sizeBytes: total,
          fit: tree.safetensors_bundle.hardware_fit,
        });
      }
      if (kind === "dataset" && tree.dataset_files.length > 0) {
        const total = tree.dataset_files.reduce((sum, f) => sum + (f.size_bytes || 0), 0);
        options.push({
          key: "bundle:dataset",
          kind: "dataset",
          label: `${labels.datasetFiles} (${tree.dataset_files.length}) · ${total ? formatBytesCompact(total) : labels.diskSizeUnknown}`,
          sizeBytes: total,
        });
      }
    }
    const fallbackCanPull = hasValidSha && (kind === "dataset" || item.has_safetensors || item.has_gguf);
    if (!options.length && fallbackCanPull) {
      const sizeBytes = item.total_safetensors_bytes || item.total_gguf_bytes || 0;
      options.push({
        key: "pinned:all",
        kind: "pinned_all",
        label: `${t("studio.hf.pullPinnedAction")}${sizeBytes ? ` · ${formatBytesCompact(sizeBytes)}` : ""}`,
        sizeBytes,
      });
    }
    return options;
  }, [tree, kind, hasValidSha, item.has_safetensors, item.has_gguf, item.total_safetensors_bytes, item.total_gguf_bytes, labels, t]);

  useEffect(() => {
    if (!downloadOptions.length) {
      setSelectedKey("");
      return;
    }
    if (!downloadOptions.some((opt) => opt.key === selectedKey)) {
      setSelectedKey(downloadOptions[0].key);
    }
  }, [downloadOptions, selectedKey]);

  const selected = downloadOptions.find((opt) => opt.key === selectedKey) ?? downloadOptions[0];
  const canDownload = ready && Boolean(selected) && hasValidSha;

  async function handleDownload(option: DownloadOption) {
    const result = await onPull(option.path ? { path: option.path } : {});
    if (!result) return;
    const separator = result.local_dir.includes("\\") ? "\\" : "/";
    const file = option.path ? result.files?.find(({ path }) => path === option.path) : undefined;
    const resolvedFile = file
      ? [result.local_dir, ...file.path.split("/")].join(separator)
      : undefined;
    const impactPath = option.path && !option.shardCount ? resolvedFile : result.local_dir;
    const basePath = option.path ? resolvedFile ?? result.local_dir : result.local_dir;
    setPulledState({ basePath, impactPath });
  }

  const shortTitle = repoId.includes("/") ? repoId.split("/").slice(1).join("/") : repoId;
  const familyLabel = item.model_family_hint === "vlm"
    ? labels.familyVlm
    : item.model_family_hint === "whisper_asr"
      ? labels.familyWhisper
      : labels.familyTextLlm;
  const formatTags = [
    ...(item.has_gguf ? ["GGUF"] : []),
    ...(item.has_safetensors ? ["Safetensors"] : []),
  ];
  const capabilityTags = item.tags
    .filter((tag) => !/^(safetensors|gguf|license:|region:|arxiv:|base_model:)/i.test(tag))
    .slice(0, 6);

  const usableBasePath = pulledState?.basePath
    ?? (pulledEntry?.base_model_path === undefined ? pulledEntry?.local_dir : pulledEntry?.base_model_path)
    ?? undefined;
  const impactPath = pulledState?.impactPath
    ?? (pulledEntry?.artifact_path === undefined ? pulledEntry?.local_dir : pulledEntry?.artifact_path)
    ?? undefined;
  const isDownloaded = Boolean(pulledState || pulledEntry);

  return (
    <section className="hf-detail-pane" aria-label={labels.inspect}>
      <header className="hf-hero">
        <div className="hf-hero-main">
          <ModelAvatar repoId={repoId} family={item.model_family_hint} avatarDataUrl={item.avatar_data_url} size="lg" />
          <div className="hf-hero-title">
            <h3>{shortTitle}</h3>
            <code className="hf-repo-id">{repoId}</code>
          </div>
        </div>
        <a
          className="secondary-action hf-web-link"
          href={safeHubUrl(repoId, kind)}
          target="_blank"
          rel="noopener noreferrer"
        >
          {labels.openOnWeb} ↗
        </a>
      </header>

      <div className="hf-stats-strip">
        <span className="d5-badge">↓ {formatCompactCount(item.downloads)}</span>
        <span className="d5-badge">♥ {formatCompactCount(item.likes)}</span>
        {item.license && <span className="d5-badge">{item.license}</span>}
        {hasValidSha && (
          <span className="d5-badge" title={revision}>
            SHA {revision.slice(0, 10)}
          </span>
        )}
        {isDownloaded && <span className="d5-badge hf-downloaded-badge">{labels.downloaded}</span>}
      </div>

      <div className="hf-download-card">
        <div className="hf-section-head">
          <strong>{labels.downloadOptions}</strong>
          <span className="d5-badge">{labels.downloadTargetLocal}</span>
        </div>

        {loading && <p className="d5-subcopy" role="status">{labels.loading}</p>}
        {error && <p className="action-error" role="alert">{error}</p>}

        {downloadOptions.length > 0 && (
          <select
            className="hf-quant-select"
            aria-label={labels.selectFormatLabel}
            value={selected?.key ?? ""}
            onChange={(event) => setSelectedKey(event.target.value)}
            disabled={pulling}
          >
            {downloadOptions.map((option) => (
              <option key={option.key} value={option.key}>
                {option.label}
              </option>
            ))}
          </select>
        )}

        <div className="hf-download-footer">
          <div className="d5-actions">
            {selected?.fit && <FitBadge fit={selected.fit} labels={labels} />}
          </div>
          <div className="d5-actions">
            {usableBasePath && onSelectBaseModel && (
              <button
                type="button"
                className="secondary-action"
                onClick={() => onSelectBaseModel(usableBasePath)}
              >
                {t("studio.hf.useAsBaseModel")}
              </button>
            )}
            {impactPath && <HfImpactImportButton path={impactPath} />}
            <button
              type="button"
              className="primary-action hf-download-btn"
              disabled={!canDownload || pulling}
              onClick={() => selected && void handleDownload(selected)}
            >
              {pulling
                ? labels.downloadingAction
                : selected?.kind === "gguf"
                  ? `${labels.downloadQuant}${selected.sizeBytes ? ` (${formatBytesCompact(selected.sizeBytes)})` : ""}`
                  : `${labels.downloadAction}${selected?.sizeBytes ? ` (${formatBytesCompact(selected.sizeBytes)})` : ""}`}
            </button>
          </div>
        </div>
      </div>

      <div className="hf-details-card">
        <h4>{labels.detailsHeading}</h4>
        <div className="hf-details-grid">
          {item.parameter_count_hint && (
            <div className="hf-meta-item">
              <span className="hf-meta-label">{labels.parameters}</span>
              <span className="d5-badge">{item.parameter_count_hint}</span>
            </div>
          )}
          {kind === "model" && (
            <div className="hf-meta-item">
              <span className="hf-meta-label">{labels.family}</span>
              <span className="d5-badge">{familyLabel}</span>
            </div>
          )}
          {formatTags.length > 0 && (
            <div className="hf-meta-item">
              <span className="hf-meta-label">{labels.formats}</span>
              <span className="d5-badge">{formatTags.join(" · ")}</span>
            </div>
          )}
          {item.license && (
            <div className="hf-meta-item">
              <span className="hf-meta-label">{labels.license}</span>
              <span className="d5-badge">{item.license}</span>
            </div>
          )}
        </div>
        {capabilityTags.length > 0 && (
          <div className="d5-actions">
            <span className="hf-meta-label">{labels.capabilities}</span>
            {capabilityTags.map((tag) => (
              <span key={tag} className="d5-badge">{tag}</span>
            ))}
          </div>
        )}
        <p className="d5-subcopy">{labels.securityNote}</p>
      </div>

      {readmeBlocks.length > 0 && (
        <div className="hf-readme-card" data-testid="hf-readme-card">
          <h4>{labels.readmeHeading}</h4>
          <div className="hf-readme-body">
            {visibleReadmeBlocks.map((block, index) => {
              if (block.kind === "heading") {
                return <h5 key={index}>{renderInlineMarkdown(block.text)}</h5>;
              }
              if (block.kind === "list") {
                return (
                  <ul key={index}>
                    {block.items.map((itemText, itemIdx) => (
                      <li key={itemIdx}>{renderInlineMarkdown(itemText)}</li>
                    ))}
                  </ul>
                );
              }
              return <p key={index}>{renderInlineMarkdown(block.text)}</p>;
            })}
          </div>
          {readmeBlocks.length > README_PREVIEW_BLOCKS && (
            <button
              type="button"
              className="secondary-action hf-readme-toggle"
              aria-expanded={readmeExpanded}
              onClick={() => setReadmeExpanded((prev) => !prev)}
            >
              {readmeExpanded ? labels.readmeCollapse : labels.readmeExpand}
            </button>
          )}
        </div>
      )}

      {tree && (
        <div className="hf-files-card">
          <h4>{labels.files}</h4>
          {!!tree.safetensors_bundle.files.length && (
            <CatalogFiles
              label={tree.safetensors_bundle.is_lora_adapter ? labels.adapterBundle : labels.safeTensorsBundle}
              files={tree.safetensors_bundle.files}
              labels={labels}
            />
          )}
          <CatalogFiles label={labels.configFiles} files={tree.config_files} labels={labels} />
          <CatalogFiles label={labels.datasetFiles} files={tree.dataset_files} labels={labels} />
          {!tree.safetensors_bundle.files.length && !tree.config_files.length && !tree.dataset_files.length && (
            <p className="d5-subcopy">{labels.noFiles}</p>
          )}
          {!!tree.blocked_files.length && (
            <details className="hf-file-group">
              <summary>{labels.blockedFiles} ({tree.blocked_files.length})</summary>
              <ul className="hf-file-list">
                {tree.blocked_files.map(({ path, reason }) => (
                  <li key={path}>
                    <code>{path}</code> · {labels[reason as keyof HfBrowserLabels] ?? reason}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}
    </section>
  );
}
