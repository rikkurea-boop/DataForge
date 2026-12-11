import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  desktopIpc,
  type StudioHfArtifactKind,
  type StudioHfDownloadsResult,
  type StudioHfDownload,
  type StudioHfPullResult,
  type StudioHfPushResult,
  type StudioHfSearchItem,
  type StudioHfStatus,
  type StudioRun,
  type StudioVector,
} from "./desktopIpc";
import { useI18n } from "./i18n";
import { pushToast } from "./workbenchBus";
import {
  formatBytesCompact,
  formatCompactCount,
  formatHfError as formatError,
  HfHardwareBar,
  HfImpactImportButton,
  HfModelBrowser,
  ModelAvatar,
  type HfHardware,
} from "./HfModelBrowser";
import { hfBrowserStrings } from "./hfBrowserStrings";

const STARTER_FILTERS = ["all", "gguf", "safetensors", "vlm", "whisper_asr", "vietnamese"] as const;
type StarterFilter = typeof STARTER_FILTERS[number];
type SearchSort = "hub" | "downloads" | "likes" | "smallest";
type ExplorerSubView = "explore" | "library" | "downloads";
type BrowseMode = "trending" | "search";
type RepositoryKind = StudioHfSearchItem["kind"] | "lora";

function matchesStarterFilter(item: StudioHfSearchItem, filter: StarterFilter) {
  if (item.kind === "dataset") return true;
  switch (filter) {
    case "all": return true;
    case "gguf": return item.has_gguf;
    case "safetensors": return item.has_safetensors;
    case "vlm":
    case "whisper_asr": return item.model_family_hint === filter;
    case "vietnamese":
      return item.tags.some((tag) => /^(vi|language:vi|vietnamese)$/i.test(tag)) || /vietnamese|vistral|vinallama/i.test(item.repo_id);
  }
}

function isLoraAdapter(item: StudioHfSearchItem) {
  return item.kind === "model" && (
    item.tags.some((tag) => /^(lora|peft|base_model:adapter:.*)$/i.test(tag))
    || item.safetensors_files.some((path) => /(^|\/)adapter_model\.safetensors$/i.test(path))
  );
}

function resultSize(item: StudioHfSearchItem, filter: StarterFilter): number {
  const ggufFiles = item.gguf_files?.filter((file) => file.size > 0 && !/-\d{5}-of-\d{5}\.gguf$/i.test(file.path)) ?? [];
  const gguf = ggufFiles.length ? Math.min(...ggufFiles.map((file) => file.size)) : 0;
  const safetensors = item.total_safetensors_bytes;
  if (filter === "gguf") return gguf;
  if (filter === "safetensors") return safetensors;
  if ((item.has_gguf && !gguf) || (item.has_safetensors && !safetensors)) return 0;
  return Math.min(gguf || Infinity, safetensors || Infinity);
}

function isCancellable(download: StudioHfDownload) {
  return download.status === "downloading" || download.status === "queued";
}

type SearchPullProps = {
  ready: boolean;
  onSelectBaseModel: (modelIdOrPath: string) => void;
};

export function HuggingFaceHubSearchPullPanel({ ready, onSelectBaseModel }: SearchPullProps) {
  const { language, t } = useI18n();
  const labels = hfBrowserStrings[language];
  const mounted = useRef(false);
  const searchRequest = useRef(0);
  const searchTimer = useRef<number | undefined>(undefined);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  const [subView, setSubView] = useState<ExplorerSubView>("explore");
  const [libraryFallback, setLibraryFallback] = useState<
    Pick<StudioHfStatus, "pulled_models" | "pulled_datasets"> | null
  >(null);
  const [query, setQuery] = useState("");
  const [kind, setKind] = useState<RepositoryKind>("model");
  const hubKind = kind === "dataset" ? "dataset" : "model";
  const [filter, setFilter] = useState<StarterFilter>("all");
  const [sort, setSort] = useState<SearchSort>("hub");
  const [hardware, setHardware] = useState<HfHardware>({});
  const [library, setLibrary] = useState<StudioHfDownloadsResult | null>(null);
  const [stagedSizes, setStagedSizes] = useState<Record<string, number>>({});
  const [loadingSizes, setLoadingSizes] = useState(false);
  const [searching, setSearching] = useState(false);
  const [browseMode, setBrowseMode] = useState<BrowseMode>("trending");
  const [selectedItem, setSelectedItem] = useState<StudioHfSearchItem | null>(null);
  const [pulling, setPulling] = useState(false);
  const [results, setResults] = useState<StudioHfSearchItem[]>([]);
  const [lastPull, setLastPull] = useState<StudioHfPullResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const refreshDownloads = useCallback(async () => {
    try {
      const next = await desktopIpc.hfDownloadsList();
      if (!mounted.current) return;
      if (Array.isArray(next?.downloads)) {
        setLibrary(next);
        if (Array.isArray(next.pulled_models) && Array.isArray(next.pulled_datasets)) return;
      }
    } catch {
      // The older desktop bridge can still show its verified pulls via HF status.
    }
    if (!mounted.current) return;
    try {
      const next = await desktopIpc.studioHfStatus(false);
      if (mounted.current && next) {
        setLibraryFallback({ pulled_models: next.pulled_models, pulled_datasets: next.pulled_datasets });
      }
    } catch {
      // The legacy library lookup is optional.
    }
  }, []);

  useEffect(() => {
    if (ready) void refreshDownloads();
  }, [ready, refreshDownloads]);

  // Local-only hardware probe on mount so fit pills display immediately without outbound requests.
  useEffect(() => {
    if (!ready) return;
    let active = true;
    void (async () => {
      try {
        const probe = await desktopIpc.studioLocalProbe();
        const toMiB = (value: number | undefined) =>
          typeof value === "number" && Number.isFinite(value) && value > 0
            ? Math.round(value * 1024) : undefined;
        if (active) {
          setHardware({
            ramMb: toMiB(probe?.system_ram_gb),
            vramMb: toMiB(probe?.cuda_vram_gb),
            unified: probe?.apple_silicon === true || probe?.accelerator === "mps",
          });
        }
      } catch {
        if (active) setHardware({});
      }
    })();
    return () => { active = false; };
  }, [ready]);

  const hasActiveDownloads = library?.downloads.some(
    (download) => isCancellable(download) || download.status === "finalizing",
  );
  useEffect(() => {
    if (!ready || (!pulling && !hasActiveDownloads)) return;
    const timer = window.setInterval(() => void refreshDownloads(), 1500);
    return () => window.clearInterval(timer);
  }, [ready, pulling, hasActiveDownloads, refreshDownloads]);

  useEffect(() => {
    let active = true;
    setStagedSizes({});
    setLoadingSizes(false);
    if (sort !== "smallest" || !ready) return;
    const missing = results.filter((item) =>
      item.kind === "model" && matchesStarterFilter(item, filter)
      && !resultSize(item, filter) && /^[0-9a-f]{40}$/.test(item.sha),
    );
    if (!missing.length) return;
    setLoadingSizes(true);
    void (async () => {
      for (const item of missing) {
        try {
          const tree = await desktopIpc.hfModelTree({ repoId: item.repo_id, revision: item.sha, kind: item.kind });
          if (!active) return;
          const choices: number[] = [];
          if (filter !== "gguf" && tree?.safetensors_bundle?.total_bytes > 0) {
            choices.push(tree.safetensors_bundle.total_bytes);
          }
          if (filter !== "safetensors" && Array.isArray(tree?.gguf_variants)) {
            for (const variant of tree.gguf_variants) {
              const size = variant.variant_size_bytes ?? variant.size_bytes;
              if (size > 0) choices.push(size);
            }
          }
          if (choices.length) {
            setStagedSizes((previous) => ({ ...previous, [item.repo_id]: Math.min(...choices) }));
          }
        } catch {
          if (!active) return;
        }
      }
      if (active) setLoadingSizes(false);
    })();
    return () => { active = false; };
  }, [ready, results, sort, filter]);

  async function handleCancel(downloadId: string) {
    setErrorMsg(null);
    try {
      await desktopIpc.hfDownloadCancel({ downloadId, cleanupPartial: true });
      await refreshDownloads();
    } catch (err) {
      setErrorMsg(formatError(err, t("common.error.action")));
    }
  }

  const searchHub = useCallback(async (searchQuery: string, mode: BrowseMode, targetKind: RepositoryKind) => {
    const request = ++searchRequest.current;
    const isCurrent = () => mounted.current && searchRequest.current === request;
    setBrowseMode(mode);
    setSort((current) => {
      if (mode === "trending") return "hub";
      return current === "hub" ? "downloads" : current;
    });
    setSearching(true);
    setResults([]);
    setSelectedItem(null);
    setErrorMsg(null);
    try {
      const res = await desktopIpc.studioHfSearch({
        query: searchQuery,
        kind: targetKind === "lora" ? "model" : targetKind,
        limit: mode === "search" ? 20 : 40,
        safetensorsOnly: false,
      });
      if (!isCurrent()) return;
      const nextResults = Array.isArray(res?.results) ? res.results : [];
      setResults(targetKind === "lora" ? nextResults.filter(isLoraAdapter) : nextResults);
    } catch (err) {
      if (isCurrent()) setErrorMsg(formatError(err, t("common.error.action")));
    } finally {
      if (isCurrent()) setSearching(false);
    }
  }, [t]);

  useEffect(() => {
    if (!ready) {
      setSearching(false);
      setResults([]);
      setSelectedItem(null);
      return;
    }
    const cleaned = query.trim();
    if (cleaned) {
      searchTimer.current = window.setTimeout(() => {
        searchTimer.current = undefined;
        void searchHub(cleaned, "search", kind);
      }, 200);
    } else {
      void searchHub("__trending__", "trending", kind);
    }
    return () => {
      // Discard replies from an earlier search even while the next query is debouncing.
      ++searchRequest.current;
      window.clearTimeout(searchTimer.current);
      searchTimer.current = undefined;
    };
  }, [ready, query, kind, searchHub]);

  function handleClearSearch() {
    setQuery("");
  }

  async function handlePull(repoId: string, revision: string, pullKind: "model" | "dataset", files?: string) {
    const cleanRepo = repoId.trim();
    const cleanRev = revision.trim();
    if (!cleanRepo || !/^[0-9a-f]{40}$/.test(cleanRev)) {
      setErrorMsg(t("studio.hf.pinShaRequired"));
      return;
    }
    setPulling(true);
    setErrorMsg(null);
    try {
      const res = await desktopIpc.studioHfPull({
        repoId: cleanRepo,
        revision: cleanRev,
        kind: pullKind,
        ...(files === undefined ? {} : { files }),
      });
      if (!mounted.current) return;
      setLastPull(res);
      await refreshDownloads();
      if (!mounted.current) return;
      pushToast({ kind: "success", title: t("studio.hf.pullSuccess", { repo: cleanRepo }) });
      return res;
    } catch (err) {
      setErrorMsg(formatError(err, t("common.error.action")));
    } finally {
      setPulling(false);
      void refreshDownloads();
    }
  }

  const pulledModels = Array.isArray(library?.pulled_models) ? library.pulled_models
    : Array.isArray(libraryFallback?.pulled_models) ? libraryFallback.pulled_models : [];
  const pulledDatasets = Array.isArray(library?.pulled_datasets) ? library.pulled_datasets
    : Array.isArray(libraryFallback?.pulled_datasets) ? libraryFallback.pulled_datasets : [];
  const visibleResults = useMemo(() => {
    const filtered = results.filter((item) => item.kind === hubKind && matchesStarterFilter(item, filter));
    if (sort === "hub") return filtered;
    return filtered.sort((a, b) => {
      if (sort !== "smallest") return b[sort] - a[sort];
      const size = (item: StudioHfSearchItem) => stagedSizes[item.repo_id] || resultSize(item, filter) || Infinity;
      return size(a) - size(b) || b.downloads - a.downloads;
    });
  }, [results, hubKind, filter, sort, stagedSizes]);

  useEffect(() => {
    if (selectedItem && !visibleResults.includes(selectedItem)) setSelectedItem(null);
  }, [visibleResults, selectedItem]);

  const activeDownloadCount = library?.downloads.filter(
    (download) => isCancellable(download) || download.status === "finalizing",
  ).length ?? 0;
  const totalDownloadCount = library?.downloads.length ?? 0;
  const totalLibraryCount = pulledModels.length + pulledDatasets.length;
  const selectedPulledEntry = selectedItem
    ? (selectedItem.kind === "model" ? pulledModels : pulledDatasets).find(
        (entry) => entry.repo_id === selectedItem.repo_id && entry.revision === selectedItem.sha,
      ) ?? null
    : null;

  return (
    <div className="hf-explorer-shell" data-testid="hf-hub-search-pull">
      <div className="hf-topbar">
        {subView === "explore" && (
          <form
            className="hf-search-bar"
            onSubmit={(event) => {
              event.preventDefault();
              const cleaned = query.trim();
              if (!ready || !cleaned) return;
              window.clearTimeout(searchTimer.current);
              searchTimer.current = undefined;
              void searchHub(cleaned, "search", kind);
            }}
          >
            <input
              className="hf-search-input"
              value={query}
              aria-label={t("studio.hf.searchLabel")}
              placeholder={labels.searchPlaceholder}
              onChange={(e) => setQuery(e.target.value)}
            />
            {query.trim() && (
              <button
                type="button"
                className="hf-clear-btn"
                aria-label={labels.clearSearch}
                onClick={handleClearSearch}
              >
                ×
              </button>
            )}
            <select
              className="hf-kind-select"
              aria-label={t("studio.hf.kindLabel")}
              value={kind}
              onChange={(event) => {
                setKind(event.target.value as RepositoryKind);
                setFilter("all");
              }}
            >
              <option value="model">{t("studio.hf.kindModel")}</option>
              <option value="dataset">{t("studio.hf.kindDataset")}</option>
              <option value="lora">LoRA</option>
            </select>
          </form>
        )}
        <div className="hf-subtabs" role="tablist" aria-label={t("studio.hf.title")}>
          <button
            type="button"
            role="tab"
            aria-selected={subView === "explore"}
            className={subView === "explore" ? "hf-subtab is-active" : "hf-subtab"}
            onClick={() => setSubView("explore")}
          >
            {labels.discoverTab}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={subView === "library"}
            className={subView === "library" ? "hf-subtab is-active" : "hf-subtab"}
            onClick={() => setSubView("library")}
          >
            {labels.libraryTab} ({totalLibraryCount})
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={subView === "downloads"}
            className={subView === "downloads" ? "hf-subtab is-active" : "hf-subtab"}
            onClick={() => setSubView("downloads")}
          >
            {labels.downloadsTab}
            {(activeDownloadCount || totalDownloadCount) ? ` (${activeDownloadCount || totalDownloadCount})` : ""}
          </button>
        </div>
      </div>

      {subView === "explore" && (
        <div className="hf-controls-bar">
          <div
            role={kind === "dataset" ? undefined : "group"}
            aria-label={kind === "dataset" ? undefined : labels.filters}
            className="hf-chip-row"
          >
            {kind !== "dataset" && STARTER_FILTERS.map((preset) => (
              <button
                key={preset}
                type="button"
                className={filter === preset ? "hf-chip hf-chip-active" : "hf-chip"}
                aria-pressed={filter === preset}
                onClick={() => setFilter(preset)}
              >
                {preset === "all" ? labels.filterAll : labels[preset]}
              </button>
            ))}
          </div>
          <div className="studio-field hf-sort">
            <span aria-hidden="true">{labels.sortLabel}</span>
            <select aria-label={labels.sortLabel} value={sort} onChange={(event) => setSort(event.target.value as SearchSort)}>
              {browseMode === "trending" && <option value="hub">{labels.hubOrder}</option>}
              <option value="downloads">{labels.downloads}</option>
              <option value="likes">{labels.likes}</option>
              <option value="smallest">{labels.smallest}</option>
            </select>
          </div>
        </div>
      )}

      {errorMsg && (
        <div className="action-error hf-banner-error" role="alert">
          {errorMsg}
        </div>
      )}

      {lastPull && (
        <div className="hf-result hf-pull-toast">
          <strong>{t("studio.hf.pullSuccess", { repo: lastPull.repo_id })}</strong> ·{" "}
          <code>{lastPull.local_dir}</code> ({lastPull.files.length} {labels.allSafeFiles},{" "}
          {formatBytesCompact(lastPull.total_bytes)})
        </div>
      )}

      {subView === "explore" && (
        <div className="hf-explorer-split">
          <div className="hf-list-pane" role="region" aria-label={labels.hubResults}>
            {searching && <p className="d5-subcopy" role="status">{labels.searching}</p>}
            {loadingSizes && <p className="d5-subcopy" role="status">{labels.loadingSizes}</p>}
            {ready && !searching && !errorMsg && results.length === 0 && (
              <p className="d5-subcopy">{labels.noHubResults}</p>
            )}
            {!searching && results.length > 0 && visibleResults.length === 0 && (
              <div className="hf-filter-empty">
                <p className="d5-subcopy">{labels.noMatches}</p>
                <button type="button" className="secondary-action" onClick={() => setFilter("all")}>
                  {labels.showAllResults}
                </button>
              </div>
            )}

            <div className="hf-model-list">
              {visibleResults.map((item) => {
                const hasValidSha = /^[0-9a-f]{40}$/.test(item.sha);
                const isSelected = selectedItem?.repo_id === item.repo_id && selectedItem?.kind === item.kind;
                const shortName = item.repo_id.includes("/")
                  ? item.repo_id.split("/").slice(1).join("/")
                  : item.repo_id;
                const sizeValue = sort === "smallest"
                  ? stagedSizes[item.repo_id] || resultSize(item, filter)
                  : item.total_safetensors_bytes || item.total_gguf_bytes || 0;
                const recommendedQuant = item.gguf_files?.find((file) => file.recommended)?.quant;
                return (
                  <button
                    key={`${item.kind}:${item.repo_id}`}
                    type="button"
                    aria-pressed={isSelected}
                    disabled={!ready || !hasValidSha}
                    className={isSelected ? "hf-list-item is-selected" : "hf-list-item"}
                    onClick={() => setSelectedItem(item)}
                  >
                    <ModelAvatar repoId={item.repo_id} family={item.model_family_hint} avatarDataUrl={item.avatar_data_url} size="sm" />
                    <div className="hf-list-copy">
                      <div className="hf-list-title-row">
                        <strong className="hf-list-title">{shortName}</strong>
                        <span className="hf-mini-badges">
                          {item.has_gguf && (
                            <span className="d5-badge">{labels.gguf}{recommendedQuant ? ` · ${recommendedQuant}` : ""}</span>
                          )}
                          {item.has_safetensors && item.kind === "model" && (
                            <span className="d5-badge">{labels.safetensors}</span>
                          )}
                          {item.tags.includes("mlx") && <span className="d5-badge">MLX</span>}
                        </span>
                      </div>
                      <div className="hf-list-item-main">
                        <span className="hf-list-repo" title={item.repo_id}>{item.repo_id}</span>
                        <span className="hf-list-meta">
                          ↓ {formatCompactCount(item.downloads)} · ♥ {formatCompactCount(item.likes)}
                          {sizeValue > 0 && Number.isFinite(sizeValue) ? ` · ${formatBytesCompact(sizeValue)}` : ""}
                        </span>
                        {item.parameter_count_hint && <span className="d5-badge">{item.parameter_count_hint}</span>}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="hf-detail-pane-wrap">
            <HfHardwareBar hardware={hardware} labels={labels} />
            {selectedItem ? (
              <HfModelBrowser
                key={`${selectedItem.kind}:${selectedItem.repo_id}:${selectedItem.sha}`}
                item={selectedItem}
                hardware={hardware}
                ready={ready}
                pulling={pulling}
                pulledEntry={selectedPulledEntry}
                onSelectBaseModel={onSelectBaseModel}
                onPull={({ path }) => handlePull(
                  selectedItem.repo_id,
                  selectedItem.sha,
                  selectedItem.kind,
                  path ? (path.includes(",") || path.startsWith("[") ? JSON.stringify([path]) : path) : undefined,
                )}
              />
            ) : (
              <div className="hf-detail-empty" role="region" aria-label={labels.inspectQuants}>
                <p className="d5-subcopy">{labels.selectModelPrompt}</p>
              </div>
            )}
          </div>
        </div>
      )}

      {subView === "library" && (
        <section aria-label={labels.pulledLibrary} className="hf-subview-pane">
          <div className="hf-stack">
            <strong>{labels.pulledLibrary}</strong>
            {totalLibraryCount === 0 && <p className="d5-subcopy">{labels.noPulledItems}</p>}
            {pulledModels.map((item) => {
              const basePath = item.base_model_path === undefined ? item.local_dir : item.base_model_path;
              const artifactPath = item.artifact_path === undefined ? item.local_dir : item.artifact_path;
              return (
                <div key={item.local_dir} className="hf-card-row">
                  <div className="hf-card-copy">
                    <div className="d5-actions">
                      <code>{item.repo_id}</code>
                      <span className="d5-badge">{item.revision.slice(0, 10)}</span>
                      <span className="d5-badge">{formatBytesCompact(item.total_bytes)}</span>
                    </div>
                    {basePath?.toLowerCase().endsWith(".gguf") && (
                      <div className="d5-subcopy hf-subtitle"><code>{basePath.split(/[\\/]/).at(-1)}</code></div>
                    )}
                  </div>
                  <div className="d5-actions">
                    {basePath && (
                      <button type="button" className="secondary-action" onClick={() => onSelectBaseModel(basePath)}>
                        {t("studio.hf.useAsBaseModel")}
                      </button>
                    )}
                    {artifactPath && <HfImpactImportButton path={artifactPath} />}
                  </div>
                </div>
              );
            })}
            {pulledDatasets.map((item) => (
              <div key={item.local_dir} className="hf-card-row">
                <span className="d5-subcopy">
                  {t("studio.hf.kindDataset")} <code>{item.repo_id}</code> @ <code>{item.revision.slice(0, 10)}</code> →{" "}
                  <code>{item.local_dir}</code>
                </span>
              </div>
            ))}
          </div>
        </section>
      )}

      {subView === "downloads" && (
        <section aria-label={labels.downloadQueue} className="hf-subview-pane">
          <div className="hf-stack">
            <strong>{labels.downloadQueue}</strong>
            {library?.downloads.length ? library.downloads.map((download) => {
              const percent = download.downloaded_bytes != null && download.total_bytes && download.total_bytes > 0
                ? Math.min(100, Math.round((download.downloaded_bytes / download.total_bytes) * 100))
                : null;
              return (
                <div key={download.download_id} className="hf-card-row">
                  <div className="hf-card-copy">
                    <div className="d5-actions">
                      <code>{download.repo_id}</code>
                      {download.file && <code className="d5-subcopy">{download.file}</code>}
                      <span className="d5-badge">{labels[download.status]}</span>
                    </div>
                    {download.downloaded_bytes != null && (
                      <div className="d5-subcopy hf-subtitle">
                        {formatBytesCompact(download.downloaded_bytes)}
                        {download.total_bytes ? ` / ${formatBytesCompact(download.total_bytes)}` : ""}
                        {percent !== null ? ` (${percent}%)` : ""}
                      </div>
                    )}
                    {percent !== null && (
                      <div className="hf-progress-track" aria-hidden="true">
                        <div className="hf-progress-fill" style={{ width: `${percent}%` }} />
                      </div>
                    )}
                  </div>
                  {isCancellable(download) && (
                    <button type="button" className="secondary-action" onClick={() => void handleCancel(download.download_id)}>
                      {labels.cancel}
                    </button>
                  )}
                </div>
              );
            }) : <p className="d5-subcopy">{labels.emptyQueue}</p>}
          </div>
        </section>
      )}
    </div>
  );
}

type PushProps = {
  ready: boolean;
  runs: StudioRun[];
  vectors: StudioVector[];
};

export function HuggingFaceHubPushPanel({ ready, runs, vectors }: PushProps) {
  const { t } = useI18n();
  const [artifactKind, setArtifactKind] = useState<StudioHfArtifactKind>("lora_adapter");
  const [runId, setRunId] = useState("");
  const [vectorId, setVectorId] = useState("");
  const [sourcePath, setSourcePath] = useState("");
  const [repoId, setRepoId] = useState("");
  const [isPrivate, setIsPrivate] = useState(true);
  const [licenseId, setLicenseId] = useState("apache-2.0");
  const [commitMessage, setCommitMessage] = useState("");
  const [confirmedTarget, setConfirmedTarget] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [pushResult, setPushResult] = useState<StudioHfPushResult | null>(null);

  const matchingRuns = useMemo(() => {
    if (artifactKind === "lora_adapter") {
      return runs.filter((r) => r.kind === "finetune");
    }
    if (artifactKind === "gguf" || artifactKind === "hf_merged") {
      return runs.filter((r) => r.kind === "model_export");
    }
    return [];
  }, [artifactKind, runs]);

  useEffect(() => {
    if (!vectors.some((vector) => vector.vector_id === vectorId)) {
      setVectorId(vectors[0]?.vector_id ?? "");
    }
    if (!matchingRuns.some((run) => run.run_id === runId)) {
      setRunId(matchingRuns[0]?.run_id ?? "");
    }
  }, [matchingRuns, runId, vectorId, vectors]);

  const hasSource = Boolean(sourcePath.trim()) || (artifactKind === "steering_vector"
    ? vectors.some((vector) => vector.vector_id === vectorId)
    : matchingRuns.some((run) => run.run_id === runId));

  const pushTarget = JSON.stringify([artifactKind, runId, vectorId, sourcePath.trim(), repoId.trim(), isPrivate, licenseId, commitMessage.trim()]);
  const confirmed = confirmedTarget === pushTarget;
  // A changed target must require new consent, even if the user later restores it.
  useEffect(() => { setConfirmedTarget(null); }, [pushTarget, ready]);

  async function handlePush() {
    const cleanRepo = repoId.trim();
    if (!ready || busy || !cleanRepo || !confirmed || !hasSource) return;
    setConfirmedTarget(null);
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await desktopIpc.studioHfPush({
        repoId: cleanRepo,
        artifactKind,
        runId: artifactKind !== "steering_vector" && matchingRuns.some((run) => run.run_id === runId) ? runId : "",
        vectorId: artifactKind === "steering_vector" && vectors.some((vector) => vector.vector_id === vectorId) ? vectorId : "",
        sourcePath: sourcePath.trim(),
        private: isPrivate,
        license: licenseId,
        commitMessage: commitMessage.trim(),
        confirmation: "PUSH_HUGGINGFACE_HUB",
      });
      setPushResult(res);
      pushToast({ kind: "success", title: t("studio.hf.pushSuccess", { repo: res.repo_id }) });
    } catch (err) {
      setErrorMsg(formatError(err, t("common.error.action")));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="d5-panel hf-panel" data-testid="hf-hub-push">
      <div className="hf-section-head">
        <div>
          <strong>{t("studio.hf.pushTitle")}</strong>
          <p className="d5-subcopy hf-subtitle">
            {t("studio.hf.pushSubtitle")}
          </p>
        </div>
      </div>

      {errorMsg && (
        <div className="action-error" role="alert">
          {errorMsg}
        </div>
      )}

      <div className="studio-form-grid">
        <label className="studio-field">
          <span>{t("studio.hf.artifactKindLabel")}</span>
          <select
            value={artifactKind}
            onChange={(e) => setArtifactKind(e.target.value as StudioHfArtifactKind)}
          >
            <option value="lora_adapter">{t("studio.hf.kindLora")}</option>
            <option value="steering_vector">{t("studio.hf.kindSteering")}</option>
            <option value="gguf">{t("studio.hf.kindGguf")}</option>
            <option value="hf_merged">{t("studio.hf.kindHfMerged")}</option>
          </select>
        </label>

        {artifactKind === "steering_vector" ? (
          <label className="studio-field">
            <span>{t("eval.exportVectorLabel")}</span>
            <select
              value={vectorId}
              onChange={(e) => setVectorId(e.target.value)}
            >
              <option value="">{t("eval.exportNoneOption")}</option>
              {vectors.map((v) => (
                <option key={v.vector_id} value={v.vector_id}>
                  {v.trait} ({v.vector_id})
                </option>
              ))}
            </select>
          </label>
        ) : (
          <label className="studio-field">
            <span>{t("studio.hf.sourceRunLabel")}</span>
            <select
              value={runId}
              onChange={(e) => setRunId(e.target.value)}
            >
              <option value="">{t("eval.exportNoneOption")}</option>
              {matchingRuns.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id} · {r.base_model}
                </option>
              ))}
            </select>
          </label>
        )}

        <label className="studio-field">
          <span>{t("studio.hf.sourcePathLabel")}</span>
          <input
            value={sourcePath}
            placeholder="/abs/path/to/artifact (optional)"
            onChange={(e) => setSourcePath(e.target.value)}
          />
        </label>

        <label className="studio-field">
          <span>{t("studio.hf.targetRepoLabel")}</span>
          <input
            value={repoId}
            placeholder="username/my-dataforge-model"
            onChange={(e) => setRepoId(e.target.value)}
          />
        </label>

        <label className="studio-field">
          <span>{t("studio.hf.licenseLabel")}</span>
          <select
            value={licenseId}
            onChange={(e) => setLicenseId(e.target.value)}
          >
            <option value="apache-2.0">Apache-2.0</option>
            <option value="mit">MIT</option>
            <option value="other">Other</option>
          </select>
        </label>

        <label className="studio-field">
          <span>{t("studio.hf.commitMessageLabel")}</span>
          <input
            value={commitMessage}
            placeholder="Upload verified artifact from DataForge Studio"
            onChange={(e) => setCommitMessage(e.target.value)}
          />
        </label>
      </div>

      <div className="d5-actions hf-push-actions">
        <div className="d5-actions">
          <label className="studio-checkbox">
            <input
              type="checkbox"
              checked={isPrivate}
              onChange={(e) => setIsPrivate(e.target.checked)}
            />
            <span>{t("studio.hf.privateRepoLabel")}</span>
          </label>
          <label className="studio-checkbox">
            <input
              type="checkbox"
              checked={confirmed}
              onChange={(e) => setConfirmedTarget(e.target.checked ? pushTarget : null)}
            />
            <span>{t("studio.hf.confirmPushLabel")}</span>
          </label>
        </div>
        <button
          type="button"
          className="primary-action"
          disabled={!ready || busy || !repoId.trim() || !confirmed || !hasSource}
          onClick={() => void handlePush()}
        >
          {t("studio.hf.pushAction")}
        </button>
      </div>

      {pushResult && (
        <div className="hf-result">
          <div>
            <strong>{t("studio.hf.pushSuccess", { repo: pushResult.repo_id })}</strong> ·{" "}
            <code>{pushResult.commit_url}</code> ({pushResult.uploaded_files.length} files,{" "}
            {formatBytesCompact(pushResult.total_bytes)})
          </div>
          {pushResult.model_card_preview && (
            <details>
              <summary>{t("studio.hf.modelCardPreviewLabel")}</summary>
              <pre className="eval-pre">
                {pushResult.model_card_preview}
              </pre>
            </details>
          )}
        </div>
      )}
    </div>
  );
}
