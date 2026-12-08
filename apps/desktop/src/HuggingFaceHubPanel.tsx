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
  formatHfError as formatError,
  HfHardwareBar,
  HfImpactImportButton,
  HfModelBrowser,
  type HfHardware,
} from "./HfModelBrowser";
import { hfBrowserStrings } from "./hfBrowserStrings";

const STARTER_FILTERS = ["all", "gguf", "safetensors", "vlm", "whisper_asr", "vietnamese"] as const;
type StarterFilter = typeof STARTER_FILTERS[number];
type SearchSort = "downloads" | "likes" | "smallest";

function matchesStarterFilter(item: StudioHfSearchItem, filter: StarterFilter) {
  if (item.kind === "dataset") return true;
  switch (filter) {
    case "all": return item.has_safetensors || item.has_gguf;
    case "gguf": return item.has_gguf;
    case "safetensors": return item.has_safetensors;
    case "vlm":
    case "whisper_asr": return item.model_family_hint === filter && (item.has_safetensors || item.has_gguf);
    case "vietnamese":
      return (item.has_safetensors || item.has_gguf)
        && (item.tags.some((tag) => /^(vi|language:vi|vietnamese)$/i.test(tag)) || /vietnamese/i.test(item.repo_id));
  }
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
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  const [status, setStatus] = useState<StudioHfStatus | null>(null);
  const [tokenInput, setTokenInput] = useState("");
  const [query, setQuery] = useState("");
  const [kind, setKind] = useState<"model" | "dataset">("model");
  const [filter, setFilter] = useState<StarterFilter>("all");
  const [sort, setSort] = useState<SearchSort>("downloads");
  const [hardware, setHardware] = useState<HfHardware>({});
  const [modelSearchStarted, setModelSearchStarted] = useState(false);
  const [library, setLibrary] = useState<StudioHfDownloadsResult | null>(null);
  const [stagedSizes, setStagedSizes] = useState<Record<string, number>>({});
  const [loadingSizes, setLoadingSizes] = useState(false);
  const [inspect, setInspect] = useState<StudioHfSearchItem | null>(null);
  const [pulling, setPulling] = useState(false);
  const [results, setResults] = useState<StudioHfSearchItem[]>([]);
  const [manualRepoId, setManualRepoId] = useState("");
  const [manualRevision, setManualRevision] = useState("");
  const [lastPull, setLastPull] = useState<StudioHfPullResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const refreshStatus = useCallback(async (verify = false) => {
    try {
      const next = await desktopIpc.studioHfStatus(verify);
      if (!mounted.current) return;
      if (next && typeof next === "object") {
        setStatus(next);
      }
    } catch {
      // Ignore silent background status refresh errors when workspace is not initialized.
    }
  }, []);

  useEffect(() => {
    if (!ready) { setTokenInput(""); return; }
    void refreshStatus(false);
  }, [ready, refreshStatus]);

  const refreshDownloads = useCallback(async () => {
    try {
      const next = await desktopIpc.hfDownloadsList();
      if (mounted.current && Array.isArray(next?.downloads)) setLibrary(next);
    } catch {
      // The older desktop bridge can still show its verified pulls via HF status.
    }
  }, []);

  useEffect(() => {
    if (ready) void refreshDownloads();
  }, [ready, refreshDownloads]);

  useEffect(() => {
    if (!ready || !modelSearchStarted) return;
    let active = true;
    void (async () => {
      try {
        const probe = await desktopIpc.studioLocalProbe();
        const toMiB = (value: number | undefined) =>
          typeof value === "number" && Number.isFinite(value) && value > 0
            ? Math.round(value * 1024) : undefined;
        if (active) setHardware({
          ramMb: toMiB(probe?.system_ram_gb),
          vramMb: toMiB(probe?.cuda_vram_gb),
          unified: probe?.apple_silicon === true || probe?.accelerator === "mps",
        });
      } catch {
        if (active) setHardware({});
      }
    })();
    return () => { active = false; };
  }, [ready, modelSearchStarted]);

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

  async function handleSaveToken() {
    const cleaned = tokenInput.trim();
    if (!cleaned) return;
    setTokenInput("");
    setBusy(true);
    setErrorMsg(null);
    try {
      const next = await desktopIpc.studioHfAuth("set", cleaned);
      if (!mounted.current) return;
      setTokenInput("");
      setStatus(next);
      pushToast({ kind: "success", title: t("studio.hf.tokenSaved") });
    } catch (err) {
      setErrorMsg(formatError(err, t("common.error.action")));
    } finally {
      setBusy(false);
    }
  }

  async function handleVerifyToken() {
    setBusy(true);
    setErrorMsg(null);
    try {
      const next = await desktopIpc.studioHfAuth("verify");
      if (!mounted.current) return;
      setStatus(next);
      pushToast({
        kind: "success",
        title: t("studio.hf.tokenVerified", { username: next.username || "user" }),
      });
    } catch (err) {
      setErrorMsg(formatError(err, t("common.error.action")));
    } finally {
      setBusy(false);
    }
  }

  async function handleClearToken() {
    setBusy(true);
    setErrorMsg(null);
    try {
      const next = await desktopIpc.studioHfAuth("clear");
      if (!mounted.current) return;
      setTokenInput("");
      setStatus(next);
      pushToast({ kind: "info", title: t("studio.hf.tokenCleared") });
    } catch (err) {
      setErrorMsg(formatError(err, t("common.error.action")));
    } finally {
      setBusy(false);
    }
  }

  async function handleSearch() {
    const cleaned = query.trim();
    if (!cleaned) return;
    if (kind === "model") setModelSearchStarted(true);
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await desktopIpc.studioHfSearch({
        query: cleaned,
        kind,
        limit: 10,
        safetensorsOnly: false,
      });
      if (!mounted.current) return;
      setResults(Array.isArray(res?.results) ? res.results : []);
      setInspect(null);
    } catch (err) {
      setErrorMsg(formatError(err, t("common.error.action")));
    } finally {
      setBusy(false);
    }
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
      await Promise.all([refreshStatus(false), refreshDownloads()]);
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
    : Array.isArray(status?.pulled_models) ? status.pulled_models : [];
  const pulledDatasets = Array.isArray(library?.pulled_datasets) ? library.pulled_datasets
    : Array.isArray(status?.pulled_datasets) ? status.pulled_datasets : [];
  const visibleResults = results.filter((item) => item.kind === kind && matchesStarterFilter(item, filter));
  visibleResults.sort((a, b) => {
    if (sort !== "smallest") return b[sort] - a[sort];
    const size = (item: StudioHfSearchItem) => stagedSizes[item.repo_id] || resultSize(item, filter) || Infinity;
    return size(a) - size(b) || b.downloads - a.downloads;
  });

  return (
    <div className="d5-panel hf-panel" data-testid="hf-hub-search-pull">
      <div className="hf-section-head">
        <div>
          <strong>{t("studio.hf.title")}</strong>
          <p className="d5-subcopy hf-subtitle">
            {t("studio.hf.subtitle")}
          </p>
        </div>
        <span className="d5-badge">
          {status?.authenticated
            ? t("studio.hf.authConnected", {
                target: status.username || status.token_masked || "Keychain",
              })
            : t("studio.hf.authDisconnected")}
        </span>
      </div>

      {errorMsg && (
        <div className="action-error" role="alert">
          {errorMsg}
        </div>
      )}

      <div className="studio-form-grid">
        <label className="studio-field">
          <span>{t("studio.hf.tokenLabel")}</span>
          <input
            type="password"
            value={tokenInput}
            placeholder={status?.token_masked ? `${status.token_masked} (${status.token_backend})` : "hf_..."}
            autoComplete="off"
            spellCheck={false}
            disabled={busy || !ready}
            onChange={(e) => setTokenInput(e.target.value)}
          />
        </label>
        <div className="d5-actions hf-form-actions">
          <button
            type="button"
            className="primary-action"
            disabled={!ready || busy || !tokenInput.trim()}
            onClick={() => void handleSaveToken()}
          >
            {t("studio.hf.saveToken")}
          </button>
          <button
            type="button"
            className="secondary-action"
            disabled={!ready || busy || !status?.authenticated}
            onClick={() => void handleVerifyToken()}
          >
            {t("studio.hf.verifyToken")}
          </button>
          <button
            type="button"
            className="secondary-action"
            disabled={!ready || busy || !status?.authenticated}
            onClick={() => void handleClearToken()}
          >
            {t("studio.hf.clearToken")}
          </button>
        </div>
      </div>

      <div className="studio-form-grid">
        <label className="studio-field">
          <span>{t("studio.hf.searchLabel")}</span>
          <input
            value={query}
            placeholder={t("studio.hf.searchPlaceholder")}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
        <label className="studio-field">
          <span>{t("studio.hf.kindLabel")}</span>
          <select
            value={kind}
            onChange={(e) => setKind(e.target.value as "model" | "dataset")}
          >
            <option value="model">{t("studio.hf.kindModel")}</option>
            <option value="dataset">{t("studio.hf.kindDataset")}</option>
          </select>
        </label>
        <div className="d5-actions hf-form-actions">
          <button
            type="button"
            className="primary-action"
            disabled={!ready || busy || !query.trim()}
            onClick={() => void handleSearch()}
          >
            {t("studio.hf.searchAction")}
          </button>
        </div>
      </div>

      <HfHardwareBar hardware={hardware} labels={labels} />
      <div className="d5-actions hf-filters">
        {kind === "model" && (
          <div role="group" aria-label={labels.filters} className="d5-actions">
            {STARTER_FILTERS.map((preset) => (
              <button
                key={preset}
                type="button"
                className={filter === preset ? "hf-chip hf-chip-active" : "hf-chip"}
                aria-pressed={filter === preset}
                onClick={() => setFilter(preset)}
              >
                {labels[preset]}
              </button>
            ))}
          </div>
        )}
        <label className="studio-field hf-sort">
          {labels.sort}
          <select value={sort} onChange={(event) => setSort(event.target.value as SearchSort)}>
            <option value="downloads">{labels.downloads}</option>
            <option value="likes">{labels.likes}</option>
            <option value="smallest">{labels.smallest}</option>
          </select>
        </label>
      </div>
      {loadingSizes && <p className="d5-subcopy" role="status">{labels.loadingSizes}</p>}
      {!!results.length && !visibleResults.length && <p className="d5-subcopy">{labels.noMatches}</p>}
      {visibleResults.length > 0 && (
        <div className="hf-stack">
          {visibleResults.map((item) => {
            const hasValidSha = /^[0-9a-f]{40}$/.test(item.sha);
            const canPull =
              hasValidSha && (item.kind === "dataset" || item.has_safetensors || item.has_gguf);
            return (
              <div
                key={`${item.kind}:${item.repo_id}`}
                className="hf-card-row"
              >
                <div className="hf-card-copy">
                  <div className="d5-actions">
                    <code>{item.repo_id}</code>
                    {item.has_safetensors && item.kind === "model" && <span className="d5-badge">{labels.safetensors}</span>}
                    {item.has_gguf && <span className="d5-badge">{labels.gguf}</span>}
                    {item.parameter_count_hint && <span className="d5-badge">{item.parameter_count_hint}</span>}
                    {hasValidSha && (
                      <span className="d5-badge" title={item.sha}>
                        SHA {item.sha.slice(0, 10)}
                      </span>
                    )}
                    {item.license && <span className="d5-badge">{item.license}</span>}
                  </div>
                  <div className="d5-subcopy hf-subtitle">
                    ↓ {item.downloads.toLocaleString()} · ♥ {item.likes.toLocaleString()}
                    {sort === "smallest" && stagedSizes[item.repo_id] > 0
                      ? ` · ${formatBytesCompact(stagedSizes[item.repo_id])}`
                      : ""}
                    {sort !== "smallest" && item.total_safetensors_bytes > 0
                      ? ` · ${formatBytesCompact(item.total_safetensors_bytes)}`
                      : ""}
                  </div>
                </div>
                <div className="d5-actions">
                  <button
                    type="button"
                    className="secondary-action"
                    disabled={!ready || !hasValidSha}
                    onClick={() => setInspect(item)}
                  >
                    {labels.inspect}
                  </button>
                  <button
                    type="button"
                    className="secondary-action"
                    disabled={!ready || busy || pulling || !canPull}
                    onClick={() => void handlePull(item.repo_id, item.sha, item.kind)}
                  >
                    {t("studio.hf.pullPinnedAction")}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {ready && inspect && (
        <HfModelBrowser
          key={`${inspect.kind}:${inspect.repo_id}:${inspect.sha}`}
          item={inspect}
          hardware={hardware}
          pulling={pulling || busy}
          onClose={() => setInspect(null)}
          onPull={({ path }) => handlePull(
            inspect.repo_id, inspect.sha, inspect.kind,
            path.includes(",") || path.startsWith("[") ? JSON.stringify([path]) : path,
          )}
        />
      )}

      <div className="studio-form-grid">
        <label className="studio-field">
          <span>{t("studio.hf.manualRepoLabel")}</span>
          <input
            value={manualRepoId}
            placeholder="Qwen/Qwen2.5-0.5B-Instruct"
            onChange={(e) => setManualRepoId(e.target.value)}
          />
        </label>
        <label className="studio-field">
          <span>{t("studio.hf.manualShaLabel")}</span>
          <input
            value={manualRevision}
            placeholder="40-char lowercase Commit-SHA"
            onChange={(e) => setManualRevision(e.target.value)}
          />
        </label>
        <div className="d5-actions hf-form-actions">
          <button
            type="button"
            className="secondary-action"
            disabled={!ready || busy || pulling || !manualRepoId.trim() || !manualRevision.trim()}
            onClick={() => void handlePull(manualRepoId, manualRevision, kind)}
          >
            {t("studio.hf.pullManualAction")}
          </button>
        </div>
      </div>

      {lastPull && (
        <div className="hf-result">
          <strong>{t("studio.hf.pullSuccess", { repo: lastPull.repo_id })}</strong> ·{" "}
          <code>{lastPull.local_dir}</code> ({lastPull.files.length} files,{" "}
          {formatBytesCompact(lastPull.total_bytes)})
        </div>
      )}

      {ready && (
        <section aria-label={labels.downloadQueue} className="hf-stack hf-library">
          <strong>{labels.downloadQueue}</strong>
          {library?.downloads.length ? library.downloads.map((download) => (
            <div key={download.download_id} className="d5-actions">
              <code>{download.repo_id}</code>
              {download.file && <code className="d5-subcopy">{download.file}</code>}
              <span className="d5-badge">{labels[download.status]}</span>
              {download.downloaded_bytes != null && (
                <span className="d5-subcopy">
                  {formatBytesCompact(download.downloaded_bytes)}
                  {download.total_bytes ? ` / ${formatBytesCompact(download.total_bytes)}` : ""}
                </span>
              )}
              {isCancellable(download) && (
                <button type="button" className="secondary-action" onClick={() => void handleCancel(download.download_id)}>
                  {labels.cancel}
                </button>
              )}
            </div>
          )) : <p className="d5-subcopy">{labels.emptyQueue}</p>}
        </section>
      )}

      {(pulledModels.length > 0 || pulledDatasets.length > 0) && (
        <section aria-label={labels.pulledLibrary} className="hf-stack hf-library">
          <strong>{labels.pulledLibrary}</strong>
          {pulledModels.map((item) => {
            const basePath = item.base_model_path === undefined ? item.local_dir : item.base_model_path;
            const artifactPath = item.artifact_path === undefined ? item.local_dir : item.artifact_path;
            return (
              <div key={item.local_dir} className="d5-actions">
                <span className="d5-subcopy" title={item.local_dir}>
                  <code>{item.repo_id}</code> @ <code>{item.revision.slice(0, 10)}</code> ·{" "}
                  {formatBytesCompact(item.total_bytes)}
                  {basePath?.toLowerCase().endsWith(".gguf") && <> · <code>{basePath.split(/[\\/]/).at(-1)}</code></>}
                </span>
                {basePath && (
                  <button type="button" className="secondary-action" onClick={() => onSelectBaseModel(basePath)}>
                    {t("studio.hf.useAsBaseModel")}
                  </button>
                )}
                {artifactPath && <HfImpactImportButton path={artifactPath} />}
              </div>
            );
          })}
          {pulledDatasets.map((item) => (
            <div key={item.local_dir} className="d5-subcopy">
              {t("studio.hf.kindDataset")} <code>{item.repo_id}</code> @ <code>{item.revision.slice(0, 10)}</code> →{" "}
              <code>{item.local_dir}</code>
            </div>
          ))}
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
