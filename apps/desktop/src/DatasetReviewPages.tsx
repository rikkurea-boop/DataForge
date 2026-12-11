import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent, MouseEvent } from "react";
import { DesktopIpcError, desktopIpc } from "./desktopIpc";
import type {
  DatasetDetail,
  DatasetListResult,
  DatasetPage as DatasetPageResult,
  DatasetSummary,
  ExportDestination,
  ExportPreparation,
  ExportResult,
  ReviewDetail,
  ReviewSummary,
  SearchResponse,
} from "./desktopIpc";
import { useI18n } from "./i18n";
import type { TranslationKey } from "./i18n";
import { appendOutput, pushToast, requestWorkspacePick, subscribeRefreshScopes } from "./workbenchBus";

const splitKeys = { train: "datasets.split.train", validation: "datasets.split.validation", test: "datasets.split.test" } as const;

function safeError(error: unknown, t: (key: TranslationKey) => string): string {
  return error instanceof DesktopIpcError
    ? `${t("common.error.read")} (${error.diagnostic.code})`
    : t("common.error.read");
}

export function HomeDataSummary({ ready }: { ready: boolean }) {
  const { t } = useI18n();
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [reviews, setReviews] = useState<ReviewSummary[]>([]);
  const [error, setError] = useState<string | null>(null);

  const loadSummary = useCallback(() => {
    if (!ready) {
      setDatasets([]);
      setReviews([]);
      return;
    }
    void Promise.all([desktopIpc.listDatasets("5"), desktopIpc.listReviews("OPEN", "5")])
      .then(([datasetResult, reviewResult]) => {
        setDatasets(datasetResult.datasets);
        setReviews(reviewResult.items);
        setError(null);
      })
      .catch((reason: unknown) => { setError(safeError(reason, t)); });
  }, [ready, t]);

  useEffect(() => {
    loadSummary();
  }, [loadSummary]);

  useEffect(() => {
    if (!ready) return;
    return subscribeRefreshScopes(["datasets", "review", "workspace"], () => {
      loadSummary();
    });
  }, [ready, loadSummary]);

  return (
    <section className="recent-jobs" aria-label={t("home.dataAndReview")}>
      <div className="section-title-row">
        <div><div className="eyebrow">{t("home.dataWorkspace")}</div><h2>{t("home.dataAndReview")}</h2></div>
        <a className="banner-link" href="#/datasets">{t("home.openDatasets")}</a>
      </div>
      {!ready ? <p className="muted-copy">{t("home.workspaceSummary")}</p>
        : error ? <p className="data-error" role="alert">{error}</p>
          : <div className="summary-grid">
            <a className="summary-tile" href="#/datasets"><strong>{datasets.filter((item) => item.verificationState === "VALID").length}</strong><span>{t("home.validManifests")}</span></a>
            <a className="summary-tile" href="#/review"><strong>{reviews.length}</strong><span>{t("home.openReviews")}</span></a>
          </div>}
    </section>
  );
}

function readHashParam(key: string): string {
  const hash = window.location.hash;
  const qIdx = hash.indexOf("?");
  if (qIdx < 0) return "";
  return new URLSearchParams(hash.slice(qIdx + 1)).get(key) ?? "";
}

function exportLocationPath(parent: string, outputName: string): string | null {
  if (!/^dataforge-dataset-[a-f0-9]{16}$/.test(outputName)) return null;
  return `${parent.replace(/\/+$/, "")}/${outputName}`;
}

function inlineExportError(error: unknown, t: (key: TranslationKey) => string): string {
  if (error instanceof DesktopIpcError) {
    return error.diagnostic.code === "DF612"
      ? t("export.folderCollision")
      : `${t("common.error.operation")} (${error.diagnostic.code})`;
  }
  return t("common.error.operation");
}

export function DatasetsPage({
  ready,
  mode,
  onChangeMode,
  initialSearchQuery = "",
  initialExportOpen = false,
}: {
  ready: boolean;
  mode?: "datasets" | "review";
  onChangeMode?: (mode: "datasets" | "review") => void;
  initialSearchQuery?: string;
  initialExportOpen?: boolean;
}) {
  const { t } = useI18n();
  const tRef = useRef(t);
  tRef.current = t;
  const [internalMode, setInternalMode] = useState<"datasets" | "review">(mode ?? "datasets");
  const activeMode = mode ?? internalMode;
  const switchMode = (nextMode: "datasets" | "review") => {
    if (onChangeMode) onChangeMode(nextMode);
    else setInternalMode(nextMode);
  };
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [listCursor, setListCursor] = useState("");
  const [listHistory, setListHistory] = useState<string[]>([]);
  const [listNextCursor, setListNextCursor] = useState<string | null>(null);
  const [requestedDatasetId, setRequestedDatasetId] = useState<string>(() => readHashParam("dataset"));
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<DatasetDetail | null>(null);
  const [split, setSplit] = useState<DatasetPageResult["split"]>("train");
  const splitName = t(splitKeys[split]);
  const [page, setPage] = useState<DatasetPageResult | null>(null);
  const [cursor, setCursor] = useState("");
  const [errorState, setErrorState] = useState<{ reason: unknown } | null>(null);
  const [loading, setLoading] = useState(false);
  const [nameQuery, setNameQuery] = useState("");
  const [nameMatches, setNameMatches] = useState<DatasetListResult | null>(null);
  const [nameCursor, setNameCursor] = useState("");
  const [nameHistory, setNameHistory] = useState<string[]>([]);
  const [nameSearching, setNameSearching] = useState(false);
  const [nameSearchRevision, setNameSearchRevision] = useState(0);
  const nameSearchSequence = useRef(0);
  const lastNameQuery = useRef("");
  const [renameManifestId, setRenameManifestId] = useState<string | null>(null);
  const selectedRef = useRef(selected);
  selectedRef.current = selected;
  useEffect(() => { setRenameManifestId(null); setDraftName(""); }, [selected]);
  const [draftName, setDraftName] = useState("");
  const [savingName, setSavingName] = useState(false);
  const detailRequest = useRef<{ id: string; promise: Promise<DatasetDetail> } | null>(null);
  const [detailRevision, setDetailRevision] = useState(0);

  // Integrated Full-Text Corpus Search state
  const [corpusQuery, setCorpusQuery] = useState(initialSearchQuery);
  const [corpusSubmitted, setCorpusSubmitted] = useState("");
  const [corpusResult, setCorpusResult] = useState<SearchResponse | null>(null);
  const [corpusSearching, setCorpusSearching] = useState(false);
  const [corpusError, setCorpusError] = useState<string | null>(null);
  const corpusSequence = useRef(0);

  // Integrated Export Drawer state
  const [exportOpen, setExportOpen] = useState(initialExportOpen);
  const [exportPrepared, setExportPrepared] = useState<ExportPreparation | null>(null);
  const [exportDestination, setExportDestination] = useState<(ExportDestination & { displayName: string; displayPath: string }) | null>(null);
  const [exportResult, setExportResult] = useState<ExportResult | null>(null);
  const [exportBusy, setExportBusy] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  const exportInFlight = useRef(false);

  useEffect(() => {
    if (initialSearchQuery) setCorpusQuery(initialSearchQuery);
  }, [initialSearchQuery]);

  useEffect(() => {
    if (initialExportOpen) setExportOpen(true);
  }, [initialExportOpen]);

  useEffect(() => {
    setCorpusResult(null);
    setCorpusSubmitted("");
    setCorpusError(null);
    setExportPrepared(null);
    setExportResult(null);
    setExportError(null);
  }, [selected]);

  useEffect(() => {
    if (!ready || (!initialSearchQuery.trim() && !initialExportOpen) || selected || requestedDatasetId || datasets.length === 0) return;
    const first = datasets.find((item) => item.verificationState === "VALID") ?? datasets[0];
    if (first) {
      setSelected(first.manifestArtifactId);
      setCursor("");
    }
  }, [ready, initialSearchQuery, initialExportOpen, selected, requestedDatasetId, datasets]);

  useEffect(() => {
    let active = true;
    if (!ready || !exportOpen || !detail || detail.verificationState !== "VALID") {
      setExportPrepared(null);
      return;
    }
    setExportError(null);
    void desktopIpc.prepareExport(detail.manifestArtifactId, detail.manifestContentHash)
      .then((value) => {
        if (active && selectedRef.current === detail.manifestArtifactId) {
          setExportPrepared(value);
        }
      })
      .catch((reason) => {
        if (active && selectedRef.current === detail.manifestArtifactId) {
          setExportError(inlineExportError(reason, tRef.current));
          setExportPrepared(null);
        }
      });
    return () => { active = false; };
  }, [ready, exportOpen, detail]);

  const runCorpusSearch = useCallback(async (nextCursor = "", overrideQuery?: string) => {
    const q = (overrideQuery ?? corpusQuery).trim();
    if (!ready || !detail || detail.verificationState !== "VALID") return;
    if (!q) {
      setCorpusResult(null);
      setCorpusSubmitted("");
      setCorpusError(null);
      return;
    }
    const reqId = ++corpusSequence.current;
    const manifestId = detail.manifestArtifactId;
    setCorpusSearching(true);
    setCorpusError(null);
    try {
      const res = await desktopIpc.searchCorpus(detail.manifestArtifactId, detail.manifestContentHash, q, nextCursor);
      if (reqId !== corpusSequence.current || selectedRef.current !== manifestId) return;
      setCorpusResult(res);
      setCorpusSubmitted(q);
    } catch (reason) {
      if (reqId === corpusSequence.current && selectedRef.current === manifestId) {
        setCorpusError(safeError(reason, tRef.current));
        setCorpusResult(null);
      }
    } finally {
      if (reqId === corpusSequence.current) setCorpusSearching(false);
    }
  }, [ready, detail, corpusQuery]);

  useEffect(() => {
    if (!initialSearchQuery.trim() || !detail || detail.verificationState !== "VALID") return;
    void runCorpusSearch("", initialSearchQuery);
  }, [detail, initialSearchQuery, runCorpusSearch]);

  const chooseInlineExportDestination = async () => {
    setExportError(null);
    try {
      const selection = await desktopIpc.selectExportDestination();
      setExportDestination(selection.selected && selection.displayName && selection.displayPath
        ? { ...selection, displayName: selection.displayName, displayPath: selection.displayPath }
        : null);
      setExportResult(null);
      if (selection.selected && (!selection.displayName || !selection.displayPath)) {
        setExportError(t("export.destinationUnavailable"));
      }
    } catch (reason) {
      setExportDestination(null);
      setExportResult(null);
      setExportError(inlineExportError(reason, t));
    }
  };

  const runInlineExport = async () => {
    if (exportInFlight.current || !detail || !exportPrepared || exportPrepared.verificationState !== "VALID" || !exportDestination) return;
    const manifestId = detail.manifestArtifactId;
    exportInFlight.current = true;
    setExportBusy(true);
    setExportError(null);
    setExportResult(null);
    try {
      const result = await desktopIpc.runExport(detail.manifestArtifactId, detail.manifestContentHash);
      if (selectedRef.current !== manifestId) return;
      setExportResult(result);
      pushToast({ kind: "success", title: t("toast.exportComplete"), detail: result.outputName });
      appendOutput({ level: "success", source: "export", message: result.outputName });
    } catch (reason) {
      setExportError(inlineExportError(reason, t));
      if (reason instanceof DesktopIpcError && reason.diagnostic.code === "DF612") {
        setExportDestination(null);
      }
    } finally {
      exportInFlight.current = false;
      setExportBusy(false);
    }
  };

  const refresh = useCallback(async () => {
    if (!ready) return;
    detailRequest.current = null;
    setDetailRevision((revision) => revision + 1);
    setLoading(true);
    try {
      const result = await desktopIpc.listDatasets("20", listCursor);
      setDatasets(result.datasets);
      setListNextCursor(result.nextCursor);
      setErrorState(null);
    } catch (reason) { setErrorState({ reason }); }
    finally { setLoading(false); }
  }, [ready, listCursor]);

  useEffect(() => { void refresh(); }, [refresh]);

  useEffect(() => {
    const syncRequestedDataset = () => setRequestedDatasetId(readHashParam("dataset"));
    window.addEventListener("hashchange", syncRequestedDataset);
    return () => window.removeEventListener("hashchange", syncRequestedDataset);
  }, []);

  useEffect(() => {
    if (requestedDatasetId) {
      setSelected(requestedDatasetId);
      setCursor("");
    }
  }, [requestedDatasetId]);

  useEffect(() => {
    if (!ready) return;
    return subscribeRefreshScopes(["datasets", "workspace"], () => {
      void refresh();
    });
  }, [ready, refresh]);

  useEffect(() => {
    const query = nameQuery.trim();
    const requestId = ++nameSearchSequence.current;
    let active = true;
    if (!ready || !query) {
      lastNameQuery.current = "";
      setNameMatches(null);
      setNameCursor("");
      setNameHistory([]);
      setNameSearching(false);
      return () => { active = false; };
    }
    if (lastNameQuery.current !== query) {
      lastNameQuery.current = query;
      setNameMatches(null);
      setNameHistory([]);
      if (nameCursor) {
        setNameCursor("");
        return () => { active = false; };
      }
    }
    setNameSearching(true);
    const timer = window.setTimeout(() => {
      void desktopIpc.searchDatasetNames(query, "20", nameCursor)
        .then((page) => {
          if (active && requestId === nameSearchSequence.current) {
            setNameMatches(page);
            setErrorState(null);
          }
        })
        .catch((reason: unknown) => {
          if (active && requestId === nameSearchSequence.current) setErrorState({ reason });
        })
        .finally(() => {
          if (active && requestId === nameSearchSequence.current) setNameSearching(false);
        });
    }, 220);
    return () => { active = false; window.clearTimeout(timer); };
  }, [ready, nameQuery, nameCursor, nameSearchRevision]);

  useEffect(() => { detailRequest.current = null; }, [ready, selected]);

  useEffect(() => {
    let active = true;
    if (!ready || !selected) { setDetail(null); setPage(null); return; }
    setDetail(null);
    setPage(null);
    setErrorState(null);
    setLoading(true);
    if (!detailRequest.current || detailRequest.current.id !== selected) {
      const promise = desktopIpc.getDataset(selected);
      detailRequest.current = { id: selected, promise };
      void promise.catch(() => {
        if (detailRequest.current?.promise === promise) detailRequest.current = null;
      });
    }
    void Promise.all([
      detailRequest.current.promise,
      desktopIpc.datasetPage(selected, split, cursor),
    ]).then(([manifest, rows]) => {
      if (!active) return;
      setDetail(manifest);
      setPage(rows);
      setErrorState(null);
    }).catch((reason: unknown) => { if (active) setErrorState({ reason }); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [ready, selected, split, cursor, detailRevision]);

  const visibleDatasets = nameQuery.trim() ? nameMatches?.datasets ?? [] : datasets;
  const selectedName = datasets.find((item) => item.manifestArtifactId === selected)?.displayName
    ?? detail?.displayName
    ?? t("datasets.dataset");

  const saveName = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!detail || !renameManifestId || renameManifestId !== selected) return;
    const manifestId = renameManifestId;
    setSavingName(true);
    setErrorState(null);
    try {
      const renamed = await desktopIpc.renameDataset(manifestId, draftName);
      if (selectedRef.current === manifestId) {
        detailRequest.current = { id: manifestId, promise: Promise.resolve(renamed) };
        setDetail(renamed);
        setRenameManifestId(null);
      }
      setDatasets((current) => current.map((item) => item.manifestArtifactId === renamed.manifestArtifactId
        ? { ...item, displayName: renamed.displayName }
        : item));
      setNameSearchRevision((revision) => revision + 1);
    } catch (reason) {
      setErrorState({ reason });
    } finally {
      setSavingName(false);
    }
  };

  if (!ready) return <Empty message={t("datasets.chooseWorkspace")} actionLabel={t("workbench.chooseWorkspace")} onAction={requestWorkspacePick} />;
  if (activeMode === "review") {
    return (
      <div className="data-page">
        <div className="datasets-mode-bar">
          <div className="datasets-mode-pills" role="tablist" aria-label={t("data.tabDatasets")}>
            <button type="button" role="tab" aria-selected={false} className="datasets-mode-pill" onClick={() => switchMode("datasets")}>{t("data.modeDatasets")}</button>
            <button type="button" role="tab" aria-selected={true} className="datasets-mode-pill is-active" onClick={() => switchMode("review")}>{t("data.modeReview")}</button>
          </div>
        </div>
        <ReviewPage ready={ready} />
      </div>
    );
  }
  const exportReady = Boolean(detail && detail.verificationState === "VALID" && exportPrepared?.verificationState === "VALID");
  const exportFiles = detail?.splitCounts
    ? [...["train", "validation", "test"].filter((name) => Object.hasOwn(detail.splitCounts ?? {}, name)).map((name) => `${name}.jsonl`), "manifest.json"]
    : [];
  const exportSavedPath = exportDestination && exportResult ? exportLocationPath(exportDestination.displayPath, exportResult.outputName) : null;
  return (
    <section className="data-page" aria-label={t("datasets.aria")} aria-busy={loading || nameSearching || corpusSearching}>
      <p className="visually-hidden" role="status" aria-live="polite">{loading || nameSearching ? t("datasets.loading") : ""}</p>
      <div className="data-toolbar">
        <div className="datasets-mode-pills" role="tablist" aria-label={t("data.tabDatasets")}>
          <button type="button" role="tab" aria-selected={true} className="datasets-mode-pill is-active" onClick={() => switchMode("datasets")}>{t("data.modeDatasets")}</button>
          <button type="button" role="tab" aria-selected={false} className="datasets-mode-pill" onClick={() => switchMode("review")}>{t("data.modeReview")}</button>
        </div>
        <button className="secondary-action" onClick={() => void refresh()} disabled={loading}>{t("datasets.refresh")}</button>
      </div>
      {errorState && <p className="data-error" role="alert">{safeError(errorState.reason, t)}</p>}
      <div className="data-layout">
        <div className="data-list" aria-label={t("datasets.aria")}>
          <label className="visually-hidden" htmlFor="dataset-name-search">{t("datasets.searchNames")}</label>
          <input id="dataset-name-search" className="dataset-list-search-input" placeholder={t("datasets.searchNames")} value={nameQuery} maxLength={120} onChange={(event) => setNameQuery(event.target.value)} />
          {!nameQuery.trim() && datasets.length === 0 ? <Empty message={t("datasets.noManifest")} /> : nameQuery.trim() && !nameSearching && nameMatches && visibleDatasets.length === 0 ? <Empty message={t("datasets.noNameMatch")} /> : visibleDatasets.map((item) => (
            <button key={item.manifestArtifactId} className={`data-list-item${selected === item.manifestArtifactId ? " selected" : ""}`} onClick={() => { setSelected(item.manifestArtifactId); setCursor(""); }}>
              <strong title={item.displayName ?? undefined}>{item.displayName ?? t("datasets.dataset")}</strong>
              <span>{verificationStateLabel(item.verificationState, t)}</span>
              <small>{item.counts ? t("datasets.acceptedRecords", { count: item.counts.accepted ?? 0 }) : t("datasets.noRecordCount")}</small>
            </button>
          ))}
          {!nameQuery.trim() && <div className="page-controls" role="group" aria-label={t("datasets.aria")}>
            <button className="secondary-action" disabled={!listHistory.length || loading} onClick={() => {
              setListCursor(listHistory.at(-1) ?? "");
              setListHistory((items) => items.slice(0, -1));
            }}>{t("datasets.previous")}</button>
            <button className="secondary-action" disabled={!listNextCursor || loading} onClick={() => {
              if (!listNextCursor) return;
              setListHistory((items) => [...items, listCursor]);
              setListCursor(listNextCursor);
            }}>{t("datasets.next")}</button>
          </div>}
          {nameQuery.trim() && nameMatches && <div className="page-controls">
            <button className="secondary-action" disabled={!nameHistory.length || nameSearching} onClick={() => {
              const previous = nameHistory[nameHistory.length - 1];
              if (previous === undefined) return;
              setNameHistory((items) => items.slice(0, -1));
              setNameCursor(previous);
            }}>{t("datasets.previous")}</button>
            <button className="secondary-action" disabled={!nameMatches.nextCursor || nameSearching} onClick={() => {
              if (!nameMatches.nextCursor) return;
              setNameHistory((items) => [...items, nameCursor]);
              setNameCursor(nameMatches.nextCursor);
            }}>{t("datasets.next")}</button>
          </div>}
        </div>
        <div className="data-detail">
          {!detail || !page ? <Empty message={t("datasets.selectForDetails")} /> : <>
          <div className="data-detail-heading"><div><span className="eyebrow">{t("datasets.verifiedSilver")}</span><h2>{selectedName}</h2><p>{t("datasets.recordCount", { count: detail.counts?.accepted ?? 0 })}</p>{renameManifestId !== detail.manifestArtifactId ? <div className="dataset-heading-actions"><button type="button" className="secondary-action" onClick={() => { setDraftName(selectedName); setRenameManifestId(detail.manifestArtifactId); }}>{t("datasets.rename")}</button><button type="button" className={`secondary-action${exportOpen ? " is-active" : ""}`} data-testid="dataset-inline-export-toggle" aria-expanded={exportOpen} onClick={() => setExportOpen((prev) => !prev)}>{t("datasets.exportButton")}</button><a className="primary-action" href={`#/studio?dataset=${encodeURIComponent(detail.manifestArtifactId)}`}>{t("datasets.finetuneThis")}</a></div> : <form onSubmit={(event) => void saveName(event)}><label htmlFor="dataset-rename">{t("datasets.renameLabel")}</label><input id="dataset-rename" value={draftName} maxLength={120} onChange={(event) => setDraftName(event.target.value)} autoFocus /><button type="submit" className="primary-action" disabled={savingName}>{savingName ? t("datasets.savingName") : t("datasets.saveName")}</button><button type="button" className="secondary-action" disabled={savingName} onClick={() => setRenameManifestId(null)}>{t("datasets.cancelRename")}</button></form>}</div><details className="provenance-panel"><summary>{t("datasets.technicalDetails")}</summary><dl><dt>{t("datasets.datasetId")}</dt><dd><code>{detail.datasetId ?? t("datasets.notAvailable")}</code></dd><dt>{t("datasets.manifestId")}</dt><dd><code>{detail.manifestArtifactId}</code></dd><dt>{t("datasets.schema")}</dt><dd><code>{detail.manifestSchema}</code></dd><dt>{t("datasets.contentHash")}</dt><dd><code>{detail.manifestContentHash}</code></dd></dl></details></div>
            {exportOpen && (
              <div className="dataset-inline-export-drawer" data-testid="dataset-inline-export-drawer">
                <div className="dataset-inline-export-row">
                  <button type="button" className="secondary-action" onClick={() => void chooseInlineExportDestination()} disabled={exportBusy || !exportReady}>
                    {t("export.chooseDestination")}
                  </button>
                  <button type="button" className="primary-action" onClick={() => void runInlineExport()} disabled={exportBusy || !exportReady || !exportDestination}>
                    {exportBusy ? t("export.exporting") : t("export.exportDataset")}
                  </button>
                  {exportFiles.length > 0 && <span className="muted-copy">{exportFiles.join(", ")}</span>}
                </div>
                {exportDestination && <p className="export-path"><strong>{t("export.saveTo")}</strong> <code title={exportDestination.displayPath}>{exportDestination.displayPath}</code></p>}
                {exportError && <p className="data-error" role="alert">{exportError}</p>}
                {exportResult && (
                  <div className="d5-panel d5-success" role="status">
                    <strong>{t("export.complete")}</strong>
                    {exportSavedPath && <code data-testid="export-success-path">{exportSavedPath}</code>}
                  </div>
                )}
              </div>
            )}
            <div className="dataset-records-bar">
              <div className="split-tabs" role="group" aria-label={t("datasets.split")}>
                {(["train", "validation", "test"] as const).map((name) => <button key={name} className={split === name && !corpusResult ? "selected" : ""} onClick={() => { setCorpusResult(null); setCorpusSubmitted(""); setSplit(name); setCursor(""); }}>{t(splitKeys[name])} <span>{detail.splitCounts?.[name] ?? 0}</span></button>)}
              </div>
              <form className="dataset-inline-search-bar" onSubmit={(event) => { event.preventDefault(); void runCorpusSearch(""); }}>
                <input
                  data-testid="dataset-corpus-search-input"
                  type="search"
                  maxLength={512}
                  value={corpusQuery}
                  placeholder={t("datasets.searchContentPlaceholder")}
                  aria-label={t("search.wordsToFind")}
                  onChange={(event) => {
                    const nextVal = event.currentTarget.value;
                    setCorpusQuery(nextVal);
                    if (!nextVal.trim()) {
                      setCorpusResult(null);
                      setCorpusSubmitted("");
                      setCorpusError(null);
                    }
                  }}
                />
                <button type="submit" className="secondary-action" disabled={corpusSearching || !corpusQuery.trim() || detail.verificationState !== "VALID"}>
                  {corpusSearching ? t("search.searching") : t("search.search")}
                </button>
                {corpusResult && (
                  <button type="button" className="secondary-action" onClick={() => { setCorpusQuery(""); setCorpusResult(null); setCorpusSubmitted(""); setCorpusError(null); }}>
                    {t("datasets.clearSearch")}
                  </button>
                )}
              </form>
            </div>
            {corpusError && <p className="data-error" role="alert">{corpusError}</p>}
            {corpusResult ? (
              <div className="dataset-corpus-results" data-testid="dataset-corpus-results" aria-live="polite">
                <p className="muted-copy">{t("search.query", { query: corpusSubmitted, count: corpusResult.results.length })}</p>
                {corpusResult.results.length === 0 ? <Empty message={t("search.noResults")} /> : corpusResult.results.map((row) => (
                  <article className="d5-result" key={row.recordId}>
                    <p>{row.snippet}</p>
                    <details><summary>{t("search.recordProvenance")}</summary><dl>
                      <dt>{t("datasets.recordId")}</dt><dd><code>{row.recordId}</code></dd>
                    </dl></details>
                  </article>
                ))}
                {!corpusResult.page.end && corpusResult.page.nextCursor && (
                  <div className="page-controls">
                    <button type="button" className="secondary-action" disabled={corpusSearching} onClick={() => void runCorpusSearch(corpusResult.page.nextCursor, corpusSubmitted)}>
                      {t("datasets.next")}
                    </button>
                  </div>
                )}
              </div>
            ) : (
              <>
                <div className="record-table-scroll" role="region" aria-label={t("datasets.records", { name: splitName })} tabIndex={0}>
                  <table className="record-table" aria-label={t("datasets.records", { name: splitName })}>
                    <thead><tr><th scope="col">{t("datasets.sourceText")}</th><th scope="col">{t("datasets.output")}</th><th scope="col">{t("datasets.qualityStatus")}</th></tr></thead>
                    <tbody>{page.rows.map((row) => <tr key={row.recordId}>
                      <td title={row.inputPreview ?? ""}>{row.inputPreview || "—"}</td><td title={row.outputPreview ?? ""}>{row.outputPreview || "—"}</td><td><span>{qaStatusLabel(row.qaStatus, t)}</span><details className="row-source-details"><summary>{t("datasets.sourceReference")}</summary><code>{row.sourceRecordId ?? row.sourceGroupId ?? "source"}</code></details></td>
                    </tr>)}{page.rows.length === 0 && <tr><td colSpan={3}>{t("datasets.noRecordInSplit", { name: splitName })}</td></tr>}</tbody>
                  </table>
                </div>
                <div className="page-controls"><span>{page.totalCount === 0 ? 0 : page.startOrdinal + 1}–{page.startOrdinal + page.rows.length} / {page.totalCount}</span><button className="secondary-action" disabled={!page.previousCursor || loading} onClick={() => setCursor(page.previousCursor)}>{t("datasets.previous")}</button><button className="secondary-action" disabled={!page.nextCursor || loading} onClick={() => setCursor(page.nextCursor)}>{t("datasets.next")}</button></div>
              </>
            )}
            <details className="provenance-panel"><summary>{t("datasets.provenance")}</summary>{detail.provenance.map((item) => <div key={`${item.role}:${item.artifactId}`}><span>{item.role}</span><code>{item.artifactId}</code></div>)}</details>
          </>}
        </div>
      </div>
    </section>
  );
}

function readReviewItemParamFromHash(): string {
  const hash = window.location.hash;
  const qIdx = hash.indexOf("?");
  if (qIdx < 0) return "";
  return new URLSearchParams(hash.slice(qIdx + 1)).get("item") ?? "";
}

export function ReviewPage({ ready }: { ready: boolean }) {
  const { t, language } = useI18n();
  const dateFormatter = useMemo(() => new Intl.DateTimeFormat(language === "vi" ? "vi-VN" : "en-US"), [language]);
  const tRef = useRef(t);
  tRef.current = t;
  const [items, setItems] = useState<ReviewSummary[]>([]);
  const [filter, setFilter] = useState("OPEN");
  const [cursor, setCursor] = useState("");
  const cursorRef = useRef(cursor);
  cursorRef.current = cursor;
  const [nextCursor, setNextCursor] = useState("");
  const [history, setHistory] = useState<string[]>([]);
  const queueSequence = useRef(0);
  const filterRef = useRef(filter);
  filterRef.current = filter;
  useEffect(() => () => { queueSequence.current += 1; }, [ready]);
  const [requestedItemId, setRequestedItemId] = useState<string>(readReviewItemParamFromHash);
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<ReviewDetail | null>(null);
  const selectedRef = useRef(selected);
  selectedRef.current = selected;
  const detailSequence = useRef(0);
  const [pending, setPending] = useState<{ reviewId: string; version: number; action: "ACCEPT" | "REJECT" | "EDIT" } | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const submittingRef = useRef(false);
  const [editInput, setEditInput] = useState("");
  const [reasonCode, setReasonCode] = useState("NOT_USABLE");
  const [watchReplacement, setWatchReplacement] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const confirmRef = useRef<HTMLDivElement>(null);
  const focusReturnRef = useRef<HTMLElement | null>(null);
  const detailHeadingRef = useRef<HTMLHeadingElement>(null);

  useEffect(() => {
    if (pending) {
      const target = pending?.action === "EDIT"
        ? document.getElementById("review-edit-input")
        : pending?.action === "REJECT"
          ? document.getElementById("review-reason")
          : confirmRef.current?.querySelector<HTMLElement>("button:not(:disabled)");
      target?.focus();
      return;
    }
    if (focusReturnRef.current?.isConnected) focusReturnRef.current.focus();
    else if (focusReturnRef.current) detailHeadingRef.current?.focus();
    focusReturnRef.current = null;
  }, [pending]);

  useEffect(() => {
    if (!pending || loading) return;
    const cancelOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        setPending(null);
      }
    };
    document.addEventListener("keydown", cancelOnEscape);
    return () => document.removeEventListener("keydown", cancelOnEscape);
  }, [pending, loading]);

  const refresh = useCallback(async (pageCursor = cursorRef.current, pageHistory?: string[]) => {
    if (!ready || submittingRef.current) return;
    const requestId = ++queueSequence.current;
    const isCurrent = () => requestId === queueSequence.current && filter === filterRef.current;
    setLoading(true);
    try {
      const result = await desktopIpc.listReviews(filter, "20", pageCursor);
      if (!isCurrent()) return;
      setItems(result.items);
      setCursor(pageCursor);
      setNextCursor(result.nextCursor);
      if (pageHistory) setHistory(pageHistory);
      setSelected((current) => {
        if (requestedItemId && (!current || current === requestedItemId)) {
          return requestedItemId;
        }
        return current && result.items.some((item) => item.reviewId === current)
          ? current
          : result.items[0]?.reviewId ?? null;
      });
      setError(null);
    } catch (reason) { if (isCurrent()) setError(safeError(reason, tRef.current)); }
    finally { if (isCurrent()) setLoading(false); }
  }, [ready, filter, requestedItemId]);

  useEffect(() => {
    const syncRequestedItem = () => setRequestedItemId(readReviewItemParamFromHash());
    window.addEventListener("hashchange", syncRequestedItem);
    return () => window.removeEventListener("hashchange", syncRequestedItem);
  }, []);

  useEffect(() => {
    if (!submitting && requestedItemId) {
      setSelected(requestedItemId);
    }
  }, [requestedItemId, submitting]);

  useEffect(() => { void refresh(); }, [refresh]);
  useEffect(() => {
    if (!ready) return;
    return subscribeRefreshScopes(["review", "workspace"], () => {
      void refresh();
    });
  }, [ready, refresh]);
  useEffect(() => {
    const requestId = ++detailSequence.current;
    let active = true;
    setPending(null);
    setWatchReplacement(false);
    if (!ready || !selected) { setDetail(null); return; }
    setDetail(null);
    setError(null);
    void desktopIpc.getReview(selected).then((result) => {
      if (!active || selectedRef.current !== selected || requestId !== detailSequence.current) return;
      setDetail(result);
      setEditInput(result.candidate.editableInput ?? "");
      setError(null);
    }).catch((reason: unknown) => { if (active && selectedRef.current === selected && requestId === detailSequence.current) setError(safeError(reason, tRef.current)); });
    return () => { active = false; detailSequence.current += 1; };
  }, [ready, selected]);

  useEffect(() => {
    if (!ready || !selected || !watchReplacement) return;
    let active = true;
    let timer = 0;
    const poll = async () => {
      const requestId = ++detailSequence.current;
      try {
        const result = await desktopIpc.getReview(selected);
        if (!active || selectedRef.current !== selected || requestId !== detailSequence.current) return;
        setDetail(result);
        if (result.replacement?.reqa) {
          setWatchReplacement(false);
          return;
        }
        timer = window.setTimeout(poll, 1500);
      } catch (reason) {
        if (active) {
          setError(safeError(reason, tRef.current));
          setWatchReplacement(false);
        }
      }
    };
    timer = window.setTimeout(poll, 750);
    return () => { active = false; window.clearTimeout(timer); };
  }, [ready, selected, watchReplacement]);

  async function refreshDetail(reviewId: string) {
    const requestId = ++detailSequence.current;
    try {
      const result = await desktopIpc.getReview(reviewId);
      if (selectedRef.current === reviewId && requestId === detailSequence.current) setDetail(result);
    } catch (reason) {
      if (selectedRef.current === reviewId && requestId === detailSequence.current) setError(safeError(reason, tRef.current));
    }
  }

  useEffect(() => {
    setPending((current) => current && (current.reviewId !== selected || current.version !== detail?.version) ? null : current);
  }, [selected, detail?.version]);

  async function commitAction() {
    if (!detail || !pending || submittingRef.current) return;
    if (pending.reviewId !== selectedRef.current || pending.reviewId !== detail.reviewId || pending.version !== detail.version) {
      setPending(null);
      return;
    }
    detailSequence.current += 1;
    queueSequence.current += 1;
    submittingRef.current = true;
    setSubmitting(true);
    setLoading(true);
    try {
      const updated = pending?.action === "ACCEPT"
        ? await desktopIpc.acceptReview(detail.reviewId, detail.version)
        : pending?.action === "REJECT"
          ? await desktopIpc.rejectReview(detail.reviewId, detail.version, reasonCode)
          : await desktopIpc.editReview(detail.reviewId, detail.version, editInput);
      setPending(null);
      const list = await desktopIpc.listReviews(filter, "20", cursorRef.current);
      setItems(list.items);
      setNextCursor(list.nextCursor);
      if (selectedRef.current !== updated.reviewId) return;
      setDetail(updated);
      setWatchReplacement(Boolean(updated.replacementJobId));
      setError(null);
      pushToast({ kind: "success", title: t("toast.reviewSaved"), detail: updated.reviewId });
      appendOutput({ level: "success", source: "review", message: `${updated.reviewId} -> ${updated.state}` });
    } catch (reason) {
      if (reason instanceof DesktopIpcError && reason.diagnostic.code === "DF436") {
        setPending(null);
        try {
          const latest = await desktopIpc.getReview(detail.reviewId);
          if (selectedRef.current !== latest.reviewId) return;
          setDetail(latest);
          const queue = await desktopIpc.listReviews(filter, "20", cursorRef.current);
          setItems(queue.items);
          setError(t("review.changedElsewhere"));
        } catch (refreshError) {
          setError(safeError(refreshError, t));
        }
      } else {
        setError(safeError(reason, tRef.current));
      }
    }
    finally {
      submittingRef.current = false;
      setSubmitting(false);
      setLoading(false);
    }
  }

  function requestAction(action: "ACCEPT" | "REJECT" | "EDIT", event: MouseEvent<HTMLButtonElement>) {
    focusReturnRef.current = event.currentTarget;
    if (detail && detail.reviewId === selectedRef.current) setPending({ reviewId: detail.reviewId, version: detail.version, action });
  }

  useEffect(() => {
    if (!ready || !selected) return;
    document.querySelector(".data-list .data-list-item.selected")?.scrollIntoView?.({ block: "nearest" });
  }, [ready, selected]);

  useEffect(() => {
    if (!ready || pending || loading || submitting || items.length === 0) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (document.querySelector('[role="dialog"]')) return;
      const target = event.target as HTMLElement | null;
      if (target && (["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName) || target.isContentEditable)) {
        return;
      }
      const key = event.key.toLowerCase();
      if (event.key === "ArrowDown" || key === "j") {
        event.preventDefault();
        const idx = items.findIndex((item) => item.reviewId === selected);
        const nextItem = items[idx < 0 ? 0 : Math.min(items.length - 1, idx + 1)];
        if (nextItem) {
          setSelected(nextItem.reviewId);
          setPending(null);
          setWatchReplacement(false);
        }
      } else if (event.key === "ArrowUp" || key === "k") {
        event.preventDefault();
        const idx = items.findIndex((item) => item.reviewId === selected);
        const prevItem = items[idx <= 0 ? 0 : idx - 1];
        if (prevItem) {
          setSelected(prevItem.reviewId);
          setPending(null);
          setWatchReplacement(false);
        }
      } else if (key === "a" && detail && (detail.state === "OPEN" || detail.state === "CLAIMED")) {
        event.preventDefault();
        setPending({ reviewId: detail.reviewId, version: detail.version, action: "ACCEPT" });
      } else if (key === "r" && detail && (detail.state === "OPEN" || detail.state === "CLAIMED")) {
        event.preventDefault();
        setPending({ reviewId: detail.reviewId, version: detail.version, action: "REJECT" });
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [ready, pending, loading, submitting, items, selected, detail]);

  if (!ready) return <Empty message={t("review.openWorkspace")} actionLabel={t("workbench.chooseWorkspace")} onAction={requestWorkspacePick} />;
  return (
    <section className="data-page" aria-label={t("review.workspace")} aria-busy={loading || submitting}>
      <p className="visually-hidden" role="status" aria-live="polite">{loading ? t("review.updating") : ""}</p>
      <div className="data-toolbar">
        <p>{t("review.readBeforeDecision")}</p>
        <div className="welcome-actions-row">
          <a className="secondary-action" href="#/studio">{t("review.openModelStudio")}</a>
          <button className="secondary-action" onClick={() => void refresh()} disabled={loading || submitting}>{t("datasets.refresh")}</button>
        </div>
      </div>
      {error && <p className="data-error" role="alert">{error} · {t("review.refreshBeforeRetry")}</p>}
      <div className="review-filters" role="group" aria-label={t("review.status")}>
        {(["OPEN", "CLAIMED", "DECIDED", "CANCELLED", "INVALID"] as const).map((state) => <button key={state} disabled={submitting} className={filter === state ? "selected" : ""} aria-pressed={filter === state} onClick={() => { if (state === filter) return; queueSequence.current += 1; filterRef.current = state; setItems([]); setSelected(null); setDetail(null); setFilter(state); setCursor(""); cursorRef.current = ""; setNextCursor(""); setHistory([]); setPending(null); setWatchReplacement(false); }}>{reviewStateLabel(state, t)}</button>)}
        <span className="review-shortcuts-hint">{t("review.shortcutsHint")}</span>
      </div>
      <div className="page-controls">
        <button className="secondary-action" disabled={!history.length || loading || submitting} onClick={() => void refresh(history.at(-1)!, history.slice(0, -1))}>{t("datasets.previous")}</button>
        <button className="secondary-action" disabled={!nextCursor || loading || submitting} onClick={() => void refresh(nextCursor, [...history, cursor])}>{t("datasets.next")}</button>
      </div>
      <div className="data-layout review-layout">
        <div className="data-list" aria-label={t("review.items")}>{items.length === 0 ? <Empty message={t("review.noItems")} /> : items.map((item) => <button key={item.reviewId} disabled={submitting} className={`data-list-item${selected === item.reviewId ? " selected" : ""}`} aria-pressed={selected === item.reviewId} onClick={() => { setSelected(item.reviewId); setPending(null); setWatchReplacement(false); }}><strong>{qaStatusLabel(item.qaStatus, t)} · {t(item.mode === "source_only" ? "review.sourceAndOutput" : "review.expectedOutput")}</strong><span>{item.sourcePreview ?? t("common.emptyValue")}</span><small>{dateFormatter.format(new Date(item.updatedAt))}</small></button>)}</div>
        <div className="data-detail">{!detail ? <Empty message={t("review.chooseToView")} /> : <>
          <div className="data-detail-heading"><div><span className="eyebrow">{qaStatusLabel(detail.qa.status, t)} · {reviewStateLabel(detail.state, t)}</span><h2 ref={detailHeadingRef} tabIndex={-1}>{t("review.item")}</h2></div></div>
          <div className="review-content"><h3>{t("review.data")}</h3><label>{t("review.source")}<pre>{detail.candidate.inputPreview ?? t("common.emptyValue")}</pre></label>{detail.candidate.targetIsNull ? <p className="null-target">{t("review.noExpectedOutput")}</p> : <label>{t("review.expectedOutput")}<pre>{detail.candidate.targetPreview ?? t("common.emptyValue")}</pre></label>}<h3>{t("review.qualityChecks")}</h3><p>{qaStatusExplanation(detail.qa.status, t)}</p><details className="review-findings"><summary>{detail.qa.findings.length ? t("review.findingDetails", { count: detail.qa.findings.length }) : t("review.noFindingDetails")}</summary>{detail.qa.findings.length ? <ul>{detail.qa.findings.map((finding, index) => <li key={`${finding.validatorId}:${finding.detailCode}:${index}`}>{finding.severity} · {finding.validatorId} · {finding.detailCode}</li>)}</ul> : <p>{t("review.noFindings")}</p>}</details></div>
          {detail.decision && <p className="canonical-decision">{t("review.decisionRecorded", { decision: decisionLabel(detail.decision.action, t), date: new Intl.DateTimeFormat(language === "vi" ? "vi-VN" : "en-US").format(new Date(detail.decision.acceptedAt)) })}</p>}
          {detail.replacement && <div className="replacement-panel"><h3>{t("review.replacement")}</h3><p>{detail.replacement.inputPreview}</p><p>{t("review.qualityCheck", { status: qaStatusLabel(detail.replacement.reqa?.status ?? "PENDING", t) })}</p><button className="secondary-action" onClick={() => void refreshDetail(detail.reviewId)}>{t("review.refreshReplacement")}</button></div>}
          {detail.state === "OPEN" || detail.state === "CLAIMED" ? <div className="review-actions"><h3>{t("review.chooseAction")}</h3><div className="action-buttons"><button className="primary-action" disabled={loading || submitting} onClick={(event) => requestAction("ACCEPT", event)}>{t("review.accept")}</button><button className="secondary-action danger-button" disabled={loading || submitting} onClick={(event) => requestAction("REJECT", event)}>{t("review.reject")}</button><button className="secondary-action" disabled={loading || submitting || !detail.candidate.editAvailable} onClick={(event) => requestAction("EDIT", event)}>{t("review.edit")}</button></div>
            {pending?.action === "REJECT" && <label>{t("review.reasonCode")}<input id="review-reason" value={reasonCode} maxLength={128} onChange={(event) => setReasonCode(event.target.value)} /></label>}
            {pending?.action === "EDIT" && <label>{t("review.editedSource")}<textarea id="review-edit-input" value={editInput} maxLength={65536} onChange={(event) => setEditInput(event.target.value)} /></label>}
            {pending && <div className="confirm-panel" ref={confirmRef} role="group" aria-labelledby="review-confirm-title" aria-describedby="review-confirm-copy"><strong id="review-confirm-title">{pending?.action === "ACCEPT" ? t("review.confirmAccept") : pending?.action === "REJECT" ? t("review.confirmReject") : t("review.confirmEdit")}</strong><p id="review-confirm-copy">{pending?.action === "ACCEPT" ? t("review.acceptExplain") : pending?.action === "REJECT" ? t("review.rejectExplain") : t("review.editExplain")}</p><button className="primary-action" disabled={loading || submitting || (pending?.action === "REJECT" && !reasonCode.trim()) || (pending?.action === "EDIT" && !editInput.trim())} onClick={() => void commitAction()}>{loading ? t("review.saving") : t("review.confirm")}</button><button className="secondary-action" disabled={loading || submitting} onClick={() => setPending(null)}>{t("review.cancel")}</button></div>}
          </div> : <p className="canonical-decision">{t("review.terminal")}</p>}
          <details className="provenance-panel"><summary>{t("review.audit", { count: detail.events.length })}</summary><dl><dt>{t("review.version")}</dt><dd>{detail.version}</dd><dt>{t("review.candidateArtifact")}</dt><dd><code>{detail.provenance.candidateArtifactId}</code></dd></dl>{detail.events.map((event) => <div key={`${event.eventSeq}:${event.eventType}`}><span>#{event.eventSeq} {event.eventType}</span><small>{event.stateAfter} · v{event.itemVersion}</small></div>)}</details>
        </>}</div>
      </div>
    </section>
  );
}

function Empty({
  message,
  actionLabel,
  onAction,
}: {
  message: string;
  actionLabel?: string;
  onAction?: () => void;
}) {
  return (
    <div className="empty-inline">
      <span>{message}</span>
      {actionLabel && onAction && (
        <button type="button" className="primary-action empty-inline-action" onClick={onAction}>
          {actionLabel}
        </button>
      )}
    </div>
  );
}

function qaStatusLabel(status: string, t: (key: TranslationKey) => string): string {
  const key = ({ ACCEPT: "review.qa.accept", SUSPICIOUS: "review.qa.suspicious", REJECT: "review.qa.reject", PENDING: "review.qa.pending" } as Record<string, TranslationKey>)[status] ?? "review.qa.unknown";
  return t(key);
}

function verificationStateLabel(state: string, t: (key: TranslationKey) => string): string {
  const key = ({ VALID: "verify.verified", INVALID: "verify.needsAttention", UNVERIFIED: "verify.notVerified" } as Record<string, TranslationKey>)[state] ?? "verify.unavailable";
  return t(key);
}

function qaStatusExplanation(status: string, t: (key: TranslationKey) => string): string {
  const key = ({ ACCEPT: "review.qa.acceptExplain", SUSPICIOUS: "review.qa.suspiciousExplain", REJECT: "review.qa.rejectExplain", PENDING: "review.qa.pendingExplain" } as Record<string, TranslationKey>)[status] ?? "review.qa.unknownExplain";
  return t(key);
}

function reviewStateLabel(state: string, t: (key: TranslationKey) => string): string {
  const key = ({ OPEN: "review.state.open", CLAIMED: "review.state.claimed", DECIDED: "review.state.decided", CANCELLED: "review.state.cancelled", INVALID: "review.state.invalid" } as Record<string, TranslationKey>)[state] ?? "review.state.unknown";
  return t(key);
}

function decisionLabel(action: string, t: (key: TranslationKey) => string): string {
  const key = ({ ACCEPT: "review.decision.accepted", EDIT: "review.decision.edited", REJECT: "review.decision.rejected" } as Record<string, TranslationKey>)[action] ?? "review.decision.recorded";
  return t(key);
}
