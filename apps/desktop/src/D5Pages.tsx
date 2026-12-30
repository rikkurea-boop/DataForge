import { useCallback, useEffect, useRef, useState } from "react";
import { DesktopIpcError, desktopIpc } from "./desktopIpc";
import { useI18n } from "./i18n";
import type { TranslationKey } from "./i18n";
import {
  appendOutput,
  pushToast,
  requestWorkspacePick,
  subscribeRefreshScopes,
} from "./workbenchBus";
import type {
  BackendStatus,
  DatasetListResult,
  DatasetSummary,
  DiagnosticsPreflightResult,
  DiagnosticsMicTestResult,
  McpSetupStatus,
  StudioColabStatus,
  PreflightEngineItem,
  DiagnosticDoctorResult,
  DiagnosticFindingView,
  DiagnosticReportResult,
  ExportDestination,
  ExportPreparation,
  ExportResult,
  RecentCapabilityFailure,
  RecentPluginFailure,
  SearchResponse,
  WorkspaceResult,
} from "./desktopIpc";

const safeError = (error: unknown, t: (key: TranslationKey) => string) => error instanceof DesktopIpcError
  ? error.diagnostic.code === "DF612"
    ? t("export.folderCollision")
    : `${t("common.error.operation")} (${error.diagnostic.code})`
  : t("common.error.operation");

const exportStateKeys: Record<"incomplete" | "ready" | "completed", TranslationKey> = {
  incomplete: "export.state.incomplete",
  ready: "export.state.ready",
  completed: "export.state.completed",
};

function DatasetPicker({
  datasets,
  selected,
  onSelect,
  onNext,
  hasNext,
  loading,
  t,
}: {
  datasets: DatasetSummary[];
  selected: string;
  onSelect: (id: string) => void;
  onNext: () => void;
  hasNext: boolean;
  loading: boolean;
  t: (key: TranslationKey) => string;
}) {
  return <div className="d5-dataset-picker">
    <label htmlFor="d5-dataset">{t("search.verifiedDataset")}</label>
    <select id="d5-dataset" value={selected} disabled={loading || datasets.length === 0} onChange={(event) => onSelect(event.target.value)}>
      {datasets.length === 0 && <option value="">{t("export.noDatasets")}</option>}
      {datasets.map((item) => <option key={item.manifestArtifactId} value={item.manifestArtifactId}>
        {datasetTitle(item, t)} · {t(item.verificationState === "VALID" ? "export.verified" : "export.needsAttention")}
      </option>)}
    </select>
    <button type="button" className="secondary-action" onClick={onNext} disabled={!hasNext || loading}>{t("export.moreDatasets")}</button>
  </div>;
}

function useDatasets(ready: boolean, t: (key: TranslationKey) => string) {
  const tRef = useRef(t);
  tRef.current = t;
  const [page, setPage] = useState<DatasetListResult | null>(null);
  const [cursor, setCursor] = useState("");
  const [history, setHistory] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const loadSequence = useRef(0);
  const load = useCallback(async (nextCursor: string, nextHistory?: string[]) => {
    if (!ready) return;
    const requestId = ++loadSequence.current;
    setLoading(true);
    try {
      const next = await desktopIpc.listDatasets("20", nextCursor);
      if (requestId !== loadSequence.current) return;
      setPage(next);
      setCursor(nextCursor);
      if (nextHistory) setHistory(nextHistory);
      setError(null);
    } catch (reason) { if (requestId === loadSequence.current) setError(safeError(reason, tRef.current)); }
    finally { if (requestId === loadSequence.current) setLoading(false); }
  }, [ready]);
  useEffect(() => {
    setLoading(false);
    void load("", []);
    return () => { loadSequence.current += 1; };
  }, [load]);
  useEffect(() => {
    if (!ready) return;
    return subscribeRefreshScopes(["datasets", "search", "export", "workspace"], () => {
      void load(cursor);
    });
  }, [ready, cursor, load]);
  const next = () => {
    if (!page?.nextCursor) return;
    void load(page.nextCursor, [...history, cursor]);
  };
  const previous = () => {
    const prior = history.at(-1);
    if (prior === undefined) return;
    void load(prior, history.slice(0, -1));
  };
  return { datasets: page?.datasets ?? [], loading, error, next, previous, hasNext: Boolean(page?.nextCursor), hasPrevious: history.length > 0 };
}

function Empty({ children }: { children: string }) {
  return <p className="d5-empty">{children}</p>;
}

function readSearchQueryFromHash(): string {
  const hash = window.location.hash;
  const qIdx = hash.indexOf("?");
  if (qIdx < 0) return "";
  return new URLSearchParams(hash.slice(qIdx + 1)).get("q") ?? "";
}

export function SearchPage({ ready }: { ready: boolean }) {
  const { t } = useI18n();
  const tRef = useRef(t);
  tRef.current = t;
  const listing = useDatasets(ready, t);
  const [selected, setSelected] = useState("");
  const [selectedNameResult, setSelectedNameResult] = useState<DatasetSummary | null>(null);
  const [query, setQuery] = useState(readSearchQueryFromHash);
  const [submitted, setSubmitted] = useState("");
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const requestSequence = useRef(0);
  const lastQueryKey = useRef("");
  const [nameMatches, setNameMatches] = useState<DatasetListResult | null>(null);
  const [nameCursor, setNameCursor] = useState("");
  const [nameHistory, setNameHistory] = useState<string[]>([]);
  const [nameSearching, setNameSearching] = useState(false);
  const nameSearchSequence = useRef(0);
  const lastNameQuery = useRef("");
  const pageDataset = listing.datasets.find((item) => item.manifestArtifactId === selected);
  const dataset = selectedNameResult?.manifestArtifactId === selected ? selectedNameResult : pageDataset;
  const datasetId = dataset?.manifestArtifactId;
  const datasetHash = dataset?.manifestContentHash;
  const datasetValid = dataset?.verificationState === "VALID";
  const nameQuery = query.trim().toLowerCase();
  const matchingDatasets = nameMatches?.datasets ?? [];
  const pickerDatasets = dataset && !listing.datasets.some((item) => item.manifestArtifactId === selected)
    ? [dataset, ...listing.datasets]
    : listing.datasets;

  useEffect(() => {
    const syncQuery = () => {
      const next = readSearchQueryFromHash();
      if (next) setQuery(next);
    };
    window.addEventListener("hashchange", syncQuery);
    return () => window.removeEventListener("hashchange", syncQuery);
  }, []);

  useEffect(() => {
    const requestId = ++nameSearchSequence.current;
    let active = true;
    if (!ready || !nameQuery) {
      lastNameQuery.current = "";
      setNameMatches(null);
      setNameCursor("");
      setNameHistory([]);
      setNameSearching(false);
      return () => { active = false; };
    }
    if (lastNameQuery.current !== nameQuery) {
      lastNameQuery.current = nameQuery;
      setNameMatches(null);
      setNameHistory([]);
      if (nameCursor) {
        setNameCursor("");
        return () => { active = false; };
      }
    }
    setNameSearching(true);
    const timer = window.setTimeout(() => {
      void desktopIpc.searchDatasetNames(nameQuery, "20", nameCursor)
        .then((page) => { if (active && requestId === nameSearchSequence.current) setNameMatches(page); })
        .catch((reason: unknown) => { if (active && requestId === nameSearchSequence.current) setError(safeError(reason, tRef.current)); })
        .finally(() => { if (active && requestId === nameSearchSequence.current) setNameSearching(false); });
    }, 220);
    return () => { active = false; window.clearTimeout(timer); };
  }, [ready, nameQuery, nameCursor]);

  useEffect(() => {
    if (!listing.datasets.some((item) => item.manifestArtifactId === selected)
      && selectedNameResult?.manifestArtifactId !== selected) {
      setSelected(listing.datasets.find((item) => item.verificationState === "VALID")?.manifestArtifactId ?? "");
      setResult(null);
    }
  }, [listing.datasets, selected, selectedNameResult]);

  const search = useCallback(async (cursor = "", queryValue = query.trim()) => {
    if (!queryValue) { setError(tRef.current("search.enterWords")); setResult(null); return; }
    if (!ready || !datasetId || !datasetHash || !datasetValid) return;
    const requestId = ++requestSequence.current;
    lastQueryKey.current = `${datasetId}\u0000${datasetHash}\u0000${queryValue}`;
    setLoading(true);
    setError(null);
    try {
      const page = await desktopIpc.searchCorpus(datasetId, datasetHash, queryValue, cursor);
      if (requestId !== requestSequence.current) return;
      setResult(page);
      setSubmitted(queryValue);
    } catch (reason) {
      if (requestId === requestSequence.current) { setError(safeError(reason, tRef.current)); setResult(null); }
    } finally { if (requestId === requestSequence.current) setLoading(false); }
  }, [ready, datasetId, datasetHash, datasetValid, query]);

  useEffect(() => {
    setLoading(false);
    const queryValue = query.trim();
    if (!ready || !queryValue || !datasetId || !datasetHash || !datasetValid) {
      lastQueryKey.current = "";
      return;
    }
    const key = `${datasetId}\u0000${datasetHash}\u0000${queryValue}`;
    const timer = window.setTimeout(() => {
      if (lastQueryKey.current !== key) void search("", queryValue);
    }, 220);
    return () => { window.clearTimeout(timer); requestSequence.current += 1; };
  }, [ready, query, datasetId, datasetHash, datasetValid, search]);

  if (!ready) return <section className="d5-panel"><Empty>{t("search.localWorkspace")}</Empty><button type="button" className="primary-action empty-inline-action" onClick={requestWorkspacePick}>{t("workbench.chooseWorkspace")}</button></section>;
  return <section className="d5-page" aria-label={t("search.localCorpus")}>
    <div className="d5-panel">
      <p className="d5-explainer"><strong>{t("search.matchingRecords")}</strong> — {t("search.explainer")}</p>
      <DatasetPicker datasets={pickerDatasets} selected={selected} onSelect={(id) => { requestSequence.current += 1; lastQueryKey.current = ""; setLoading(false); setSelectedNameResult(null); setSelected(id); setResult(null); setSubmitted(""); setError(null); }} onNext={listing.next} hasNext={listing.hasNext} loading={listing.loading} t={t} />
      <div className="d5-page-nav"><button type="button" className="secondary-action" onClick={listing.previous} disabled={!listing.hasPrevious || listing.loading}>{t("export.previousDatasets")}</button><span>{listing.loading ? t("export.loading") : t("export.shown", { count: listing.datasets.length })}</span></div>
      <form className="d5-search-form" aria-label={t("search.localCorpus")} onSubmit={(event) => { event.preventDefault(); void search(); }}>
        <label htmlFor="d5-query">{t("search.wordsToFind")}</label>
        <div><input id="d5-query" value={query} maxLength={512} onChange={(event) => { requestSequence.current += 1; lastQueryKey.current = ""; setLoading(false); setQuery(event.target.value); setResult(null); setSubmitted(""); setError(null); }} placeholder={t("search.placeholder")} /><button type="submit" className="primary-action" disabled={loading || !dataset || dataset.verificationState !== "VALID"}>{loading ? t("search.searching") : t("search.search")}</button></div>
      </form>
      {nameQuery && <div className="d5-dataset-name-matches" aria-live="polite">
        <strong>{t("search.matchingDatasets")}</strong>
        {nameSearching ? <p>{t("export.loading")}</p> : matchingDatasets.length === 0 ? <p>{t("search.noDatasetMatches")}</p> : matchingDatasets.map((item) => (
          <button key={item.manifestArtifactId} type="button" className="secondary-action" onClick={() => {
            requestSequence.current += 1;
            lastQueryKey.current = "";
            setLoading(false);
            setSelectedNameResult(item);
            setSelected(item.manifestArtifactId);
            setResult(null);
            setSubmitted("");
            setError(null);
          }}>{item.displayName ?? t("datasets.dataset")}</button>
        ))}
        {nameMatches && <div className="page-controls">
          <button type="button" className="secondary-action" disabled={!nameHistory.length || nameSearching} onClick={() => {
            const previous = nameHistory[nameHistory.length - 1];
            if (previous === undefined) return;
            setNameHistory((items) => items.slice(0, -1));
            setNameCursor(previous);
          }}>{t("datasets.previous")}</button>
          <button type="button" className="secondary-action" disabled={!nameMatches.nextCursor || nameSearching} onClick={() => {
            if (!nameMatches.nextCursor) return;
            setNameHistory((items) => [...items, nameCursor]);
            setNameCursor(nameMatches.nextCursor);
          }}>{t("datasets.next")}</button>
        </div>}
      </div>}
      {listing.error && <p className="d5-error" role="alert">{listing.error}</p>}
      {error && <p className="d5-error" role="alert">{error}</p>}
    </div>
    {result && <div className="d5-panel d5-results" aria-live="polite">
      <div className="d5-results-heading"><div><span className="eyebrow">{t("search.matchingRecords")}</span><h2>{dataset ? datasetTitle(dataset, t) : t("search.verifiedDataset")}</h2><p>{t("search.query", { query: submitted, count: result.results.length })}</p><details><summary>{t("search.datasetIdentifiers")}</summary><dl><dt>{t("datasets.datasetId")}</dt><dd><code>{result.datasetId}</code></dd><dt>{t("export.manifestArtifact")}</dt><dd><code>{result.manifestArtifactId}</code></dd><dt>{t("import.contentHash")}</dt><dd><code>{result.manifestContentHash}</code></dd></dl></details></div><span className="d5-quality">{t("search.localLexical")}</span></div>
      {result.results.length === 0 ? <Empty>{t("search.noResults")}</Empty> : result.results.map((row) => <article className="d5-result" key={row.recordId}>
        <p>{row.snippet}</p>
        <details><summary>{t("search.recordProvenance")}</summary><dl>
          <dt>{t("datasets.recordId")}</dt><dd><code>{row.recordId}</code></dd>
          <dt>{t("import.sourceId")}</dt><dd><code>{row.sourceAssetId}</code></dd>
          <dt>{t("import.contentHash")}</dt><dd><code>{row.recordContentSha256}</code></dd>
          <dt>{t("datasets.recordArtifact")}</dt><dd><code>{row.recordArtifactId}</code></dd>
          <dt>{t("search.matchingWords")}</dt><dd>{row.matchedTerms.join(", ")}</dd>
        </dl></details>
      </article>)}
      <div className="d5-page-nav"><span>{result.page.end ? t("search.endResults") : t("search.moreResults")}</span><button type="button" className="secondary-action" disabled={!result.page.nextCursor || loading} onClick={() => void search(result.page.nextCursor, submitted)}>{t("search.nextResults")}</button></div>
    </div>}
  </section>;
}

export function ExportPage({ ready }: { ready: boolean }) {
  const { t, language } = useI18n();
  const tRef = useRef(t);
  tRef.current = t;
  const listing = useDatasets(ready, t);
  const [selected, setSelected] = useState("");
  const [prepared, setPrepared] = useState<ExportPreparation | null>(null);
  const [destination, setDestination] = useState<(ExportDestination & { displayName: string; displayPath: string }) | null>(null);
  const [completed, setCompleted] = useState<{ manifestId: string; result: ExportResult } | null>(null);
  const result = completed?.manifestId === selected ? completed.result : null;
  const [exporting, setExporting] = useState(false);
  const exportInFlight = useRef(false);
  const selectedRef = useRef(selected);
  selectedRef.current = selected;
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const dataset = listing.datasets.find((item) => item.manifestArtifactId === selected);

  useEffect(() => {
    if (exporting) return;
    if (!listing.datasets.some((item) => item.manifestArtifactId === selected)) {
      const first = listing.datasets.find((item) => item.verificationState === "VALID") ?? listing.datasets[0];
      // A click can land after the list commits but before this effect runs.
      setSelected((current) => current === selected ? (first?.manifestArtifactId ?? "") : current);
      setPrepared(null);
    }
  }, [listing.datasets, selected, exporting]);
  useEffect(() => {
    let active = true;
    if (!ready || !dataset || dataset.verificationState !== "VALID") { setPrepared(null); return; }
    setPrepared(null);
    setCompleted(null);
    setLoading(true);
    void desktopIpc.prepareExport(dataset.manifestArtifactId, dataset.manifestContentHash)
      .then((value) => { if (active) { setPrepared(value); setError(null); } })
      .catch((reason) => { if (active) { setError(safeError(reason, tRef.current)); setPrepared(null); } })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [ready, selected, dataset?.manifestContentHash, dataset?.manifestArtifactId]);

  async function chooseDestination() {
    setError(null);
    try {
      const selection = await desktopIpc.selectExportDestination();
      setDestination(selection.selected && selection.displayName && selection.displayPath
        ? { ...selection, displayName: selection.displayName, displayPath: selection.displayPath }
        : null);
      setCompleted(null);
      if (selection.selected && (!selection.displayName || !selection.displayPath)) setError(t("export.destinationUnavailable"));
    } catch (reason) { setDestination(null); setCompleted(null); setError(safeError(reason, t)); }
  }

  async function runExport() {
    if (exportInFlight.current || !dataset || !prepared || prepared.verificationState !== "VALID" || !destination) return;
    const manifestId = dataset.manifestArtifactId;
    exportInFlight.current = true;
    setExporting(true);
    setLoading(true);
    setError(null);
    setCompleted(null);
    try {
      const exportResult = await desktopIpc.runExport(dataset.manifestArtifactId, dataset.manifestContentHash);
      if (selectedRef.current !== manifestId) return;
      setCompleted({ manifestId, result: exportResult });
      pushToast({ kind: "success", title: t("toast.exportComplete"), detail: exportResult.outputName });
      appendOutput({ level: "success", source: "export", message: exportResult.outputName });
    }
    catch (reason) {
      setError(safeError(reason, t));
      if (reason instanceof DesktopIpcError && reason.diagnostic.code === "DF612") setDestination(null);
    }
    finally { exportInFlight.current = false; setExporting(false); setLoading(false); }
  }

  if (!ready) return <section className="d5-panel"><Empty>{t("export.localWorkspace")}</Empty><button type="button" className="primary-action empty-inline-action" onClick={requestWorkspacePick}>{t("workbench.chooseWorkspace")}</button></section>;
  const previewCounts = prepared?.verificationState === "VALID" ? prepared.splitCounts : dataset?.splitCounts;
  const files = previewCounts
    ? [...["train", "validation", "test"].filter((name) => Object.hasOwn(previewCounts, name)).map((name) => `${name}.jsonl`), "manifest.json"]
    : [];
  const acceptedCount = dataset?.counts?.accepted;
  const exportReady = Boolean(dataset && dataset.verificationState === "VALID" && prepared?.verificationState === "VALID");
  const outputPath = destination && result ? exportLocation(destination.displayPath, result.outputName) : null;
  const step1State = result ? "completed" : exportReady ? "ready" : "incomplete";
  const step2State = result ? "completed" : destination ? "ready" : "incomplete";
  const step3State = result ? "completed" : exportReady && destination ? "ready" : "incomplete";
  const step3Reason = !dataset ? "export.step3SelectDataset" : !exportReady ? "export.step3VerifyDataset" : !destination ? "export.chooseBeforeExport" : null;
  return <section className="d5-page" aria-label={t("nav.export")}>
    <div className={`d5-export-step d5-export-step-${step1State}`} data-export-step="1" data-state={step1State}>
      {listing.error && <p className="d5-error" role="alert">{listing.error}</p>}
      <div className="d5-export-step-heading"><span className="step-number" aria-hidden="true">1</span><div><span className="export-step-label">{t("export.step1")}</span><h2>{t("export.processedDatasets")}</h2><p>{t("export.step1Help")}</p></div><span className={`export-step-state ${step1State}`}>{t(exportStateKeys[step1State])}</span></div>
      {listing.loading && listing.datasets.length === 0 ? <Empty>{t("export.loadingDatasets")}</Empty>
        : listing.datasets.length === 0 ? <div className="d5-empty-state">
          <Empty>{t("export.noDatasets")}</Empty>
          <nav aria-label={t("export.nextSteps")}><a href="#/sources">{t("export.goImport")}</a><a href="#/jobs">{t("export.viewJobs")}</a></nav>
        </div>
          : <div className="d5-export-datasets" role="group" aria-label={t("export.selectDataset")}>
            {listing.datasets.map((item) => <button
              key={item.manifestArtifactId}
              type="button"
              className={`d5-export-dataset${item.manifestArtifactId === selected ? " selected" : ""}`}
              disabled={exporting}
              aria-pressed={item.manifestArtifactId === selected}
              onClick={() => { setSelected(item.manifestArtifactId); setError(null); setDestination(null); setCompleted(null); }}
            >
              <strong>{datasetTitle(item, t)}</strong>
              <span>{dateLabel(item.publishedAt, language, t)} · {countLabel(item.counts?.accepted, t)} · {t(item.verificationState === "VALID" ? "export.verified" : "export.needsAttention")}</span>
              <span>{splitCountLabel(item.splitCounts, t)}</span>
            </button>)}
          </div>}
      {listing.datasets.length > 0 && <div className="d5-page-nav"><button type="button" className="secondary-action" onClick={listing.previous} disabled={exporting || !listing.hasPrevious || listing.loading}>{t("export.previousDatasets")}</button><span>{listing.loading ? t("export.loading") : t("export.shown", { count: listing.datasets.length })}</span><button type="button" className="secondary-action" onClick={listing.next} disabled={exporting || !listing.hasNext || listing.loading}>{t("export.moreDatasets")}</button></div>}
      {dataset && <section className="d5-selected-dataset" aria-label={t("export.selectedDataset")}>
        <h3>{t("export.selectedDataset")}</h3>
        <strong>{datasetTitle(dataset, t)}</strong>
        <span>{dateLabel(dataset.publishedAt, language, t)} · {countLabel(acceptedCount, t)} · SILVER</span>
        <span className={`d5-state ${dataset.verificationState === "VALID" ? "good" : "warn"}`}>
          {loading ? t("export.verifying") : prepared?.verificationState === "VALID" ? t("export.verifiedBy") : dataset.verificationState === "FAILED" ? t("export.couldNotVerify") : t("export.verificationRequired")}
        </span>
        {dataset.verificationState !== "VALID" && <p>{t("export.cannotExportUnverified")}</p>}
        <details><summary>{t("export.identifiers")}</summary><dl>
          {dataset.datasetId && <><dt>{t("datasets.datasetId")}</dt><dd><code>{dataset.datasetId}</code></dd></>}
          <dt>{t("export.manifestArtifact")}</dt><dd><code>{dataset.manifestArtifactId}</code></dd>
        </dl></details>
      </section>}
      {error && <p className="d5-error" role="alert">{error}</p>}
    </div>
    <section className={`d5-export-step d5-export-step-${step2State}`} data-export-step="2" data-state={step2State} aria-labelledby="export-destination-heading">
      <div className="d5-export-step-heading"><span className="step-number" aria-hidden="true">2</span><div><span className="export-step-label">{t("export.step2")}</span><h2 id="export-destination-heading">{t("export.chooseDestination")}</h2><p>{t("export.step2Help")}</p></div><span className={`export-step-state ${step2State}`}>{t(exportStateKeys[step2State])}</span></div>
      <button type="button" className="secondary-action" onClick={() => void chooseDestination()} disabled={exporting || loading || !exportReady}>{t("export.chooseDestination")}</button>
      {destination ? <p className="export-path"><strong>{t("export.saveTo")}</strong><code title={destination.displayPath} tabIndex={0}>{destination.displayPath}</code></p> : <p className="export-destination-required" role="status">{!dataset ? t("export.step3SelectDataset") : !exportReady ? t("export.step3VerifyDataset") : t("export.noDestination")}</p>}
    </section>
    <section className={`d5-export-step d5-export-step-${step3State}`} data-export-step="3" data-state={step3State} aria-labelledby="export-action-heading">
      <div className="d5-export-step-heading"><span className="step-number" aria-hidden="true">3</span><div><span className="export-step-label">{t("export.step3")}</span><h2 id="export-action-heading">{t("export.exportDataset")}</h2><p>{t("export.step3Help")}</p></div><span className={`export-step-state ${step3State}`}>{t(exportStateKeys[step3State])}</span></div>
      <h3>{t("export.willExport")}</h3>
      {files.length > 0 ? <ul className="export-expected-files">{files.map((file) => <li key={file}>{file}</li>)}</ul> : <p>{t("export.waitingContents")}</p>}
      {step3Reason && <p className="export-destination-required" role="status">{t(step3Reason)}</p>}
      <button type="button" className="primary-action" onClick={() => void runExport()} disabled={exporting || loading || !exportReady || !destination}>{loading ? t("export.exporting") : t("export.exportDataset")}</button>
    </section>
    {result && <div className="d5-panel d5-success" role="status"><strong>{t("export.complete")}</strong><span>{t("export.successFiles", { quality: result.qualityCeiling })}</span>{outputPath ? <p className="export-path"><strong>{t("export.savedToLabel")}</strong><code data-testid="export-success-path" title={outputPath} tabIndex={0}>{outputPath}</code></p> : <p>{t("export.destinationUnavailable")}</p>}<ul>{result.files.map((file) => <li key={file}><code>{file}</code></li>)}</ul></div>}
  </section>;
}

function datasetTitle(dataset: DatasetSummary, t: (key: TranslationKey, values?: Record<string, string | number>) => string): string {
  const profileNames: Record<string, TranslationKey> = {
    source_only: "dataset.profile.source_only",
    teacher_pair: "dataset.profile.teacher_pair",
    source_pair: "dataset.profile.source_pair",
    parallel_book_dataset: "dataset.profile.parallel_book_dataset",
  };
  return dataset.displayName ?? (dataset.profileId
    ? t(profileNames[dataset.profileId] ?? "dataset.profile.unknown")
    : dataset.counts?.accepted !== undefined
      ? `${t("datasets.dataset")} · ${countLabel(dataset.counts.accepted, t)}`
      : t("dataset.profile.unknown"));
}

function dateLabel(value: string, language: "en" | "vi", t: (key: TranslationKey) => string): string {
  const date = new Date(value);
  return Number.isNaN(date.valueOf())
    ? t("dataset.creationUnavailable")
    : new Intl.DateTimeFormat(language === "vi" ? "vi-VN" : "en-US", { dateStyle: "medium", timeZone: "UTC" }).format(date);
}

function countLabel(value: number | undefined, t: (key: TranslationKey, values?: Record<string, string | number>) => string): string {
  return value === undefined ? t("dataset.countUnavailable") : t(value === 1 ? "dataset.acceptedOne" : "dataset.acceptedMany", { count: value });
}

function splitCountLabel(value: DatasetSummary["splitCounts"], t: (key: TranslationKey, values?: Record<string, string | number>) => string): string {
  if (!value) return t("dataset.splitUnavailable");
  return ["train", "validation", "test"]
    .filter((name) => Object.hasOwn(value, name))
    .map((name) => t("export.countLabel", { name, count: value[name] ?? 0 }))
    .join(" · ");
}

function exportLocation(parent: string, outputName: string): string | null {
  if (!/^dataforge-dataset-[a-f0-9]{16}$/.test(outputName)) return null;
  return `${parent.replace(/\/+$/, "")}/${outputName}`;
}

type CapabilityState = "Ready" | "Unavailable" | "Needs attention" | "Checking" | "Not checked";
type CapabilitySummary = { name: string; state: CapabilityState; description: string; nextStep?: string };
type Translate = ReturnType<typeof useI18n>["t"];

function severityKey(value: number): TranslationKey {
  return (["diagnostics.severity.info", "diagnostics.severity.warning", "diagnostics.severity.error", "diagnostics.severity.critical"] as const)[value]
    ?? "diagnostics.severity.unknown";
}

function reportTitle(command: string, t: Translate): string {
  if (command.includes("documents")) return t("diagnostics.documents");
  if (command.includes("media")) return t("diagnostics.media");
  if (command.includes("teachers")) return t("diagnostics.translation");
  return command.includes("verify") ? t("diagnostics.savedObjectVerification") : t("diagnostics.systemStatus");
}

function Finding({ finding, t }: { finding: DiagnosticFindingView; t: Translate }) {
  const severity = severityKey(finding.severity);
  return <article className="d5-finding">
    <div><span className={`d5-state severity-${t(severity).toLowerCase()}`}>{t(severity)}</span><strong>{t("diagnostics.finding")}</strong><code>{finding.code}</code></div>
    {finding.suggestedAction && <p>{t("diagnostics.actionInDetails")}</p>}
    <details><summary>{t("diagnostics.technicalDetails")}</summary><dl>
      <dt>{t("diagnostics.safeSummary")}</dt><dd><code>{finding.safeSummary}</code></dd>
      {finding.suggestedAction && <><dt>{t("diagnostics.nextStep")}</dt><dd><code>{finding.suggestedAction}</code></dd></>}
      {finding.stage && <><dt>{t("diagnostics.stage")}</dt><dd><code>{finding.stage}</code></dd></>}
      {finding.artifact && <><dt>{t("diagnostics.artifact")}</dt><dd><code>{finding.artifact}</code></dd></>}
      {Object.entries(finding.evidence).map(([key, value]) => <div className="d5-evidence-row" key={key}><dt>{key.replaceAll("_", " ")}</dt><dd><code>{String(value)}</code></dd></div>)}
    </dl></details>
  </article>;
}

function Report({ report, t }: { report: DiagnosticReportResult; t: Translate }) {
  return <section className="d5-report">
    <div className="d5-report-heading"><h3>{reportTitle(report.command, t)}</h3><span>{report.ok ? t("diagnostics.reportNoErrors") : t("diagnostics.needsAttention")}</span></div>
    {report.findings.length === 0 ? <p className="d5-no-findings">{t("diagnostics.findings")}</p> : report.findings.map((finding, index) => <Finding key={`${finding.code}:${finding.artifact ?? ""}:${index}`} finding={finding} t={t} />)}
    {report.findingsTruncated && <p className="d5-error">{t("diagnostics.findingsLimited")}</p>}
    <details><summary>{t("diagnostics.safeStatus")}</summary><pre>{JSON.stringify(report.data, null, 2)}</pre></details>
  </section>;
}

function reportDataValue(data: Record<string, unknown>, camel: string, snake: string): unknown {
  return data[camel] ?? data[snake];
}

function capabilityStateLabel(state: CapabilityState, t: Translate): string {
  const keys: Record<CapabilityState, TranslationKey> = {
    Ready: "diagnostics.ready",
    Unavailable: "diagnostics.statusUnavailable",
    "Needs attention": "diagnostics.stateNeedsAttention",
    Checking: "diagnostics.stateChecking",
    "Not checked": "diagnostics.stateNotChecked",
  };
  return t(keys[state]);
}

function capabilitySummaries(
  status: DiagnosticReportResult | null,
  doctor: DiagnosticDoctorResult | null,
  ready: boolean,
  t: Translate,
): CapabilitySummary[] {
  const stateDbAvailable = status
    ? reportDataValue(status.data, "stateDbAvailable", "state_db_available") === true
    : false;
  const coreState: CapabilityState = !ready ? "Unavailable" : !status ? "Checking" : status.ok && stateDbAvailable ? "Ready" : "Needs attention";
  const coreDescription = coreState === "Ready"
    ? t("diagnostics.coreReady")
    : coreState === "Checking"
      ? t("diagnostics.coreChecking")
      : t("diagnostics.coreNeedsWorkspace");
  const capabilities: CapabilitySummary[] = [{ name: t("diagnostics.core"), state: coreState, description: coreDescription }];
  const reports = doctor?.reports ?? [];
  const sharedCapabilities = doctor?.capabilities ?? [];
  const capabilityKeys = [
    ["documents", "diagnostics.documents"],
    ["media", "diagnostics.media"],
    ["asr", "plugins.asr"],
  ] as const;
  for (const [id, nameKey] of capabilityKeys) {
    const value = sharedCapabilities.find((item) => item.id === id);
    if (!value) {
      capabilities.push({ name: t(nameKey), state: doctor ? "Not checked" : "Checking", description: t("diagnostics.capabilityNeedsAttention") });
      continue;
    }
    const readyState = value.state === "READY";
    const state: CapabilityState = readyState ? "Ready" : "Unavailable";
    const detail = id === "documents"
      ? value.state === "ASSETS_REQUIRED" ? t("plugins.chooseDocumentAssets") : value.state === "READY" ? t("diagnostics.docsReady") : t("diagnostics.docsUnavailable")
      : id === "media"
        ? value.state === "READY" ? t("diagnostics.mediaReady") : t("plugins.ffmpegRequired")
        : value.state === "MODEL_REQUIRED" ? t("plugins.chooseAsrModel") : value.state === "READY" ? t("diagnostics.mediaReady") : t("plugins.installAsr");
    capabilities.push({
      name: t(nameKey), state, description: detail,
      ...(!readyState ? { nextStep: t("diagnostics.optionalSetup") } : {}),
    });
  }

  const teacherReport = reports.find((report) => report.command.includes("teachers"));
  if (teacherReport) {
    const teacherTables = reportDataValue(teacherReport.data, "teacherTables", "teacher_tables");
    capabilities.push({
      name: t("diagnostics.translation"), state: teacherTables === true ? "Ready" : "Unavailable",
      description: teacherTables === true ? t("diagnostics.teacherReady") : t("diagnostics.teacherUnavailable"),
      ...(teacherTables === true ? {} : { nextStep: t("diagnostics.teacherNext") }),
    });
  }
  return capabilities;
}

function CapabilityCard({ capability, t }: { capability: CapabilitySummary; t: Translate }) {
  const state = capabilityStateLabel(capability.state, t);
  return <article className="d5-capability">
    <div><strong>{capability.name}</strong><span className={`d5-capability-state ${capability.state === "Ready" ? "ready" : capability.state === "Unavailable" || capability.state === "Needs attention" ? "unavailable" : "pending"}`}>{state}</span></div>
    <p>{capability.description}</p>
    {capability.nextStep && <p className="d5-next-step"><strong>{t("diagnostics.nextStep")}</strong> {capability.nextStep}</p>}
  </article>;
}

export function DiagnosticsPage({ backend, workspace }: { backend: BackendStatus; workspace: WorkspaceResult }) {
  const { t, language } = useI18n();
  const vi = language === "vi";
  const ready = backend.state === "connected" && workspace.state === "valid";
  const [status, setStatus] = useState<DiagnosticReportResult | null>(null);
  const [doctor, setDoctor] = useState<DiagnosticDoctorResult | null>(null);
  const [recentCapabilityFailure, setRecentCapabilityFailure] = useState<RecentCapabilityFailure | null>(null);
  const [recentPluginFailure, setRecentPluginFailure] = useState<RecentPluginFailure | null>(null);
  const [fixResults, setFixResults] = useState<{ appliedCount: number; reports: DiagnosticReportResult[] } | null>(null);
  const [verify, setVerify] = useState<DiagnosticReportResult | null>(null);
  const [verifyKind, setVerifyKind] = useState<"run" | "artifact">("artifact");
  const [identifier, setIdentifier] = useState("");
  const [confirmFix, setConfirmFix] = useState(false);
  const [fixAcknowledged, setFixAcknowledged] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [openSetup, setOpenSetup] = useState<"cloud" | "ssh" | "hf" | null>(null);
  const [preflight, setPreflight] = useState<DiagnosticsPreflightResult | null>(null);
  const [mcpSetup, setMcpSetup] = useState<McpSetupStatus | null>(null);
  const [mcpCopied, setMcpCopied] = useState<"" | "default" | "paper2exec">("");
  const [mic, setMic] = useState<DiagnosticsMicTestResult | null>(null);
  const [studio, setStudio] = useState<StudioColabStatus | null>(null);
  const [hf, setHf] = useState(false);
  const [engines, setEngines] = useState<Pick<PreflightEngineItem, "id" | "label" | "available">[]>([]);
  const [pluginCount, setPluginCount] = useState<number | null>(null);
  const [notice, setNotice] = useState("");
  const [download, setDownload] = useState("");
  const [busy, setBusy] = useState(false);
  const [sshReachable, setSshReachable] = useState<boolean>();
  const [kaggleReady, setKaggleReady] = useState<boolean>();

  const refreshAll = useCallback(async () => {
    if (!ready) return;
    setConfirmFix(false); setFixAcknowledged(false);
    setLoading(true);
    setNotice("");
    try {
      const [statusResult, doctorResult, pluginResult, check, cloud, auth, catalog, mcpResult] = await Promise.all([
        desktopIpc.diagnosticStatus(),
        desktopIpc.diagnosticDoctor(),
        desktopIpc.listPlugins().catch(() => null),
        desktopIpc.diagnosticsPreflight().catch(() => null),
        desktopIpc.studioColabStatus().catch(() => null),
        desktopIpc.studioHfStatus(false).catch(() => null),
        desktopIpc.researchAgentEngines().catch(() => null),
        desktopIpc.mcpSetupStatus().catch(() => null),
      ]);
      setPreflight(check);
      setMcpSetup(mcpResult);
      setMic(null);
      setStudio(cloud);
      setSshReachable(undefined);
      setKaggleReady(undefined);
      setHf(Boolean(auth?.authenticated));
      setPluginCount(pluginResult?.plugins?.length ?? null);
      const cli = catalog?.engines?.filter(item => item.kind !== "local_ai");
      setEngines(cli?.length ? cli : check?.engines ?? []);
      setStatus(statusResult); setDoctor(doctorResult);
      setRecentCapabilityFailure(pluginResult?.recent_capability_failure ?? null);
      setRecentPluginFailure(pluginResult?.recent_plugin_failure ?? null);
      setError(null);
    } catch (reason) { setError(safeError(reason, t)); }
    finally { setLoading(false); }
  }, [ready, t]);
  async function perform(action: () => Promise<string>) {
    setBusy(true);
    setError(null);
    setNotice("");
    setDownload("");
    try { setNotice(await action()); }
    catch (reason) { setError(safeError(reason, t)); }
    finally { setBusy(false); }
  }

  async function saveSetup(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const data = new FormData(form);
    const field = (name: string) => String(data.get(name) ?? "").trim();
    const secret = openSetup === "ssh" ? String(data.get("secret") ?? "") : field("secret");
    if (!secret.trim()) { setError(t("diagnostics.errorInput")); return; }
    (form.elements.namedItem("secret") as HTMLInputElement | HTMLTextAreaElement).value = "";
    await perform(async () => {
      if (openSetup === "ssh") {
        const hostname = field("host"), username = field("user"), remoteWorkDir = field("path");
        if (!hostname || !username || !remoteWorkDir) return t("diagnostics.errorInput");
        await desktopIpc.secretsSet("ssh_key:default", secret);
        setStudio(await desktopIpc.studioSshConfigure({
          hostId: "default", hostname, username, remoteWorkDir, port: Number(field("port")), setAsDefaultMode: false,
        }));
        setSshReachable(false);
        const probe = await desktopIpc.studioSshProbe("default");
        setSshReachable(probe.reachable);
        return probe.reachable ? "SSH · Connected" : "SSH · Unreachable";
      }
      if (openSetup === "cloud") {
        const username = field("user");
        if (!username) return t("diagnostics.errorInput");
        await desktopIpc.secretsSet("kaggle_credentials", secret);
        setStudio(await desktopIpc.studioKaggleConfigure({ username, setAsDefaultMode: false }));
        setKaggleReady(false);
        const probe = await desktopIpc.studioKaggleProbe();
        setKaggleReady(probe.ready);
        return probe.ready ? "Kaggle · Ready" : "Kaggle · Unavailable";
      }
      await desktopIpc.studioHfAuth("set", secret);
      const auth = await desktopIpc.studioHfStatus(true);
      setHf(auth.authenticated && auth.verified);
      return auth.verified ? "HF · Verified" : "HF · Not verified";
    });
  }

  useEffect(() => { void refreshAll(); }, [refreshAll]);
  useEffect(() => {
    if (!ready) return;
    return subscribeRefreshScopes(["diagnostics", "workspace"], () => {
      void refreshAll();
    });
  }, [ready, refreshAll]);

  const runDoctor = useCallback(async () => {
    setLoading(true); setError(null); setConfirmFix(false); setFixAcknowledged(false);
    try { setDoctor(await desktopIpc.diagnosticDoctor()); setFixResults(null); }
    catch (reason) { setError(safeError(reason, t)); }
    finally { setLoading(false); }
  }, [t]);

  async function verifyTarget(event: React.FormEvent) {
    event.preventDefault();
    if (!identifier.trim()) { setError(t("diagnostics.errorInput")); return; }
    setLoading(true); setError(null);
    try { setVerify(await desktopIpc.diagnosticVerify(verifyKind, identifier.trim())); }
    catch (reason) { setError(safeError(reason, t)); }
    finally { setLoading(false); }
  }

  async function applySafeFix() {
    if (!ready || loading || !doctor?.safeFixAvailable || !confirmFix || !fixAcknowledged) return;
    setLoading(true); setError(null); setConfirmFix(false); setFixAcknowledged(false);
    try {
      const result = await desktopIpc.diagnosticFixSafe(doctor.safeFixCandidateCount);
      setFixResults(result); setDoctor(await desktopIpc.diagnosticDoctor()); setStatus(await desktopIpc.diagnosticStatus());
      appendOutput({ level: "info", source: "diagnostics", message: `Safe fix applied (${result.appliedCount} applied)` });
    } catch (reason) { setError(safeError(reason, t)); }
    finally { setLoading(false); }
  }

  if (!ready) return <section className="d5-panel" aria-label={t("diagnostics.notReadyTitle")}>
    <Empty>{t("diagnostics.notReady")}</Empty>
    <a href="#/home">{t("diagnostics.openOverview")}</a>
    {backend.diagnostic && <details className="d5-technical-details"><summary>{t("diagnostics.technicalDetails")}</summary><dl><dt>{t("diagnostics.id")}</dt><dd><code>{backend.diagnostic.code}</code></dd><dt>{t("diagnostics.safeSummary")}</dt><dd>{backend.diagnostic.summary}</dd></dl></details>}
  </section>;
  const reports = doctor?.reports ?? [];
  const capabilities = capabilitySummaries(status, doctor, ready, t);
  const micStatus = mic?.status ?? preflight?.mic_status ?? "unknown";
  const micReady = micStatus === "authorized" && (mic?.input_available ?? preflight?.mic_input_available);
  const services = [
    { id: "cloud", label: "Cloud GPU", ok: studio?.connected || (kaggleReady ?? (studio?.kaggle?.configured && studio.kaggle.has_credentials)) },
    { id: "ssh", label: "SSH Remote GPU", ok: sshReachable ?? (studio?.ssh?.configured && studio.ssh.has_key) },
    { id: "hf", label: "HF Token", ok: hf },
  ] as const;
  const checks = [
    { label: "Python Core", ok: preflight?.python_core_ok },
    { label: "PTY/WebGL", ok: preflight?.pty_available },
    { label: "OS Sandbox", ok: preflight?.sandbox_offline, detail: preflight?.sandbox_offline ? "offline" : undefined },
    { label: "MCP", ok: preflight?.mcp_tools_count === 15, detail: preflight && preflight.mcp_tools_count + " tools" },
    { label: "Micro/Voice STT", ok: micReady, detail: micStatus, microphone: true },
  ];
  const items = [...checks, ...services];
  const count = items.filter(item => item.ok).length;
  const percent = Math.round(100 * count / items.length);
  const disabled = loading || busy;
  const host = studio?.ssh_host?.host_id === "default" ? studio.ssh_host : undefined;
  return <section className="d5-page" aria-label={t("diagnostics.notReadyTitle")}>
    <div className="d5-panel">
      <div className="d5-toolbar">
        <h2>Setup · Thiết lập &amp; Kiểm tra môi trường</h2>
        <button className="primary-action" disabled={disabled} onClick={() => void refreshAll()}>Run full Doctor</button>
        <button className="secondary-action" disabled={disabled} onClick={() => void perform(async () => {
          await navigator.clipboard.writeText(preflight?.redacted_report_json || JSON.stringify({
            core_ok: status?.ok ?? null, optional_checks: reports.length, plugins: pluginCount,
          }, null, 2));
          return "Redacted report copied";
        })}>Export redacted report</button>
      </div>
      <section className="d5-system-summary" aria-label={t("diagnostics.systemStatus")}>
        <h3>[ TIẾN ĐỘ SẴN SÀNG TRƯỚC KHI DÙNG APP ]</h3>
        <div className="d5-readiness-bar">
          <div className="d5-readiness-head" aria-live="polite">
            <span>{count} / {items.length} {t("diagnostics.ready")} · {percent}%</span>
            {preflight?.system_ram_gb != null && <span>RAM · {preflight.system_ram_gb} GB</span>}
          </div>
          <div className="d5-readiness-track" role="progressbar" aria-label={t("diagnostics.ready")} aria-valuenow={percent}>
            <div className="d5-readiness-fill" style={{ width: percent + "%" }} />
          </div>
        </div>
        <div className="d5-cap-grid">
          {[false, true].map(ok => <div className="d5-capability-group" key={String(ok)}>
            <h3>{ok ? "SẴN SÀNG" : "CẦN CHÚ Ý"} ({ok ? count : items.length - count})</h3>
            {services.filter(item => Boolean(item.ok) === ok).map(item =>
              <article className="d5-capability-card" key={item.id}>
                <strong>{item.label}</strong>
                <button className="secondary-action" disabled={disabled} aria-expanded={openSetup === item.id}
                  aria-label={(ok ? "Quản lý " : "Thiết lập ") + item.label}
                  onClick={() => { setNotice(""); setOpenSetup(openSetup === item.id ? null : item.id); }}>
                  {ok ? "Quản lý" : "Thiết lập"}
                </button>
              </article>)}
            {checks.filter(item => Boolean(item.ok) === ok).map(item =>
              <article className="d5-capability-card" key={item.label}>
                <strong>{item.label}</strong> {item.detail ?? (item.ok == null ? "—" : ok ? "✓" : "×")}
                {item.microphone && <>
                  <button className="secondary-action" disabled={disabled} onClick={() => void perform(async () => {
                    const result = await desktopIpc.diagnosticsMicTest();
                    setMic(result);
                    return result.message;
                  })}>Test Micro</button>
                </>}
              </article>)}
            {ok && <button className="secondary-action" disabled={disabled} onClick={() => void refreshAll()}>Kiểm tra lại</button>}
          </div>)}
          <div className="d5-capability-group">
            <h3>TÙY CHỌN</h3>
            <p>Plugins · {pluginCount ?? "—"}</p>
            <div className="d5-actions"><button type="button" className="primary-action" onClick={() => void runDoctor()} disabled={disabled}>{loading ? t("diagnostics.checking") : t("diagnostics.checkOptional")}</button><p>{t("diagnostics.featureChecks")}</p></div>
            {doctor && doctor.safeFixCandidateCount > 0 && <section className="d5-safe-fix">
              <p>{doctor.safeFixCandidateCount <= doctor.safeFixLimit ? t("diagnostics.repairCandidates", { count: doctor.safeFixCandidateCount }) : t("diagnostics.tooManyCandidates", { count: doctor.safeFixLimit })}</p>
              {doctor.safeFixAvailable && !confirmFix && <button type="button" className="secondary-action" onClick={() => setConfirmFix(true)} disabled={disabled}>{t("diagnostics.fixReview")}</button>}
              {confirmFix && <div role="alertdialog" aria-label={t("diagnostics.confirmFix")}><p>{t("diagnostics.confirmFixText")}</p><label><input type="checkbox" checked={fixAcknowledged} onChange={(event) => setFixAcknowledged(event.target.checked)} /> {t("diagnostics.acknowledgeFix")}</label><button type="button" className="danger-button" onClick={() => void applySafeFix()} disabled={!fixAcknowledged || disabled}>{t("diagnostics.fixNow")}</button><button type="button" className="secondary-action" onClick={() => { setConfirmFix(false); setFixAcknowledged(false); }}>{t("diagnostics.cancel")}</button></div>}
            </section>}
            {fixResults && <p className="d5-success" role="status">{t("diagnostics.fixComplete", { count: fixResults.appliedCount })}</p>}
          </div>
        </div>
      </section>
      {openSetup && <section className="d5-panel d5-setup-drawer" key={openSetup}>
        <div className="d5-setup-head">
          <h3>{services.find(item => item.id === openSetup)?.label}</h3>
          <button className="secondary-action" onClick={() => setOpenSetup(null)}>Đóng</button>
        </div>
        {openSetup === "cloud" && <div className="d5-actions">
          <button className="secondary-action" disabled={disabled} onClick={() => void perform(async () => {
            if (studio?.connected) {
              if (!window.confirm("Disconnect Colab?")) return "";
              await desktopIpc.studioColabDisconnect(false);
            } else if (!await desktopIpc.studioColabLogin(studio?.client_id ?? "", !studio?.client_id)) return "";
            const next = await desktopIpc.studioColabStatus();
            setStudio(next);
            return next.connected ? "Colab · Connected" : "Colab · Disconnected";
          })}>{studio?.connected ? "Disconnect Colab" : "Connect Colab"}</button>
        </div>}
        <form className="d5-setup-grid" autoComplete="off" onSubmit={saveSetup}>
          {openSetup === "cloud" && <>
            <label>Kaggle username<input required name="user" defaultValue={studio?.kaggle?.username} /></label>
            <label>Kaggle credentials<input required name="secret" type="password" /></label>
          </>}
          {openSetup === "ssh" && <>
            <label>Host<input required name="host" defaultValue={host?.hostname} /></label>
            <label>Port<input required name="port" type="number" min="1" max="65535" defaultValue={host?.port ?? 22} /></label>
            <label>User<input required name="user" defaultValue={host?.username} /></label>
            <label>Remote path<input required name="path" defaultValue={host?.remote_work_dir} /></label>
            <label>Private Key<textarea required name="secret" spellCheck={false} autoCapitalize="off" /></label>
          </>}
          {openSetup === "hf" && <label>HF Token<input required name="secret" type="password" /></label>}
          <button className="primary-action" disabled={disabled} type="submit">
            {openSetup === "cloud" ? "Configure Kaggle" : openSetup === "ssh" ? "Save & probe SSH" : "Verify HF Token"}
          </button>
        </form>
      </section>}
      {notice && <p className="d5-notice" aria-live="polite">{notice}</p>}
      {download && <a href={download} target="_blank" rel="noopener noreferrer">Download Antigravity CLI</a>}
      <section className="d5-cli-section" data-testid="mcp-autoconnect-section">
        <div className="d5-toolbar">
          <div>
            <h3>{vi ? "[ KẾT NỐI AI TỰ ĐỘNG · MCP ]" : "[ AUTO-CONNECT AI · MCP ]"}</h3>
          </div>
          <button
            type="button"
            className="primary-action"
            data-testid="mcp-install-all-btn"
            disabled={disabled || !mcpSetup}
            onClick={() => void perform(async () => {
              const report = await desktopIpc.mcpSetupInstall("all");
              setMcpSetup(report.status);
              const installed = report.results.filter(item => item.status === "installed").length;
              const errors = report.results.filter(item => item.status === "error");
              if (errors.length > 0) {
                return (vi ? "Có lỗi khi ghi cấu hình: " : "Config errors: ") + errors.map(e => `${e.label} (${e.message})`).join(", ");
              }
              return vi
                ? (installed > 0 ? `Đã kết nối ${installed} AI client (kèm tự mở app).` : "Các AI client đã phát hiện đều đã kết nối.")
                : (installed > 0 ? `Connected ${installed} detected AI client(s) with auto-launch.` : "All detected AI clients are already connected.");
            })}
          >
            {vi ? "Tự động kết nối tất cả AI đã cài" : "Auto-connect all detected AI"}
          </button>
        </div>
        <div className="d5-cli-quick-row">
          {(mcpSetup?.clients ?? []).map(client => {
            const fullyReady = client.configured && client.paper2execConfigured && client.autoLaunch;
            const partial = (client.configured || client.paper2execConfigured) && !fullyReady;
            const badge = fullyReady
              ? (vi ? "Đã đăng ký · tự mở app" : "Registered · auto-launch")
              : partial
                ? (vi ? "Cần cập nhật" : "Needs update")
                : client.detected
                  ? (vi ? "Đã phát hiện" : "Detected")
                  : (vi ? "Chưa cài" : "Not detected");
            return (
              <article key={client.id} className="d5-cli-item" data-testid={`mcp-client-${client.id}`} title={client.configDisplayPath}>
                <div>
                  <strong>{client.label}</strong>
                </div>
                <span className={fullyReady ? "d5-capability-state ready" : "d5-capability-state pending"}>{badge}</span>
                <button
                  type="button"
                  className="secondary-action"
                  data-testid={`mcp-install-${client.id}`}
                  disabled={disabled}
                  onClick={() => void perform(async () => {
                    const report = await desktopIpc.mcpSetupInstall(client.id);
                    setMcpSetup(report.status);
                    const item = report.results[0];
                    if (!item) return "";
                    if (item.status === "error") throw new Error(item.message);
                    if (item.status === "already_configured") {
                      return vi ? `${client.label}: đã kết nối sẵn.` : `${client.label}: already configured.`;
                    }
                    return vi
                      ? `${client.label}: đã kết nối${item.backupCreated ? " (đã sao lưu)" : ""}.`
                      : `${client.label}: connected${item.backupCreated ? " (backup saved)" : ""}.`;
                  })}
                >
                  {fullyReady ? (vi ? "Cập nhật" : "Refresh") : (vi ? "Kết nối" : "Connect")}
                </button>
              </article>
            );
          })}
          {!mcpSetup && <p>{vi ? "Đang tải trạng thái kết nối MCP…" : "MCP auto-connect status unavailable."}</p>}
        </div>
        {mcpSetup && (
          <details className="d5-technical-details" data-testid="mcp-manual-fallback">
            <summary>{vi ? "Cấu hình thủ công (JSON)" : "Manual config (JSON)"}</summary>
            <div className="d5-actions">
              <button
                type="button"
                className="secondary-action"
                onClick={() => void perform(async () => {
                  await navigator.clipboard.writeText(mcpSetup.manualSnippetDefault);
                  setMcpCopied("default");
                  window.setTimeout(() => setMcpCopied(""), 1800);
                  return vi ? "Đã sao chép JSON MCP mặc định." : "Copied default MCP JSON.";
                })}
              >
                {mcpCopied === "default" ? (vi ? "Đã chép (dataforge)" : "Copied (dataforge)") : (vi ? "Sao chép dataforge" : "Copy dataforge")}
              </button>
              <button
                type="button"
                className="secondary-action"
                onClick={() => void perform(async () => {
                  await navigator.clipboard.writeText(mcpSetup.manualSnippetPaper2exec);
                  setMcpCopied("paper2exec");
                  window.setTimeout(() => setMcpCopied(""), 1800);
                  return vi ? "Đã sao chép JSON MCP Paper2Exec." : "Copied Paper2Exec MCP JSON.";
                })}
              >
                {mcpCopied === "paper2exec" ? (vi ? "Đã chép (paper2exec)" : "Copied (paper2exec)") : (vi ? "Sao chép paper2exec" : "Copy paper2exec")}
              </button>
            </div>
            <pre>{mcpSetup.manualSnippetDefault}</pre>
            <pre>{mcpSetup.manualSnippetPaper2exec}</pre>
          </details>
        )}
      </section>
      <section className="d5-cli-section">
        <h3>[ AGENT CLI · CÀI NHANH ]</h3>
        <div className="d5-cli-quick-row">
          {engines.map(engine => <article key={engine.id} className="d5-cli-item">
            <strong>{engine.id === "claude" ? "Claude Code" : engine.label}</strong>
            <span className={engine.available ? "d5-capability-state ready" : "d5-capability-state pending"}>
              {engine.available ? "Đã cài" : "Chưa cài"}
            </span>
            {!engine.available && <button className="secondary-action" disabled={disabled}
              aria-label={"Cài nhanh " + engine.label} onClick={() => void perform(async () => {
                const result = await desktopIpc.researchAgentInstall(crypto.randomUUID(), engine.id);
                if (result.started) return "Đã bắt đầu cài đặt. Chọn Kiểm tra lại khi hoàn tất.";
                if (engine.id === "agy" && result.open_url?.startsWith("https://")) setDownload(result.open_url);
                return "Chưa cài đặt";
              })}>Cài nhanh</button>}
          </article>)}
          {!engines.length && <p>{t("diagnostics.statusUnavailable")}</p>}
        </div>
      </section>
      <div className="d5-capabilities">
        {capabilities.map(item => <CapabilityCard key={item.name} capability={item} t={t} />)}
      </div>
      {recentCapabilityFailure && <section className="d5-capability-install-failure" role="status">
        <strong>{t("diagnostics.recentCapabilityFailure")}</strong>
        <p>{t(recentCapabilityFailure.capability === "documents" ? "plugins.documents" : "plugins.asr")} — {t("plugins.installFailed", { code: recentCapabilityFailure.error_code || "DF910" })}</p>
        {recentCapabilityFailure.technical_detail && <details>
          <summary>{t("diagnostics.technicalDetails")}</summary>
          <pre>{recentCapabilityFailure.technical_detail}</pre>
        </details>}
      </section>}
      {recentPluginFailure && <section className="d5-capability-install-failure" role="status">
        <strong>{t("diagnostics.recentPluginFailure")}</strong>
        <p><code>{recentPluginFailure.diagnostic_code}</code> · {recentPluginFailure.phase}</p>
      </section>}
      {error && <p className="d5-error" role="alert">{error}</p>}
      <details className="d5-technical-details"><summary>{t("diagnostics.technicalDetails")}</summary>
        {status && <Report report={status} t={t} />}
        {reports.map((report) => <Report key={report.command} report={report} t={t} />)}
        {doctor && <pre>{JSON.stringify(doctor.capabilities, null, 2)}</pre>}
      </details>
    </div>
    <details className="d5-advanced"><summary>{t("diagnostics.advanced")}</summary>
      <div className="d5-panel"><h2>{t("diagnostics.verifyObject")}</h2>
        <form className="d5-verify-form" onSubmit={(event) => void verifyTarget(event)}>
          <label htmlFor="d5-verify-kind">{t("diagnostics.objectType")}</label><select id="d5-verify-kind" value={verifyKind} onChange={(event) => setVerifyKind(event.target.value as "run" | "artifact")}><option value="artifact">{t("diagnostics.artifact")}</option><option value="run">{t("diagnostics.run")}</option></select>
          <label htmlFor="d5-verify-id">{t("diagnostics.exactId")}</label><input id="d5-verify-id" value={identifier} maxLength={256} onChange={(event) => setIdentifier(event.target.value)} />
          <button type="submit" className="secondary-action" disabled={loading}>{t("diagnostics.verify")}</button>
        </form>
        {verify && <Report report={verify} t={t} />}
      </div>
    </details>
  </section>;
}
