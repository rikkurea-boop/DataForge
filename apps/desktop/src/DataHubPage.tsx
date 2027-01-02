import { Suspense, lazy, memo, useCallback, useRef } from "react";
import type { KeyboardEvent, MouseEvent } from "react";
import { InfoPopover } from "./ContextHelp";
import type {
  JobDetail,
  ProfileCapability,
  SelectedFile,
  SourceIngestResult,
  StudioSftImportResult,
  UrlInspection,
  WorkspaceResult,
} from "./desktopIpc";
import { useI18n } from "./i18n";
import type { TranslationKey } from "./i18n";
import { workspaceStateLabel } from "./shell/ShellShared";

const DatasetsPage = lazy(() =>
  import("./DatasetReviewPages").then((m) => ({ default: memo(m.DatasetsPage) })),
);

export type DataHubTab = "import" | "datasets";
export type DatasetSubMode = "datasets" | "review";

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function profileLabel(
  profile: ProfileCapability["id"],
  t: (key: TranslationKey) => string,
): string {
  return t(
    ({
      text: "profile.text",
      subtitle: "profile.subtitle",
      document: "profile.document",
      media: "profile.media",
    } as const)[profile],
  );
}

function urlClassLabel(
  urlClass: string,
  t: (key: TranslationKey) => string,
): string {
  return urlClass === "DIRECT_FILE"
    ? t("import.urlClass.direct")
    : t("import.urlClass.web");
}

function computeJobProgress(job: JobDetail): {
  percent: number;
  doneTasks: number;
  totalTasks: number;
  tone: "running" | "complete" | "failed" | "cancelled";
} {
  const totalTasks = Math.max(1, job.expectedTaskCount || 1);
  const doneKeys = ["COMPLETE", "SUCCEEDED", "COMPLETED"];
  const doneTasks = doneKeys.reduce(
    (sum, key) => sum + (Number(job.counts?.[key] ?? 0) || 0),
    0,
  );
  if (doneKeys.includes(job.state)) {
    return { percent: 100, doneTasks: totalTasks, totalTasks, tone: "complete" };
  }
  if (job.state === "FAILED" || job.state === "PARTIAL") {
    const pct = Math.min(100, Math.round((doneTasks / totalTasks) * 100));
    return { percent: Math.max(8, pct), doneTasks, totalTasks, tone: "failed" };
  }
  if (job.state === "CANCELLED" || job.state === "CANCELLING") {
    const pct = Math.min(100, Math.round((doneTasks / totalTasks) * 100));
    return { percent: pct, doneTasks, totalTasks, tone: "cancelled" };
  }
  const rawPct = Math.round((doneTasks / totalTasks) * 100);
  return {
    percent: rawPct > 0 ? Math.min(98, rawPct) : 22,
    doneTasks,
    totalTasks,
    tone: "running",
  };
}

export function DataHubPage({
  activeTab,
  onSelectTab,
  datasetMode,
  onChangeDatasetMode,
  initialSearchQuery,
  initialExportOpen,
  ready,
  workspace,
  isDraggingFile,
  selectedFile,
  profiles,
  selectedProfile,
  sourceResult,
  sftImportResult,
  urlDraft,
  urlInspection,
  urlProfiles,
  selectedUrlProfile,
  jobs,
  busy,
  onChooseWorkspace,
  onInitializeWorkspace,
  onChooseSource,
  onImportSftPairs,
  onSelectProfile,
  onImportAndStart,
  onUrlChange,
  onInspectUrl,
  onSelectUrlProfile,
  onImportUrlAndStart,
  onRefreshJobs,
  onChangeJob,
}: {
  activeTab: DataHubTab;
  onSelectTab: (tab: DataHubTab) => void;
  datasetMode: DatasetSubMode;
  onChangeDatasetMode: (mode: DatasetSubMode) => void;
  initialSearchQuery: string;
  initialExportOpen: boolean;
  ready: boolean;
  workspace: WorkspaceResult;
  isDraggingFile: boolean;
  selectedFile: SelectedFile | null;
  profiles: ProfileCapability[];
  selectedProfile: string;
  sourceResult: SourceIngestResult | null;
  sftImportResult: StudioSftImportResult | null;
  urlDraft: string;
  urlInspection: UrlInspection | null;
  urlProfiles: ProfileCapability[];
  selectedUrlProfile: string;
  jobs: JobDetail[];
  busy: boolean;
  onChooseWorkspace: () => void;
  onInitializeWorkspace: () => void;
  onChooseSource: () => void;
  onImportSftPairs: () => void;
  onSelectProfile: (profile: string) => void;
  onImportAndStart: () => void;
  onUrlChange: (value: string) => void;
  onInspectUrl: () => void;
  onSelectUrlProfile: (profile: string) => void;
  onImportUrlAndStart: () => void;
  onRefreshJobs: () => void;
  onChangeJob: (jobId: string, operation: "cancel" | "resume" | "retry") => void;
}) {
  const { t, language } = useI18n();
  const onChangeDatasetModeRef = useRef(onChangeDatasetMode);
  onChangeDatasetModeRef.current = onChangeDatasetMode;
  const handleModeChange = useCallback(
    (nextMode: DatasetSubMode) => onChangeDatasetModeRef.current(nextMode),
    [],
  );
  const runningJobCount = jobs.filter(
    (job) => job.state === "RUNNING" || job.state === "QUEUED",
  ).length;
  const vi = language === "vi";
  const workspaceReady = workspace.state === "valid";

  const statusLabels: Record<string, TranslationKey> = {
    QUEUED: "jobs.queued",
    RUNNING: "jobs.running",
    CANCELLING: "jobs.stopping",
    CANCELLED: "jobs.cancelled",
    FAILED: "jobs.failed",
    COMPLETE: "jobs.completed",
    SUCCEEDED: "jobs.completed",
    COMPLETED: "jobs.completed",
    PARTIAL: "jobs.attention",
  };

  const stopBubble = (event: MouseEvent | KeyboardEvent) => {
    event.stopPropagation();
  };

  return (
    <div className="data-hub-shell">
      <div className="data-hub-tabs" role="tablist" aria-label={t("nav.dataHub")}>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "import"}
          className={`data-hub-tab${activeTab === "import" ? " is-active" : ""}`}
          onClick={() => onSelectTab("import")}
        >
          <span>{t("data.tabImport")}</span>
          {runningJobCount > 0 && (
            <span className="data-hub-tab-badge">{runningJobCount}</span>
          )}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "datasets"}
          className={`data-hub-tab${activeTab === "datasets" ? " is-active" : ""}`}
          onClick={() => onSelectTab("datasets")}
        >
          <span>{t("data.tabDatasets")}</span>
        </button>
      </div>

      {activeTab === "datasets" ? (
        <Suspense fallback={<div className="pane-loading" role="status" aria-live="polite">{t("resilience.loadingView")}</div>}>
          <DatasetsPage
            ready={ready}
            mode={datasetMode}
            onChangeMode={handleModeChange}
            initialSearchQuery={initialSearchQuery}
            initialExportOpen={initialExportOpen}
          />
        </Suspense>
      ) : (
        <section className="import-hub-surface data-tui-grid" aria-label={t("data.tabImport")}
          style={{ display: "grid", maxWidth: "none", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 420px), 1fr))", alignItems: "start" }}>
          <div className="studio-stack data-tui-main" style={{ minWidth: 0 }}>
            <h2 className="data-tui-legend">{vi ? "Nạp dữ liệu đa định dạng" : "Multi-format import"}</h2>
            <div className="data-format-chips">
              {["TXT", "MD", "PDF", "DOCX", "PPTX", "SRT", "VTT", "JSONL", "CSV", "TSV"].map(ext =>
                <code className="d5-badge" key={ext}>{ext}</code>)}
            </div>
            {workspace.state === "missing" && (
              <div className="import-missing-bar">
                <span>{t("import.folderMissing")}</span>
                <button
                  className="primary-action"
                  type="button"
                  onClick={onInitializeWorkspace}
                  disabled={busy}
                >
                  {t("import.createInFolder")}
                </button>
              </div>
            )}

            <button
              type="button"
              className={`import-open-dropzone${isDraggingFile ? " is-drag-over" : ""}${selectedFile ? " has-file" : ""}`}
              data-testid="import-open-dropzone"
              disabled={busy}
              onClick={workspaceReady ? onChooseSource : onChooseWorkspace}
            >
              <strong>{selectedFile ? selectedFile.displayName : t("import.openDropTitle")}</strong>
              <span>
                {selectedFile
                  ? `${formatBytes(selectedFile.sizeBytes)} · ${selectedFile.suffix}`
                  : workspaceReady
                    ? t("import.openDropSub")
                    : t("data.openWorkspaceTooltip")}
              </span>
            </button>

            {workspaceReady && selectedFile && (
              <div className="import-selected-actions">
                {profiles.length === 0 ? (
                  <p className="muted-copy">{t("import.noOptions")}</p>
                ) : (
                  <div className="profile-options">
                    {profiles.map((profile) => (
                      <label
                        className={`profile-option${profile.available ? "" : " unavailable"}`}
                        key={profile.id}
                      >
                        <input
                          type="radio"
                          name="profile"
                          value={profile.id}
                          checked={selectedProfile === profile.id}
                          disabled={!profile.available || busy}
                          onChange={() => onSelectProfile(profile.id)}
                        />
                        <span>
                          <strong>{profileLabel(profile.id, t)}</strong>
                          <small>
                            {profile.available
                              ? t("import.ready")
                              : profile.reason === "optional_runtime_unavailable"
                                ? t("import.optionalNotInstalled")
                                : t("import.notConfigured")}
                          </small>
                        </span>
                      </label>
                    ))}
                  </div>
                )}
                <div className="d5-actions">
                  <button
                    className="primary-action"
                    type="button"
                    onClick={onImportAndStart}
                    disabled={busy || !selectedProfile}
                  >
                    {busy ? t("import.sending") : t("import.start")}
                  </button>
                </div>
                {sourceResult && (
                  <div className="source-result" role="status">
                    <strong>{t("import.sourcePrepared")}</strong>
                    <span>
                      {sourceResult.reused
                        ? t("import.verifiedReused")
                        : t("import.addedToWorkspace")}
                    </span>
                  </div>
                )}
              </div>
            )}

            <div className="import-sft-wrap">
              <div
                role="button"
                tabIndex={0}
                aria-disabled={busy || undefined}
                data-testid="sft-quick-dropzone"
                className={`import-sft-bar${isDraggingFile ? " is-drag-over" : ""}${busy ? " is-disabled" : ""}`}
                onClick={() => {
                  if (busy) return;
                  if (workspaceReady) onImportSftPairs();
                  else onChooseWorkspace();
                }}
                onKeyDown={(event) => {
                  if (busy) return;
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    if (workspaceReady) onImportSftPairs();
                    else onChooseWorkspace();
                  }
                }}
              >
                <span className="import-sft-label">{t("import.sftCompactLabel")}</span>
                <small className="import-sft-exts">.jsonl, .csv, .tsv</small>
                <span className="import-popover-anchor" onClick={stopBubble} onKeyDown={stopBubble}>
                  <InfoPopover label={t("studio.infoPopoverLabel")} text={t("import.sftBody")} />
                </span>
              </div>
            </div>

            {workspaceReady && sftImportResult && (
              <div className="source-result" role="status">
                <strong>{t("import.sftReady")}: {sftImportResult.display_name}</strong>
                <span>
                  {t("import.sftSummary", {
                    accepted: sftImportResult.accepted_count,
                    format: sftImportResult.source_format.toUpperCase(),
                  })}
                </span>
                {(sftImportResult.qa_warnings?.length ?? 0) > 0 && (
                  <div className="sft-qa-warnings">
                    <strong>{t("import.sftQaTitle")}</strong>
                    <ul>
                      {sftImportResult.qa_warnings!.map((warn) => (
                        <li key={warn.code} className={warn.severity === "warning" ? "qa-warn" : "qa-info"}>
                          <code>{warn.code}</code>: {warn.message}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
                <div className="welcome-actions-row">
                  <a
                    className="primary-action"
                    href={`#/studio?dataset=${encodeURIComponent(sftImportResult.manifest_artifact_id)}`}
                  >
                    {t("import.sftGoToStudio")}
                  </a>
                </div>
              </div>
            )}

            <div className="import-url-compact" data-testid="url-import-compact">
              <span className="import-other-label">{t("import.otherOptions")}</span>
              <div className="import-url-row">
                <label className="import-url-inline-label" htmlFor="source-url">
                  {t("import.urlInlineLabel")}
                </label>
                <input
                  id="source-url"
                  type="url"
                  autoComplete="url"
                  placeholder="https://example.com/file.txt"
                  value={urlDraft}
                  onChange={(event) => onUrlChange(event.currentTarget.value)}
                  disabled={busy || !workspaceReady}
                />
                <button
                  className="secondary-action"
                  type="button"
                  onClick={onInspectUrl}
                  disabled={busy || !workspaceReady || !urlDraft.trim()}
                >
                  {busy ? t("import.checkingUrl") : t("import.analyzeUrl")}
                </button>
                <InfoPopover label={t("studio.infoPopoverLabel")} text={t("import.urlHelp")} />
              </div>
              {workspaceReady && urlInspection && (
                <div className="url-inspection" role="status">
                  <strong>{t("import.urlReady", { kind: urlClassLabel(urlInspection.urlClass, t) })}</strong>
                  <code>{urlInspection.canonicalUrl}</code>
                  {urlProfiles.length === 0 ? (
                    <p>{t("import.noOptions")}</p>
                  ) : (
                    <div className="profile-options">
                      {urlProfiles.map((profile) => (
                        <label
                          className={`profile-option${profile.available ? "" : " unavailable"}`}
                          key={profile.id}
                        >
                          <input
                            type="radio"
                            name="url-profile"
                            value={profile.id}
                            checked={selectedUrlProfile === profile.id}
                            disabled={!profile.available || busy}
                            onChange={() => onSelectUrlProfile(profile.id)}
                          />
                          <span>
                            <strong>{profileLabel(profile.id, t)}</strong>
                            <small>
                              {profile.available
                                ? t("import.ready")
                                : profile.reason === "optional_runtime_unavailable"
                                  ? t("import.optionalNotInstalled")
                                  : t("import.notConfigured")}
                            </small>
                          </span>
                        </label>
                      ))}
                    </div>
                  )}
                  {urlProfiles.some((profile) => profile.available) && (
                    <button
                      className="primary-action"
                      type="button"
                      onClick={onImportUrlAndStart}
                      disabled={busy || !selectedUrlProfile}
                    >
                      {busy ? t("import.sending") : t("import.importUrl")}
                    </button>
                  )}
                </div>
              )}
            </div>

            <section className="import-jobs-panel" data-testid="import-jobs-progress" aria-labelledby="import-progress-title">
              <div className="import-jobs-header">
                <h2 id="import-progress-title">{t("import.progressTitle")}</h2>
                <button
                  type="button"
                  className="resource-reprobe-btn"
                  title={t("jobs.refresh")}
                  aria-label={t("jobs.refresh")}
                  disabled={busy || !workspaceReady}
                  onClick={onRefreshJobs}
                >
                  ↻
                </button>
              </div>
              {!workspaceReady ? (
                <p className="muted-copy">{t("data.openWorkspaceTooltip")}</p>
              ) : jobs.length === 0 ? (
                <p className="muted-copy">{t("jobs.none")}</p>
              ) : (
                <div className="job-progress-list">
                  {jobs.map((job) => {
                    const prog = computeJobProgress(job);
                    const isComplete = prog.tone === "complete";
                    return (
                      <article className="job-progress-card" key={job.jobId}>
                        <div className="job-progress-meta data-tui-metrics" style={{ fontFamily: "var(--font-mono)", fontVariantNumeric: "tabular-nums" }}>
                          <span className={`job-state state-${job.state.toLowerCase()}`}>
                            {t(statusLabels[job.state] ?? "jobs.statusUnavailable")}
                          </span>
                          <span className="job-progress-steps">
                            {t(job.expectedTaskCount === 1 ? "jobs.oneStep" : "jobs.manySteps", {
                              count: job.expectedTaskCount,
                            })}
                          </span>
                          <span className="job-progress-time">
                            {job.updatedAt
                              ? new Date(job.updatedAt).toLocaleString(language === "vi" ? "vi-VN" : "en-US")
                              : ""}
                          </span>
                        </div>
                        <div className="job-progress-row">
                          <div
                            className="job-progress-track"
                            role="progressbar"
                            aria-valuenow={prog.percent}
                            aria-valuemin={0}
                            aria-valuemax={100}
                          >
                            <div
                              className={`job-progress-fill is-${prog.tone}`}
                              style={{ width: `${prog.percent}%` }}
                            />
                          </div>
                          {job.canCancel && (
                            <button
                              type="button"
                              className="job-progress-cancel"
                              aria-label={t("jobs.cancel")}
                              title={t("jobs.cancel")}
                              disabled={busy}
                              onClick={() => onChangeJob(job.jobId, "cancel")}
                            >
                              ×
                            </button>
                          )}
                        </div>
                        {(job.canResume || job.canRetry || isComplete) && (
                          <div className="job-actions">
                            {job.canResume && (
                              <button
                                type="button"
                                className="text-action"
                                disabled={busy}
                                onClick={() => onChangeJob(job.jobId, "resume")}
                              >
                                {t("jobs.resume")}
                              </button>
                            )}
                            {job.canRetry && (
                              <button
                                type="button"
                                className="text-action"
                                disabled={busy}
                                onClick={() => onChangeJob(job.jobId, "retry")}
                              >
                                {t("jobs.retry")}
                              </button>
                            )}
                            {isComplete && (
                              <>
                                <button
                                  type="button"
                                  className="secondary-action"
                                  onClick={() => onSelectTab("datasets")}
                                >
                                  {t("data.tabDatasets")}
                                </button>
                                <a className="primary-action" href="#/studio">
                                  {t("jobs.openStudio")}
                                </a>
                              </>
                            )}
                          </div>
                        )}
                        <details className="job-technical-details">
                          <summary>{t("jobs.workDetails")}</summary>
                          <div className="job-counts">
                            {Object.entries(job.counts)
                              .filter(([, count]) => count > 0)
                              .map(([state, count]) => (
                                <span key={state}>
                                  {state}: {count}
                                </span>
                              ))}
                          </div>
                        </details>
                      </article>
                    );
                  })}
                </div>
              )}
            </section>
          </div>
          <aside className="studio-stack data-tui-config" style={{ minWidth: 0 }}>
            <h2 className="data-tui-legend">{vi ? "Cấu hình tiền xử lý & Năng lực" : "Preprocessing & Capabilities"}</h2>
            <p>Workspace · <code>{workspaceStateLabel(workspace.state, t)}</code></p>
            <dl className="data-tui-metrics">
              {(selectedFile ? profiles : urlInspection ? urlProfiles : []).map(profile => (
                <div key={profile.id}>
                  <dt>{profileLabel(profile.id, t)}</dt>
                  <dd>{profile.available ? t("import.ready") : t("import.notConfigured")}</dd>
                </div>
              ))}
              <div><dt>SFT</dt><dd>{workspaceReady ? "JSONL · CSV · TSV" : "—"}</dd></div>
              <div><dt>QA · SFT</dt><dd>{sftImportResult && workspaceReady
                ? (vi ? "Cảnh báo · " : "Warnings · ") + (sftImportResult.qa_warnings?.length ?? 0)
                : "—"}</dd></div>
              <div><dt>RAG · Dedup · PII scrub</dt><dd>{vi ? "Chưa xác nhận khả dụng" : "Availability unconfirmed"}</dd></div>
            </dl>
            <section className="data-tui-invariants">
              <h3>{vi ? "Điều kiện bắt buộc" : "Required checks"}</h3>
              <p>{vi ? "Chuẩn hóa UTF-8 · Truy xuất nguồn SHA-256" : "UTF-8 normalization · SHA-256 provenance"}</p>
              <p>{vi ? "Chỉ dùng tệp cục bộ khi cần ngoại tuyến. Nhập URL cần mạng." : "Use local files for offline work. URL import requires network access."}</p>
              <small>{vi ? "Chưa xác minh các điều kiện này hoặc việc chặn truyền dữ liệu ra ngoài." : "These checks and zero egress are unverified."}</small>
            </section>
          </aside>
        </section>
      )}
    </div>
  );
}
