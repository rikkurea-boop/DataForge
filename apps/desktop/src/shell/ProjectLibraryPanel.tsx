import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import type { ProjectLibraryItem, ProjectLibraryStatus } from "../desktopIpc";
import { useI18n, type TranslationKey } from "../i18n";

export function normalizeProjectSearchText(value: string): string {
  return value
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/đ/g, "d")
    .replace(/Đ/g, "d")
    .toLowerCase()
    .trim();
}

export function isValidProjectDisplayName(raw: string): boolean {
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 120) return false;
  if (/[\x00-\x1f\x7f]/.test(trimmed)) return false;
  if (trimmed.includes("/") || trimmed.includes("\\")) return false;
  if (trimmed === "." || trimmed === ".." || trimmed.includes("..")) return false;
  if (/^[A-Za-z]:/.test(trimmed)) return false;
  return true;
}

const STATUS_KEYS: Record<ProjectLibraryStatus, TranslationKey> = {
  ready: "projects.status.ready",
  needs_reconnect: "projects.status.needs_reconnect",
  invalid: "projects.status.invalid",
  missing: "projects.status.missing",
};

function formatLastOpened(iso: string, language: "en" | "vi"): string {
  if (!iso) return "";
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return iso;
  return parsed.toLocaleString(language === "vi" ? "vi-VN" : "en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export type ProjectLibraryPanelProps = {
  projects: ProjectLibraryItem[];
  indexDegraded?: boolean;
  suggestedLocationLabel?: string;
  busy: boolean;
  backendReady: boolean;
  compact?: boolean;
  showHeaderActions?: boolean;
  onCreateProject: (name: string, useDefaultLocation: boolean) => void;
  onOpenExisting: () => void;
  onOpenProject: (id: string) => void;
  onReconnectProject: (id: string) => void;
  onRenameProject: (id: string, displayName: string) => void;
  onRemoveProject: (id: string) => void;
};

export function ProjectLibraryPanel({
  projects,
  indexDegraded = false,
  suggestedLocationLabel = "DataForgeProjects",
  busy,
  backendReady,
  compact = false,
  showHeaderActions = true,
  onCreateProject,
  onOpenExisting,
  onOpenProject,
  onReconnectProject,
  onRenameProject,
  onRemoveProject,
}: ProjectLibraryPanelProps) {
  const { t, language } = useI18n();
  const [searchQuery, setSearchQuery] = useState("");
  const [createOpen, setCreateOpen] = useState(false);
  useEffect(() => {
    function checkCreate() {
      if (window.location.hash === "#/home?create=1") {
        setCreateOpen(true);
        window.history.replaceState(window.history.state, "", "#/home");
      }
    }
    checkCreate();
    window.addEventListener("hashchange", checkCreate);
    return () => window.removeEventListener("hashchange", checkCreate);
  }, []);
  const [newName, setNewName] = useState("");
  const [useDefaultLocation, setUseDefaultLocation] = useState(true);
  const [createError, setCreateError] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingName, setEditingName] = useState("");
  const [renameError, setRenameError] = useState<string | null>(null);
  const rowRefs = useRef<Array<HTMLLIElement | null>>([]);

  const normalizedQuery = normalizeProjectSearchText(searchQuery);
  const filteredProjects = useMemo(() => {
    if (!normalizedQuery) return projects;
    return projects.filter((item) => {
      const hay = normalizeProjectSearchText(
        `${item.displayName} ${item.disambiguator ?? ""}`,
      );
      return hay.includes(normalizedQuery);
    });
  }, [projects, normalizedQuery]);

  const recentShortcuts = useMemo(
    () => projects.filter((item) => item.status === "ready").slice(0, 6),
    [projects],
  );

  function submitCreate() {
    if (!isValidProjectDisplayName(newName)) {
      setCreateError(t("projects.nameRequired"));
      return;
    }
    setCreateError(null);
    const trimmed = newName.trim();
    onCreateProject(trimmed, useDefaultLocation);
    setNewName("");
    setCreateOpen(false);
  }

  function startRename(item: ProjectLibraryItem) {
    setEditingId(item.id);
    setEditingName(item.displayName);
    setRenameError(null);
  }

  function submitRename(id: string) {
    if (!isValidProjectDisplayName(editingName)) {
      setRenameError(t("projects.nameRequired"));
      return;
    }
    setRenameError(null);
    onRenameProject(id, editingName.trim());
    setEditingId(null);
    setEditingName("");
  }

  function handleSearchKeyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (event.key === "Escape") {
      setSearchQuery("");
      return;
    }
    if (event.key === "ArrowDown" && filteredProjects.length > 0) {
      event.preventDefault();
      rowRefs.current[0]?.focus();
      return;
    }
    if (event.key === "Enter" && filteredProjects.length > 0) {
      const firstReady = filteredProjects.find((item) => item.status === "ready");
      if (firstReady && backendReady && !busy) {
        event.preventDefault();
        onOpenProject(firstReady.id);
      }
    }
  }

  function handleRowKeyDown(event: KeyboardEvent<HTMLLIElement>, index: number, item: ProjectLibraryItem) {
    if (editingId === item.id) return;
    if (event.target !== event.currentTarget) return;
    if (event.key === "ArrowDown") {
      event.preventDefault();
      const next = Math.min(filteredProjects.length - 1, index + 1);
      rowRefs.current[next]?.focus();
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      const prev = Math.max(0, index - 1);
      rowRefs.current[prev]?.focus();
    } else if (event.key === "Enter" && backendReady && !busy) {
      event.preventDefault();
      if (item.status === "needs_reconnect") {
        onReconnectProject(item.id);
      } else if (item.status === "ready") {
        onOpenProject(item.id);
      }
    }
  }

  const countLabel = projects.length === 1
    ? t("projects.countOne")
    : t("projects.count", { count: projects.length });

  return (
    <section
      className={`project-library${compact ? " is-compact" : ""}`}
      aria-labelledby="project-library-heading"
      data-testid="project-library"
    >
      <div className="project-library-header">
        <div className="project-library-title-group">
          <h3 id="project-library-heading">{t("projects.libraryTitle")}</h3>
          {projects.length > 0 && (
            <span className="project-library-count" data-testid="project-library-count">{countLabel}</span>
          )}
        </div>
        {showHeaderActions && (
          <div className="project-library-primary-actions">
            <button
              type="button"
              className="primary-action"
              data-testid="project-create-btn"
              disabled={busy || !backendReady}
              onClick={() => {
                setCreateOpen((open) => !open);
                setCreateError(null);
              }}
            >
              {t("projects.create")}
            </button>
            <button
              type="button"
              className="secondary-action"
              data-testid="project-open-existing-btn"
              disabled={busy || !backendReady}
              onClick={onOpenExisting}
            >
              {t("projects.openExisting")}
            </button>
          </div>
        )}
      </div>

      {indexDegraded && (
        <div
          className="project-library-alert"
          role="alert"
          data-testid="project-index-degraded-alert"
        >
          <span>{t("projects.indexDegraded")}</span>
          <button
            type="button"
            className="secondary-action"
            data-testid="project-manual-open-btn"
            disabled={busy || !backendReady}
            onClick={onOpenExisting}
          >
            {t("projects.manualOpen")}
          </button>
        </div>
      )}

      {createOpen && (
        <form
          className="project-create-form"
          data-testid="project-create-form"
          onSubmit={(event) => {
            event.preventDefault();
            submitCreate();
          }}
        >
          <div className="project-create-header">
            <strong>{t("projects.createTitle")}</strong>
            <span className="muted-copy">{t("projects.createHint")}</span>
          </div>
          <label className="project-create-field">
            <span>{t("projects.nameLabel")}</span>
            <input
              type="text"
              data-testid="project-create-name-input"
              value={newName}
              placeholder={t("projects.namePlaceholder")}
              autoFocus
              maxLength={120}
              onChange={(event) => {
                setNewName(event.target.value);
                if (createError) setCreateError(null);
              }}
              onKeyDown={(event) => {
                if (event.key === "Escape") {
                  setCreateOpen(false);
                  setCreateError(null);
                }
              }}
            />
          </label>
          <fieldset className="project-create-locations">
            <legend>{t("projects.locationLabel")}</legend>
            <label className="project-create-radio">
              <input
                type="radio"
                name="project-location"
                data-testid="project-create-location-default"
                checked={useDefaultLocation}
                onChange={() => setUseDefaultLocation(true)}
              />
              <span>{t("projects.locationDefault", { folder: suggestedLocationLabel })}</span>
            </label>
            <label className="project-create-radio">
              <input
                type="radio"
                name="project-location"
                data-testid="project-create-location-custom"
                checked={!useDefaultLocation}
                onChange={() => setUseDefaultLocation(false)}
              />
              <span>{t("projects.locationPick")}</span>
            </label>
          </fieldset>
          {createError && <div className="project-form-error" role="alert">{createError}</div>}
          <div className="project-create-actions">
            <button
              type="submit"
              className="primary-action"
              data-testid="project-create-submit-btn"
              disabled={busy || !backendReady}
            >
              {t("projects.createSubmit")}
            </button>
            <button
              type="button"
              className="secondary-action"
              onClick={() => {
                setCreateOpen(false);
                setCreateError(null);
              }}
            >
              {t("projects.cancel")}
            </button>
          </div>
        </form>
      )}

      {projects.length > 0 && (
        <>
          <div className="project-library-search-row">
            <input
              type="search"
              className="project-library-search"
              data-testid="project-library-search"
              aria-label={t("projects.searchLabel")}
              placeholder={t("projects.searchPlaceholder")}
              value={searchQuery}
              onChange={(event) => setSearchQuery(event.target.value)}
              onKeyDown={handleSearchKeyDown}
            />
          </div>

          {!searchQuery.trim() && recentShortcuts.length > 0 && (
            <div className="project-recent-strip" data-testid="project-recent-shortcuts">
              <span className="project-recent-label">{t("projects.recentShortcut")}</span>
              <div className="project-recent-chips">
                {recentShortcuts.map((item) => (
                  <button
                    key={`shortcut-${item.id}`}
                    type="button"
                    className={`workspace-recovery-chip${item.active ? " is-active" : ""}`}
                    disabled={busy || !backendReady}
                    onClick={() => onOpenProject(item.id)}
                  >
                    <span>{item.displayName}</span>
                    {item.disambiguator && (
                      <span className="project-disambiguator-inline"> ({item.disambiguator})</span>
                    )}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="project-library-subhead">{t("projects.allProjects")}</div>
        </>
      )}

      {projects.length === 0 ? (
        <p className="muted-copy" data-testid="project-library-empty">{t("projects.emptyLibrary")}</p>
      ) : filteredProjects.length === 0 ? (
        <p className="muted-copy" data-testid="project-library-no-matches">{t("projects.noMatches")}</p>
      ) : (
        <ul className="project-library-list" role="list" data-testid="project-library-list">
          {filteredProjects.map((item, index) => {
            const isEditing = editingId === item.id;
            const dateText = formatLastOpened(item.lastOpenedAt, language);
            return (
              <li
                key={item.id}
                ref={(el) => {
                  rowRefs.current[index] = el;
                }}
                tabIndex={0}
                className={`project-library-item status-${item.status}${item.active ? " is-active" : ""}`}
                data-testid="project-library-item"
                data-project-id={item.id}
                data-status={item.status}
                onKeyDown={(event) => handleRowKeyDown(event, index, item)}
              >
                <div className="project-item-main">
                  {isEditing ? (
                    <form
                      className="project-rename-form"
                      onSubmit={(event) => {
                        event.preventDefault();
                        submitRename(item.id);
                      }}
                    >
                      <input
                        type="text"
                        data-testid="project-rename-input"
                        aria-label={t("projects.rename")}
                        value={editingName}
                        autoFocus
                        maxLength={120}
                        onChange={(event) => {
                          setEditingName(event.target.value);
                          if (renameError) setRenameError(null);
                        }}
                        onKeyDown={(event) => {
                          if (event.key === "Escape") {
                            setEditingId(null);
                            setRenameError(null);
                          }
                        }}
                      />
                      <button type="submit" className="secondary-action" data-testid="project-rename-save-btn" disabled={busy}>
                        {t("projects.saveName")}
                      </button>
                      <button
                        type="button"
                        className="secondary-action"
                        onClick={() => {
                          setEditingId(null);
                          setRenameError(null);
                        }}
                      >
                        {t("projects.cancel")}
                      </button>
                      {renameError && <span className="project-form-error" role="alert">{renameError}</span>}
                    </form>
                  ) : (
                    <div className="project-item-title-row">
                      <strong className="project-item-name">{item.displayName}</strong>
                      {item.disambiguator && (
                        <span className="project-disambiguator" data-testid="project-disambiguator">
                          {item.disambiguator}
                        </span>
                      )}
                      <span
                        className={`project-status-badge tone-${item.status}`}
                        data-testid="project-status-badge"
                      >
                        {t(STATUS_KEYS[item.status] ?? "projects.status.invalid")}
                      </span>
                      {item.active && (
                        <span className="project-active-tag">{t("projects.active")}</span>
                      )}
                    </div>
                  )}
                  <div className="project-item-meta">
                    {dateText && <span>{t("projects.lastOpened", { date: dateText })}</span>}
                  </div>
                </div>

                {!isEditing && (
                  <div className="project-item-actions">
                    {item.status === "ready" && (
                      <button
                        type="button"
                        className={item.active ? "secondary-action" : "primary-action"}
                        data-testid="project-open-btn"
                        disabled={busy || !backendReady}
                        onClick={() => onOpenProject(item.id)}
                      >
                        {item.active ? t("projects.continue") : t("projects.open")}
                      </button>
                    )}
                    {item.status === "needs_reconnect" && (
                      <button
                        type="button"
                        className="primary-action"
                        data-testid="project-reconnect-btn"
                        disabled={busy || !backendReady}
                        onClick={() => onReconnectProject(item.id)}
                      >
                        {t("projects.reconnect")}
                      </button>
                    )}
                    <button
                      type="button"
                      className="secondary-action"
                      data-testid="project-rename-btn"
                      disabled={busy}
                      onClick={() => startRename(item)}
                    >
                      {t("projects.rename")}
                    </button>
                    <button
                      type="button"
                      className="secondary-action"
                      data-testid="project-remove-btn"
                      title={t("projects.removeNote")}
                      disabled={busy}
                      onClick={() => onRemoveProject(item.id)}
                    >
                      {t("projects.remove")}
                    </button>
                  </div>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
