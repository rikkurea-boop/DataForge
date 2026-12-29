import { useEffect, useMemo, useRef, useState } from "react";
import type { StudioRun } from "../desktopIpc";
import { getForkHistoryCopy, type ForkHistoryLocale } from "./forkHistoryCopy";

export interface ForkMilestone {
  checkpoint_id: string;
  name: string;
  branch_name: string;
  parent_checkpoint_id: string | null;
  forked_from_checkpoint_id?: string | null;
  is_serving?: boolean;
  is_draft?: boolean;
  created_at: string;
  run_id?: string | null;
  note?: string;
  source_label: string;
  delta_summary: string;
  eval_summary?: string | null;
  evidence_present?: boolean;
  config_summary?: Record<string, unknown>;
}

export interface ForkHistoryActionResult {
  ok: boolean;
  message?: string;
  branchName?: string;
  servingModelChanged?: boolean;
}

export interface ForkHistoryDrawerProps {
  open: boolean;
  onClose: () => void;
  locale?: ForkHistoryLocale;
  projectName?: string | null;
  milestones: ForkMilestone[];
  initialSelectedId?: string | null;
  onRevertAndFork?: (args: {
    checkpointId: string;
    newBranchName: string;
    milestone: ForkMilestone;
  }) => Promise<ForkHistoryActionResult | void> | ForkHistoryActionResult | void;
  onRequestServe?: (args: {
    checkpointId: string;
    confirmed: boolean;
    evidencePresent: boolean;
    milestone: ForkMilestone;
  }) => Promise<ForkHistoryActionResult | void> | ForkHistoryActionResult | void;
}

function slugifyBranchSuffix(name: string): string {
  const slug = name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 28);
  return slug || "milestone";
}

export function studioRunsToMilestones(runs: StudioRun[]): ForkMilestone[] {
  return runs.map((run, idx) => {
    const cfg = run.config_summary ?? {};
    const branch = typeof cfg.branch_name === "string" && cfg.branch_name.trim()
      ? cfg.branch_name.trim()
      : "main";
    const sourceRunId = typeof cfg.source_run_id === "string" && cfg.source_run_id.trim()
      ? cfg.source_run_id.trim()
      : (idx + 1 < runs.length ? runs[idx + 1].run_id : null);
    const datasetRef = String(
      cfg.manifest_artifact_id || run.artifacts.sft_jsonl_path || cfg.dataset_digest || run.base_model || "local",
    );
    const trainLoss = cfg.train_loss !== undefined && cfg.train_loss !== null
      ? `loss=${String(cfg.train_loss)}`
      : null;
    const label = typeof cfg.milestone_name === "string" && cfg.milestone_name.trim()
      ? cfg.milestone_name.trim()
      : run.run_id;
    const hasEvalEvidence = Boolean(
      cfg.eval_verified === true
      || cfg.evidence_present === true
      || (typeof cfg.eval_score === "number" && Number.isFinite(cfg.eval_score)),
    );
    const deltaParts: string[] = [];
    if (cfg.epochs !== undefined) deltaParts.push(`epochs=${String(cfg.epochs)}`);
    if (cfg.lora_r !== undefined) deltaParts.push(`lora_r=${String(cfg.lora_r)}`);
    if (cfg.learning_rate !== undefined) deltaParts.push(`lr=${String(cfg.learning_rate)}`);
    if (trainLoss) deltaParts.push(trainLoss);
    return {
      checkpoint_id: run.run_id,
      name: label,
      branch_name: branch,
      parent_checkpoint_id: sourceRunId,
      is_serving: cfg.is_serving === true,
      is_draft: false,
      created_at: run.created_at,
      run_id: run.run_id,
      note: typeof cfg.note === "string" ? cfg.note : "",
      source_label: `${datasetRef} · ${run.base_model || "unknown"}`,
      delta_summary: deltaParts.length > 0 ? deltaParts.join(", ") : `${run.kind} (${run.status})`,
      eval_summary: trainLoss,
      evidence_present: hasEvalEvidence,
      config_summary: cfg,
    };
  });
}

export function ForkHistoryDrawer({
  open,
  onClose,
  locale = "en",
  projectName,
  milestones,
  initialSelectedId = null,
  onRevertAndFork,
  onRequestServe,
}: ForkHistoryDrawerProps) {
  const copy = getForkHistoryCopy(locale);
  const searchRef = useRef<HTMLInputElement | null>(null);

  const [query, setQuery] = useState("");
  const [branchFilter, setBranchFilter] = useState<string>("__all__");
  const [localMilestones, setLocalMilestones] = useState<ForkMilestone[]>(milestones);
  const [selectedId, setSelectedId] = useState<string | null>(
    initialSelectedId ?? milestones[0]?.checkpoint_id ?? null,
  );
  const [branchInput, setBranchInput] = useState("");
  const [confirmingServe, setConfirmingServe] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [feedback, setFeedback] = useState<{
    tone: "success" | "warning" | "error" | "neutral";
    text: string;
  } | null>(null);

  useEffect(() => {
    setLocalMilestones(milestones);
  }, [milestones]);

  useEffect(() => {
    if (!open) return;
    const target = initialSelectedId ?? milestones[0]?.checkpoint_id ?? null;
    setSelectedId(target);
    setConfirmingServe(false);
    setFeedback(null);
    const chosen = milestones.find((m) => m.checkpoint_id === target);
    setBranchInput(chosen ? `exp/from-${slugifyBranchSuffix(chosen.name)}` : "");
    searchRef.current?.focus();
  }, [open, initialSelectedId, milestones]);

  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, onClose]);

  const branches = useMemo(() => {
    const unique = new Set<string>();
    for (const item of localMilestones) {
      if (item.branch_name) unique.add(item.branch_name);
    }
    return Array.from(unique).sort((a, b) => a.localeCompare(b));
  }, [localMilestones]);

  const filtered = useMemo(() => {
    const norm = query.trim().toLowerCase();
    return localMilestones.filter((item) => {
      if (branchFilter !== "__all__" && item.branch_name !== branchFilter) return false;
      if (!norm) return true;
      return [
        item.checkpoint_id,
        item.name,
        item.branch_name,
        item.note ?? "",
        item.run_id ?? "",
        item.source_label,
        item.delta_summary,
      ]
        .join(" ")
        .toLowerCase()
        .includes(norm);
    });
  }, [localMilestones, branchFilter, query]);

  const selected = useMemo(
    () =>
      filtered.find((m) => m.checkpoint_id === selectedId)
      ?? localMilestones.find((m) => m.checkpoint_id === selectedId)
      ?? filtered[0]
      ?? null,
    [filtered, localMilestones, selectedId],
  );

  if (!open) return null;

  const handleSelect = (item: ForkMilestone) => {
    setSelectedId(item.checkpoint_id);
    setConfirmingServe(false);
    setFeedback(null);
    setBranchInput(`exp/from-${slugifyBranchSuffix(item.name)}`);
  };

  const handleRevertAndFork = async () => {
    if (!selected) return;
    const cleanBranch = branchInput.trim();
    if (!cleanBranch) {
      setFeedback({ tone: "error", text: copy.branchRequiredError });
      return;
    }
    setSubmitting(true);
    setFeedback(null);
    try {
      if (onRevertAndFork) {
        const result = await onRevertAndFork({
          checkpointId: selected.checkpoint_id,
          newBranchName: cleanBranch,
          milestone: selected,
        });
        if (result && result.ok === false) {
          setFeedback({ tone: "error", text: result.message || copy.actionFailed });
          return;
        }
        setFeedback({
          tone: "success",
          text: result?.message || copy.revertSuccess(result?.branchName || cleanBranch),
        });
      } else {
        const synthetic: ForkMilestone = {
          ...selected,
          checkpoint_id: `${selected.checkpoint_id}-branch-${Date.now()}`,
          name: `${selected.name} (${cleanBranch})`,
          branch_name: cleanBranch,
          parent_checkpoint_id: selected.checkpoint_id,
          forked_from_checkpoint_id: selected.checkpoint_id,
          is_serving: false,
          is_draft: true,
          delta_summary: `Forked from ${selected.name}`,
        };
        setLocalMilestones((prev) => [synthetic, ...prev]);
        setFeedback({ tone: "success", text: copy.revertSuccess(cleanBranch) });
      }
      setBranchFilter("__all__");
    } catch (err) {
      setFeedback({
        tone: "error",
        text: err instanceof Error && err.message ? err.message : copy.actionFailed,
      });
    } finally {
      setSubmitting(false);
    }
  };

  const handleConfirmServe = async () => {
    if (!selected) return;
    if (!selected.evidence_present) {
      setFeedback({ tone: "error", text: copy.serveBlockedNoEvidence });
      return;
    }
    setSubmitting(true);
    setFeedback(null);
    try {
      if (onRequestServe) {
        const result = await onRequestServe({
          checkpointId: selected.checkpoint_id,
          confirmed: true,
          evidencePresent: Boolean(selected.evidence_present),
          milestone: selected,
        });
        if (result && result.ok === false) {
          setFeedback({ tone: "error", text: result.message || copy.actionFailed });
          return;
        }
        setFeedback({
          tone: "success",
          text: result?.message || copy.serveSuccess(selected.name),
        });
        setConfirmingServe(false);
      } else {
        setLocalMilestones((prev) =>
          prev.map((m) => ({
            ...m,
            is_serving: m.checkpoint_id === selected.checkpoint_id,
          })),
        );
        setFeedback({ tone: "success", text: copy.serveSuccess(selected.name) });
        setConfirmingServe(false);
      }
    } catch (err) {
      setFeedback({
        tone: "error",
        text: err instanceof Error && err.message ? err.message : copy.actionFailed,
      });
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancelServe = () => {
    setConfirmingServe(false);
    setFeedback({ tone: "neutral", text: copy.serveCancelledNotice });
  };

  const toneColor =
    feedback?.tone === "success"
      ? "var(--success-strong)"
      : feedback?.tone === "error"
        ? "var(--danger-strong)"
        : feedback?.tone === "warning"
          ? "var(--warning-strong)"
          : "var(--text-secondary)";

  const wrapWord: React.CSSProperties = {
    overflowWrap: "anywhere",
    wordBreak: "break-word",
    minWidth: 0,
  };

  return (
    <div
      data-testid="fork-history-backdrop"
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 80,
        display: "flex",
        justifyContent: "flex-end",
        background: "var(--overlay-bg)",
        boxSizing: "border-box",
        maxWidth: "100vw",
        overflow: "hidden",
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={copy.drawerTitle}
        style={{
          width: "min(760px, 100%)",
          maxWidth: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          background: "var(--surface)",
          color: "var(--text-primary)",
          borderLeft: "1px solid var(--line)",
          boxSizing: "border-box",
          overflowX: "hidden",
          overflowY: "auto",
          padding: 16,
          gap: 12,
        }}
      >
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "flex-start",
            flexWrap: "wrap",
            gap: 8,
            borderBottom: "1px solid var(--line-soft)",
            paddingBottom: 10,
            minWidth: 0,
          }}
        >
          <div style={{ minWidth: 0, flex: "1 1 220px" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <h2 style={{ margin: 0, fontSize: 16, fontWeight: 700, ...wrapWord }}>
                {copy.drawerTitle}
              </h2>
              {projectName && (
                <span className="d5-badge" style={{ ...wrapWord }}>{projectName}</span>
              )}
              <span className="d5-badge" style={{ ...wrapWord }}>
                {copy.countSummary(filtered.length, localMilestones.length)}
              </span>
            </div>
            <p style={{ margin: "4px 0 0", fontSize: 12, color: "var(--text-secondary)", ...wrapWord }}>
              {copy.drawerSubtitle}
            </p>
          </div>
          <button type="button" className="secondary-action" onClick={onClose}>
            {copy.closeLabel}
          </button>
        </div>

        {!onRevertAndFork && !onRequestServe && (
          <div
            style={{
              fontSize: 11,
              color: "var(--text-tertiary)",
              background: "var(--surface-subtle)",
              border: "1px solid var(--line-soft)",
              borderRadius: 6,
              padding: "6px 10px",
              boxSizing: "border-box",
              ...wrapWord,
            }}
          >
            {copy.localPreviewNote}
          </div>
        )}

        <div style={{ display: "flex", flexDirection: "column", gap: 8, minWidth: 0 }}>
          <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12, minWidth: 0 }}>
            <span>{copy.searchLabel}</span>
            <input
              ref={searchRef}
              type="search"
              value={query}
              placeholder={copy.searchPlaceholder}
              onChange={(event) => setQuery(event.currentTarget.value)}
              style={{
                width: "100%",
                maxWidth: "100%",
                boxSizing: "border-box",
                padding: "7px 10px",
                fontSize: 13,
              }}
            />
          </label>
          <div
            role="group"
            aria-label={copy.branchLabel}
            style={{ display: "flex", flexWrap: "wrap", gap: 6, minWidth: 0 }}
          >
            <button
              type="button"
              className="secondary-action"
              aria-pressed={branchFilter === "__all__"}
              onClick={() => setBranchFilter("__all__")}
              style={{
                background: branchFilter === "__all__" ? "var(--accent-soft)" : undefined,
                borderColor: branchFilter === "__all__" ? "var(--accent-border)" : undefined,
                color: branchFilter === "__all__" ? "var(--accent-strong)" : undefined,
              }}
            >
              {copy.allBranches}
            </button>
            {branches.map((branch) => {
              const active = branchFilter === branch;
              return (
                <button
                  key={branch}
                  type="button"
                  className="secondary-action"
                  aria-pressed={active}
                  onClick={() => setBranchFilter(branch)}
                  style={{
                    background: active ? "var(--accent-soft)" : undefined,
                    borderColor: active ? "var(--accent-border)" : undefined,
                    color: active ? "var(--accent-strong)" : undefined,
                    ...wrapWord,
                  }}
                >
                  {branch}
                </button>
              );
            })}
          </div>
        </div>

        <ul
          aria-label={copy.drawerTitle}
          data-testid="fork-milestone-list"
          style={{
            listStyle: "none",
            margin: 0,
            padding: 4,
            display: "flex",
            flexDirection: "column",
            gap: 6,
            maxHeight: 260,
            overflowY: "auto",
            overflowX: "hidden",
            border: "1px solid var(--line-soft)",
            borderRadius: 8,
            background: "var(--surface-recessed)",
            boxSizing: "border-box",
          }}
        >
          {filtered.length === 0 ? (
            <li style={{ padding: 12, fontSize: 12, color: "var(--text-tertiary)", ...wrapWord }}>
              {copy.emptyState}
            </li>
          ) : (
            filtered.map((item) => {
              const isSelected = selected?.checkpoint_id === item.checkpoint_id;
              return (
                <li key={item.checkpoint_id} style={{ minWidth: 0 }}>
                  <button
                    type="button"
                    aria-pressed={isSelected}
                    onClick={() => handleSelect(item)}
                    style={{
                      width: "100%",
                      maxWidth: "100%",
                      boxSizing: "border-box",
                      textAlign: "left",
                      padding: "8px 10px",
                      borderRadius: 6,
                      border: `1px solid ${isSelected ? "var(--accent-border)" : "var(--line-soft)"}`,
                      background: isSelected ? "var(--accent-soft)" : "var(--surface-elevated)",
                      cursor: "pointer",
                      display: "flex",
                      flexDirection: "column",
                      gap: 3,
                      minWidth: 0,
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        flexWrap: "wrap",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 6,
                        minWidth: 0,
                      }}
                    >
                      <strong style={{ fontSize: 13, ...wrapWord }}>{item.name}</strong>
                      <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                        <span className="d5-badge">{item.branch_name}</span>
                        {item.is_serving && (
                          <span
                            className="d5-badge"
                            style={{ color: "var(--success-strong)", borderColor: "var(--success-strong)" }}
                          >
                            {copy.servingBadge}
                          </span>
                        )}
                        {item.is_draft && (
                          <span className="d5-badge">{copy.draftBadge}</span>
                        )}
                      </div>
                    </div>
                    <div
                      style={{
                        fontSize: 11,
                        fontFamily: "var(--font-mono)",
                        color: "var(--text-tertiary)",
                        ...wrapWord,
                      }}
                    >
                      {item.checkpoint_id} · {copy.parentLabel}: {item.parent_checkpoint_id || copy.rootParent}
                    </div>
                    <div style={{ fontSize: 12, color: "var(--text-secondary)", ...wrapWord }}>
                      {item.source_label}
                    </div>
                  </button>
                </li>
              );
            })
          )}
        </ul>

        {feedback && (
          <div
            role="status"
            aria-live="polite"
            style={{
              padding: "8px 10px",
              borderRadius: 6,
              border: `1px solid ${toneColor}`,
              background: "var(--surface-subtle)",
              color: toneColor,
              fontSize: 12,
              fontWeight: 600,
              boxSizing: "border-box",
              ...wrapWord,
            }}
          >
            {feedback.text}
          </div>
        )}

        <section
          aria-label={copy.previewTitle}
          style={{
            border: "1px solid var(--line)",
            borderRadius: 8,
            background: "var(--surface-elevated)",
            padding: 12,
            display: "flex",
            flexDirection: "column",
            gap: 10,
            boxSizing: "border-box",
            minWidth: 0,
            maxWidth: "100%",
          }}
        >
          <h3 style={{ margin: 0, fontSize: 13, fontWeight: 700 }}>{copy.previewTitle}</h3>
          {!selected ? (
            <p style={{ margin: 0, fontSize: 12, color: "var(--text-tertiary)" }}>{copy.selectPrompt}</p>
          ) : (
            <>
              <div style={{ display: "grid", gap: 4, fontSize: 12, minWidth: 0 }}>
                <div style={wrapWord}>
                  <strong>{selected.name}</strong>{" "}
                  <code style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>{selected.checkpoint_id}</code>
                </div>
                <div style={wrapWord}>
                  <strong>{copy.branchLabel}:</strong> {selected.branch_name} ·{" "}
                  <strong>{copy.parentLabel}:</strong>{" "}
                  <code style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>
                    {selected.parent_checkpoint_id || copy.rootParent}
                  </code>
                </div>
                <div style={wrapWord}>
                  <strong>{copy.sourceLabel}:</strong> {selected.source_label}
                </div>
                <div style={wrapWord}>
                  <strong>{copy.deltaLabel}:</strong> {selected.delta_summary}
                </div>
                <div style={wrapWord}>
                  <strong>{copy.noteLabel}:</strong> {selected.note || copy.noNote}
                </div>
                <div style={wrapWord}>
                  <strong>{copy.evalLabel}:</strong> {selected.eval_summary || copy.noEval}{" "}
                  <span
                    style={{
                      fontWeight: 600,
                      color: selected.evidence_present ? "var(--success-strong)" : "var(--warning-strong)",
                    }}
                  >
                    ({selected.evidence_present ? copy.evidenceReady : copy.evidenceMissing})
                  </span>
                </div>
              </div>

              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  gap: 10,
                  width: "100%",
                  boxSizing: "border-box",
                  minWidth: 0,
                }}
              >
                {/* Action 1: Revert & Branch (safe — never changes served model) */}
                <div
                  data-testid="revert-fork-card"
                  style={{
                    flex: "1 1 260px",
                    minWidth: 0,
                    maxWidth: "100%",
                    boxSizing: "border-box",
                    border: "1px solid var(--accent-border)",
                    borderRadius: 8,
                    padding: 10,
                    background: "var(--accent-soft)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 8,
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontSize: 13, fontWeight: 700, color: "var(--accent-strong)", ...wrapWord }}>
                      {copy.revertCardTitle}
                    </div>
                    <div style={{ fontSize: 11, color: "var(--text-secondary)", ...wrapWord }}>
                      {copy.revertCardHint}
                    </div>
                  </div>
                  <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11, minWidth: 0 }}>
                    <span>{copy.branchInputLabel}</span>
                    <input
                      type="text"
                      value={branchInput}
                      placeholder={copy.branchInputPlaceholder}
                      onChange={(event) => setBranchInput(event.currentTarget.value)}
                      style={{
                        width: "100%",
                        maxWidth: "100%",
                        boxSizing: "border-box",
                        padding: "6px 8px",
                        fontSize: 12,
                      }}
                    />
                  </label>
                  <button
                    type="button"
                    className="secondary-action"
                    disabled={submitting}
                    onClick={() => void handleRevertAndFork()}
                    style={{
                      alignSelf: "flex-start",
                      maxWidth: "100%",
                      whiteSpace: "normal",
                      borderColor: "var(--accent-border)",
                      color: "var(--accent-strong)",
                      fontWeight: 600,
                    }}
                  >
                    {copy.revertButton}
                  </button>
                </div>

                {/* Action 2: Use This Model (changes served model — explicit confirmation + evidence) */}
                <div
                  data-testid="serve-model-card"
                  style={{
                    flex: "1 1 260px",
                    minWidth: 0,
                    maxWidth: "100%",
                    boxSizing: "border-box",
                    border: "1px solid var(--warning-strong)",
                    borderRadius: 8,
                    padding: 10,
                    background: "var(--colab-amber-soft)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 8,
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontSize: 13, fontWeight: 700, color: "var(--warning-strong)", ...wrapWord }}>
                      {copy.serveCardTitle}
                    </div>
                    <div style={{ fontSize: 11, color: "var(--text-secondary)", ...wrapWord }}>
                      {copy.serveCardHint}
                    </div>
                  </div>

                  {!confirmingServe ? (
                    <button
                      type="button"
                      className="secondary-action"
                      disabled={submitting || selected.is_serving}
                      onClick={() => {
                        setFeedback(null);
                        setConfirmingServe(true);
                      }}
                      style={{
                        alignSelf: "flex-start",
                        maxWidth: "100%",
                        whiteSpace: "normal",
                        borderColor: "var(--warning-strong)",
                        color: "var(--warning-strong)",
                        fontWeight: 600,
                      }}
                    >
                      {copy.serveButton}
                    </button>
                  ) : (
                    <div
                      data-testid="serve-confirm-panel"
                      style={{
                        border: "1px solid var(--warning-strong)",
                        borderRadius: 6,
                        padding: 8,
                        background: "var(--surface)",
                        display: "flex",
                        flexDirection: "column",
                        gap: 8,
                        minWidth: 0,
                      }}
                    >
                      <div style={{ fontSize: 12, fontWeight: 700, ...wrapWord }}>
                        {copy.serveConfirmTitle}
                      </div>
                      <div style={{ fontSize: 11, color: "var(--text-secondary)", ...wrapWord }}>
                        {copy.serveConfirmBody(selected.name)}
                      </div>
                      {!selected.evidence_present && (
                        <div style={{ fontSize: 11, fontWeight: 600, color: "var(--danger-strong)", ...wrapWord }}>
                          {copy.serveBlockedNoEvidence}
                        </div>
                      )}
                      <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                        <button
                          type="button"
                          className="secondary-action"
                          disabled={submitting || !selected.evidence_present}
                          onClick={() => void handleConfirmServe()}
                          style={{
                            borderColor: "var(--warning-strong)",
                            color: "var(--warning-strong)",
                            fontWeight: 600,
                          }}
                        >
                          {copy.serveConfirmButton}
                        </button>
                        <button
                          type="button"
                          className="secondary-action"
                          disabled={submitting}
                          onClick={handleCancelServe}
                        >
                          {copy.serveCancelButton}
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
